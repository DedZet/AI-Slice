import asyncio
import logging
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response

from pydantic import Field, FiniteFloat, StrictBool, TypeAdapter, ValidationError

from agent import run_workflow, slice_workflow
from geometry import mesh_from_stl
from model_import import INPUT_SUFFIXES, check_stl_size, normalize_model, source_path
from toolpaths import cache_layers
from contracts import ARTIFACTS, MAX_BATCH_FACES, MAX_INSTANCES, MAX_MODELS, WARN_MODEL_FACES, Contract, JOBS, Slug, WorkflowError, checked_profile, job_dir, load_profile, plate_folder, profile_manifests, read_json, save_json, snapshot_profile

MAX_UPLOAD = MAX_BATCH_UPLOAD = 128 * 1024**2
Copies = Annotated[int, Field(ge=0, le=MAX_INSTANCES, strict=True)]
PlateId = Annotated[int, Field(ge=1, le=MAX_INSTANCES, strict=True)]
counts_adapter = TypeAdapter(list[Copies])
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    JOBS.mkdir(parents=True, exist_ok=True)
    app.state.worker = asyncio.Semaphore(1)
    app.state.toolpaths = asyncio.Semaphore(1)
    for path in JOBS.glob("*/status.json"):
        state = read_json(path)
        if state["status"] in {"uploading", "queued", "running", "slicing"}:
            interrupted_slice = state["status"] == "slicing"
            state = {**rollback_upload(path.parent, state), "status": "review" if interrupted_slice else "failed", "error": {
                "code": "INTERRUPTED", "message": (
                    "Нарезка прервана. Можно подтвердить план снова." if interrupted_slice
                    else "Подготовка прервана перезапуском сервера."
                ),
            }}
            save_json(path, recover_failed_edit(path.parent, state))
        elif state["status"] == "failed" and state.get("result"):
            restored = recover_failed_edit(path.parent, state)
            if restored is not state:
                save_json(path, restored)
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/")
def read_root():
    return {"message": "AI-SLICE API"}


@app.get("/api/health")
def health_check():
    return {"status": "ok"}


@app.get("/api/profiles")
def list_profiles():
    profiles = []
    for profile_id, manifest in profile_manifests():
        try:
            profile, _, _, _ = checked_profile(manifest.parent, manifest.name)
        except WorkflowError:
            logger.warning("Invalid profile catalog entry: %s", manifest)
            continue
        profiles.append({
            "id": profile_id, "printer": profile.printer, "material": profile.material,
            "variants": [value.model_dump(exclude={"process"}) for value in profile.variants],
        })
    return sorted(profiles, key=lambda value: (value["printer"], value["material"] != "PLA", value["material"]))


def job_state(job_id: UUID):
    try:
        state = read_json(job_dir(job_id) / "status.json")
    except FileNotFoundError as exc:
        raise HTTPException(404, "Задача не найдена.") from exc
    result = state.get("result")
    if result and "plates" not in result:
        # Early projects stored a single plate without per-instance preview ranges.
        layout = result["project"]["orientation"]
        parts = layout.get("parts", [layout])
        geometry = result["geometry"]
        face_counts = {m.get("model_id", 0): m.get("faces") for m in geometry.get("models", [geometry])}
        copies = {}
        ranges = []
        for part in parts:
            index = part.get("model_id", 0)
            copy = copies.get(index, 0)
            copies[index] = copy + 1
            part.update(model_id=index, instance_id=f"{index}-{copy}", copy_number=copy + 1,
                        name=state["models"][index], plate_id=1)
            ranges.append({"id": part["instance_id"], "faces": face_counts.get(index)})
        plate = {"id": 1, "instance_count": len(parts)}
        if all(r["faces"] for r in ranges):
            plate["preview_parts"] = ranges
        if result.get("metrics"):
            plate["metrics"] = result["metrics"]
        result["plates"] = [plate]
    return state


def validate_counts(counts, sources):
    if len(counts) != sources or not 1 <= sum(counts) <= MAX_INSTANCES:
        raise HTTPException(422, f"Укажите количество для каждого файла. В проекте должно быть от 1 до {MAX_INSTANCES} деталей.")
    return counts


async def store_uploads(files, suffixes, folder, batch_bytes=0):
    for index, (file, suffix) in enumerate(zip(files, suffixes, strict=True)):
        total = 0
        with source_path(folder, index, suffix).open("wb") as stream:
            while chunk := await file.read(256 * 1024):
                total += len(chunk)
                batch_bytes += len(chunk)
                if total > MAX_UPLOAD:
                    raise HTTPException(413, "Лимит одного файла модели составляет 128 МиБ.")
                if batch_bytes > MAX_BATCH_UPLOAD:
                    raise HTTPException(413, "Суммарный лимит загрузки составляет 128 МиБ.")
                stream.write(chunk)
        if total == 0:
            raise HTTPException(422, "Один из файлов моделей пуст.")


def upload_metadata(files):
    suffixes = [Path(file.filename or "").suffix.lower() for file in files]
    if any(suffix not in INPUT_SUFFIXES for suffix in suffixes):
        raise HTTPException(415, "Поддерживаются STL, 3MF, STEP и STP.")
    names = [(file.filename or "").replace("\\", "/").rsplit("/", 1)[-1][:120] for file in files]
    return names, suffixes


def artifact_paths(plates):
    if not plates or [plate["id"] for plate in plates] == [1]:
        return {name: (1, name) for name in ARTIFACTS}
    return {
        f"plate-{plate['id']}{name.removeprefix('result')}": (plate["id"], name)
        for plate in plates for name in ARTIFACTS
    }


def build_upload_preview(folder, suffix):
    source = source_path(folder, 0, suffix)
    target = source_path(folder, 0)
    normalize_model(source, target)
    check_stl_size(target)
    return mesh_from_stl(target).export(file_type="stl")


@app.post("/api/model-preview")
async def upload_preview(model: Annotated[UploadFile, File()]):
    try:
        suffix = Path(model.filename or "").suffix.lower()
        if suffix not in INPUT_SUFFIXES:
            raise HTTPException(415, "Поддерживаются STL, 3MF, STEP и STP.")
        async with app.state.worker:
            with TemporaryDirectory(prefix="preview-", dir=JOBS) as path:
                await store_uploads([model], [suffix], Path(path))
                preview = await run_in_threadpool(build_upload_preview, Path(path), suffix)
        return Response(preview, media_type="model/stl")
    except WorkflowError as exc:
        raise HTTPException(422, {"code": exc.code, "message": str(exc)}) from exc
    finally:
        await model.close()


def pending_complexity(folder, state):
    models = state["models"]
    counts = state.get("model_counts", [1] * len(models))
    suffixes = state.get("model_suffixes", [".stl"] * len(models))
    excluded = set(state.get("excluded_instances", []))
    accepted = state.get("complexity_accepted", {})
    warnings = []
    total = 0
    for index, (name, copies, suffix) in enumerate(zip(models, counts, suffixes, strict=True)):
        active = sum(f"{index}-{copy}" not in excluded for copy in range(copies))
        if not active:
            continue
        target = source_path(folder, index)
        try:
            normalize_model(source_path(folder, index, suffix), target)
            faces = check_stl_size(target)
        except WorkflowError as exc:
            raise WorkflowError(exc.code, f"Модель {index + 1} ({name}). {exc}") from exc
        total += faces * active
        if faces >= WARN_MODEL_FACES and accepted.get(str(index)) != faces:
            warnings.append({"model_id": index, "name": name, "faces": faces})
    if total > MAX_BATCH_FACES:
        raise WorkflowError("BATCH_TOO_COMPLEX", "Суммарный лимит партии — миллион треугольников с учётом копий.")
    return warnings


def last_plan_state(folder, state):
    result = state.get("result")
    if not result:
        return None
    base = state
    while base["revision"] > result["revision"]:
        snapshot = folder / f"rev-{base['revision']}" / "before.json"
        if not snapshot.is_file():
            return None
        previous = read_json(snapshot)
        if previous["revision"] >= base["revision"]:
            return None
        base = previous
    return base if base["revision"] == result["revision"] else None


def recover_failed_edit(folder, state):
    if state["status"] != "failed" or not state.get("result"):
        return state
    base = last_plan_state(folder, state)
    if not base or base["status"] not in {"review", "approved"}:
        return state
    return {**base, "revision_counter": state.get("revision_counter", state["revision"]),
            "error": {**state["error"], "failed_revision": state["revision"]}}


def next_plan_number(state):
    previous = state.get("result") or {}
    # Preserve the displayed number of plans saved before separate numbering.
    return previous.get("plan_number", previous.get("revision", 0)) + 1


def copies_only_revision(folder, state):
    base = last_plan_state(folder, state)
    if not base or state.get("pending_upload"):
        return False
    counts = state.get("model_counts", [])
    active_ids = {f"{index}-{copy}" for index, count in enumerate(counts) for copy in range(count)} - set(state.get("excluded_instances", []))
    return ((base.get("model_counts") != counts or base.get("excluded_instances", []) != state.get("excluded_instances", []))
            and {key: plate for key, plate in base.get("plate_assignments", {}).items() if key in active_ids}
            == state.get("plate_assignments", {})
            and all(base.get(key) == state.get(key) for key in ("prompt", "profile_id", "models", "model_suffixes")))


async def prepare(job_id: UUID, slicing: bool = False):
    folder = job_dir(job_id)
    path = folder / "status.json"
    state = read_json(path)

    current_step = "slice_model" if slicing else "check_complexity"

    def progress(step):
        nonlocal current_step
        current_step = step
        save_json(path, {**state, "status": "running", "step": step})

    revision = state["revision"]
    failure_status = "review" if slicing else "failed"

    def failed(error):
        failed_state = {**rollback_upload(folder, state), "status": failure_status, "step": current_step,
                        "error": {**error, "step": current_step}}
        save_json(path, recover_failed_edit(folder, failed_state))

    async with app.state.worker:
        try:
            if slicing:
                sliced = await slice_workflow(job_id, revision, state["result"].get("plates", [{"id": 1}]))
                save_json(path, {
                    **state, "status": "approved", "result": {**state["result"], **sliced},
                    "artifacts": list(artifact_paths(sliced["plates"])),
                })
            else:
                progress("check_complexity")
                warnings = await run_in_threadpool(pending_complexity, folder, state)
                if warnings:
                    save_json(path, {**state, "status": "awaiting_complexity", "complexity_warning": warnings})
                    return
                copies_only = copies_only_revision(folder, state)
                state["keep_remaining_positions"] = copies_only
                progress("inspect_model")
                result = await run_workflow(
                    job_id, folder, revision, state["prompt"], progress,
                    previous=state.get("result", {}).get("project"), history=state.get("history", []),
                    copies_only=copies_only,
                )
                state.pop("keep_remaining_positions", None)
                state.pop("pending_upload", None)
                state.pop("isolated_upload_plate", None)
                save_json(path, {**state, "status": "review", "result": {**result, "revision": revision, "plan_number": next_plan_number(state)}})

        except* WorkflowError as errors:
            exc = errors.exceptions[0]
            while isinstance(exc, BaseExceptionGroup):
                exc = exc.exceptions[0]
            failed({"code": exc.code, "message": str(exc)})
        except* Exception:
            logger.exception("Job %s failed", job_id)
            failed({
                "code": "INTERNAL", "message": "Внутренняя ошибка подготовки модели.",
            })


def rollback_upload(folder, state):
    base = state.get("pending_upload")
    if base is None:
        return state
    archive = folder / f"rev-{state['revision']}" / "failed-uploads"
    archive.mkdir(exist_ok=True)
    for index in range(len(base["models"]), len(state["models"])):
        for suffix in {state["model_suffixes"][index], ".stl"}:
            source = source_path(folder, index, suffix)
            if source.is_file():
                source.replace(archive / source.name)
    restored = {**state, **base}
    restored.pop("pending_upload", None)
    restored.pop("isolated_upload_plate", None)
    restored["complexity_accepted"] = {index: faces for index, faces in state.get("complexity_accepted", {}).items()
                                       if int(index) < len(base["models"])}
    return restored


@app.post("/api/jobs", status_code=202)
async def create_job(
    background: BackgroundTasks,
    model: Annotated[list[UploadFile], File(min_length=1)],
    profile_id: Annotated[Slug, Form()],
    prompt: Annotated[str, Form(min_length=1, max_length=4000)],
    model_counts: Annotated[str | None, Form(max_length=1024)] = None,
):
    if len(model) > MAX_MODELS:
        raise HTTPException(422, f"За один раз можно загрузить до {MAX_MODELS} файлов.")
    try:
        counts = counts_adapter.validate_json(model_counts) if model_counts is not None else [1] * len(model)
    except ValidationError as exc:
        raise HTTPException(422, "Количество копий должно быть целым числом.") from exc
    validate_counts(counts, len(model))
    if 0 in counts:
        raise HTTPException(422, "Для каждого загруженного файла укажите хотя бы одну копию.")
    names, suffixes = upload_metadata(model)
    if not prompt.strip():
        raise HTTPException(422, "Введите пожелания к печати.")

    job_id = uuid4()
    folder = job_dir(job_id)
    folder.mkdir()
    state = {
        "job_id": str(job_id), "status": "uploading", "revision": 1,
        "profile_id": profile_id, "prompt": prompt.strip(), "models": names, "model_suffixes": suffixes,
        "model_counts": counts,
    }
    path = folder / "status.json"
    save_json(path, state)
    try:
        await store_uploads(model, suffixes, folder)
        revision_folder = folder / "rev-1"
        revision_folder.mkdir()
        await run_in_threadpool(snapshot_profile, profile_id, revision_folder / "profile")
    except WorkflowError as exc:
        save_json(path, {**state, "status": "failed", "error": {"code": exc.code, "message": str(exc)}})
        raise HTTPException(422, {"code": exc.code, "message": str(exc)}) from exc
    except HTTPException as exc:
        for index, suffix in enumerate(suffixes):
            source_path(folder, index, suffix).unlink(missing_ok=True)
        save_json(path, {**state, "status": "failed", "error": {"code": "UPLOAD_REJECTED", "message": exc.detail}})
        raise
    finally:
        for file in model:
            await file.close()
    state["status"] = "queued"
    save_json(path, state)
    background.add_task(prepare, job_id)
    return state


@app.get("/api/jobs/{job_id}")
async def status(job_id: UUID):
    state = job_state(job_id)
    if state["status"] == "failed" and state.get("result"):
        state["layout_editable"] = compatible_layout(state, job_dir(job_id))
    return state


class Approval(Contract):
    revision: Annotated[int, Field(ge=1)]


@app.post("/api/jobs/{job_id}/restore-plan")
async def restore_plan(job_id: UUID, change: Approval):
    folder = job_dir(job_id)
    async with app.state.worker:
        state = job_state(job_id)
        if state["status"] != "failed" or change.revision != state["revision"]:
            raise HTTPException(409, "Версия проекта изменилась. Обновите страницу.")
        base = last_plan_state(folder, state)
        if not base or base["status"] not in {"review", "approved"}:
            raise HTTPException(409, "Снимок рабочего плана недоступен. Повторите подготовку через форму правок.")
        restored = {**base, "revision_counter": state.get("revision_counter", state["revision"])}
        save_json(folder / "status.json", restored)
    return restored


class ComplexityDecision(Approval):
    accept: StrictBool


@app.post("/api/jobs/{job_id}/complexity", status_code=202)
async def decide_complexity(job_id: UUID, decision: ComplexityDecision, background: BackgroundTasks):
    state = job_state(job_id)
    if state["status"] != "awaiting_complexity" or decision.revision != state["revision"]:
        raise HTTPException(409, "Эта версия уже не ожидает решения о сложности сетки.")
    folder = job_dir(job_id)
    warnings = state.pop("complexity_warning")
    if decision.accept:
        accepted = {**state.get("complexity_accepted", {}),
                    **{str(model["model_id"]): model["faces"] for model in warnings}}
        state.update(status="queued", complexity_accepted=accepted, step="check_complexity")
        background.add_task(prepare, job_id)
    else:
        state = rollback_upload(folder, state)
        base = folder / f"rev-{decision.revision}" / "before.json"
        if base.is_file():
            state = {**read_json(base), "revision_counter": decision.revision}
        else:
            state.update(status="cancelled")
    save_json(folder / "status.json", state)
    return state


class RevisionRequest(Approval):
    prompt: Annotated[str, Field(min_length=1, max_length=4000)]
    profile_id: Slug | None = None
    model_counts: list[Copies] | None = None
    plate_assignments: dict[str, PlateId] | None = None
    excluded_instances: list[str] | None = None
    remove_model_id: Annotated[int, Field(ge=0, strict=True)] | None = None


Coordinate = Annotated[FiniteFloat, Field(ge=-10_000, le=10_000)]


class InstanceRequest(Approval):
    instance_id: Annotated[str, Field(pattern=r"^\d{1,3}-\d{1,3}$")]


class PlacementRequest(InstanceRequest):
    plate_id: PlateId | None = None
    x_mm: Coordinate
    y_mm: Coordinate
    rotation_deg: Annotated[FiniteFloat, Field(ge=-360, le=360)] = 0.


class TransferRequest(InstanceRequest):
    plate_id: PlateId


class PlateRequest(Approval):
    plate_id: PlateId


def action_history(state):
    history = [*state.get("history", []), {"role": "user", "content": state.get("activity") or state["prompt"]}]
    result = state.get("result")
    if result and result["revision"] == state["revision"] and not state.get("plate_list_action"):
        history.append({"role": "assistant", "content": result["message"]})
    return history


def occupied_plate_ids(state):
    result = state.get("result", {})
    return {plate["id"] for plate in result.get("plates", [{"id": 1}] if result else [])}


@app.post("/api/jobs/{job_id}/plates")
@app.delete("/api/jobs/{job_id}/plates")
async def change_empty_plate(job_id: UUID, change: PlateRequest, request: Request):
    async with app.state.worker:
        state = job_state(job_id)
        recoverable = state["status"] == "failed" and compatible_layout(state, job_dir(job_id))
        if state["revision"] != change.revision or not (recoverable or state["status"] in {"review", "approved"}):
            raise HTTPException(409, "Откройте актуальную раскладку проекта.")
        if change.plate_id in occupied_plate_ids(state):
            raise HTTPException(409, "На этом столе уже размещены детали.")
        plates = set(state.get("reserved_plate_ids", []))
        if request.method == "POST":
            plates.add(change.plate_id)
        else:
            plates.discard(change.plate_id)
            state["plate_assignments"] = {instance: plate for instance, plate in state.get("plate_assignments", {}).items()
                                          if plate != change.plate_id}
        state["history"] = action_history(state)
        state["plate_list_action"] = True
        verb = "Добавлен" if request.method == "POST" else "Удалён"
        state["activity"] = f"{verb} пустой стол № {change.plate_id}."
        state["reserved_plate_ids"] = sorted(plates)
        save_json(job_dir(job_id) / "status.json", state)
    return {**state, "layout_editable": recoverable}


def editable_job(job_id, revision):
    state = job_state(job_id)
    if state["status"] not in {"review", "failed", "approved"} or state.get("revision") != revision:
        raise HTTPException(409, "Обновите задачу, чтобы редактировать текущую версию.")
    if state.get("revision_counter", revision) >= 20:
        raise HTTPException(409, "Достигнут лимит версий задачи.")
    return state


def queue_revision(job_id, state, change, background, activity=None):
    if not change.prompt.strip():
        raise HTTPException(422, "Опишите, что нужно изменить.")
    existing_counts = state.get("model_counts", [1] * len(state["models"]))
    counts = list(change.model_counts if change.model_counts is not None else existing_counts)
    removed = set(state.get("removed_model_ids", []))
    if change.remove_model_id is not None:
        index = change.remove_model_id
        if index >= len(existing_counts) or index in removed or len(counts) != len(existing_counts):
            raise HTTPException(422, "Выбранная модель отсутствует в проекте.")
        counts[index] = 0
        removed.add(index)
        activity = f"Удалена модель «{state['models'][index]}» со всеми экземплярами."
    if len(counts) != len(existing_counts):
        raise HTTPException(422, "Укажите количество для каждого исходного файла.")
    if any(counts[index] for index in removed):
        raise HTTPException(422, "Удалённую модель можно добавить заново через загрузку файлов.")
    instance_ids = {f"{index}-{number}" for index, count in enumerate(counts) for number in range(count)}
    if change.excluded_instances is not None and set(change.excluded_instances) - instance_ids:
        raise HTTPException(422, "Один из удаляемых экземпляров отсутствует в проекте.")
    excluded = set(change.excluded_instances if change.excluded_instances is not None
                   else state.get("excluded_instances", [])) & instance_ids
    instance_ids -= excluded
    if len(instance_ids) > MAX_INSTANCES:
        raise HTTPException(422, f"В проекте допустимо до {MAX_INSTANCES} активных экземпляров.")
    if not instance_ids:
        raise HTTPException(422, "В проекте должна остаться хотя бы одна деталь.")
    if change.plate_assignments is not None and change.plate_assignments.keys() - instance_ids:
        raise HTTPException(422, "Один из закрепляемых экземпляров отсутствует в проекте.")
    assignments = change.plate_assignments if change.plate_assignments is not None else {
        identifier: plate for identifier, plate in state.get("plate_assignments", {}).items()
        if identifier in instance_ids
    }
    history = action_history(state)
    state.pop("plate_list_action", None)
    result = state.get("result")
    revision = state.get("revision_counter", change.revision) + 1
    folder = job_dir(job_id)
    revision_folder = folder / f"rev-{revision}"
    revision_folder.mkdir(exist_ok=True)
    current_profile = folder / f"rev-{change.revision}" / "profile"
    profile_id = change.profile_id or state["profile_id"]
    if (state.get("error", {}).get("code") == "LAYOUT_TIMEOUT" and profile_id == state["profile_id"]
            and change.prompt.strip() == state["prompt"] and result):
        layout = result["project"]["orientation"]
        previous_ids = {item.get("instance_id") for item in layout.get("parts", [layout])}
        targets = {assignments.get(identifier) for identifier in instance_ids - previous_ids}
        if previous_ids <= instance_ids and len(targets) == 1:
            plate_id = targets.pop()
            if plate_id is not None and plate_id not in occupied_plate_ids(state):
                state["isolated_upload_plate"] = plate_id
    try:
        if profile_id == state["profile_id"] and current_profile.is_dir():
            shutil.copytree(current_profile, revision_folder / "profile")
        else:
            snapshot_profile(profile_id, revision_folder / "profile")
    except WorkflowError as exc:
        raise HTTPException(422, {"code": exc.code, "message": str(exc)}) from exc
    save_json(revision_folder / "before.json", job_state(job_id))
    state.pop("error", None)
    state.pop("approved_revision", None)
    state.pop("artifacts", None)
    changes = []
    if profile_id != state["profile_id"]:
        changes.append(f"Профиль печати · {profile_id}")
    if counts != existing_counts:
        changes.append("Количество копий · " + ", ".join(
            f"{name} × {count}" for name, count, old in zip(state["models"], counts, existing_counts) if count != old))
    for identifier in sorted(excluded - set(state.get("excluded_instances", []))):
        index, copy = map(int, identifier.split("-"))
        changes.append(f"Убран экземпляр {copy + 1} · {state['models'][index]}")
    if change.plate_assignments is not None and not changes and not activity:
        changes.append("Обновлено назначение столов")
    if change.prompt.strip() != state["prompt"] or not changes:
        changes.append(change.prompt.strip())
    state["activity"] = activity or ". ".join(changes)
    manual = [identifier for identifier in state.get("manual_instances", [])
              if profile_id == state["profile_id"] and identifier in assignments
              and assignments[identifier] == state.get("plate_assignments", {}).get(identifier)]
    state.update(status="queued", revision=revision, revision_counter=revision, profile_id=profile_id, prompt=change.prompt.strip(), history=history,
                 model_counts=counts, plate_assignments=assignments, excluded_instances=sorted(excluded),
                 manual_instances=manual, removed_model_ids=sorted(removed))
    save_json(folder / "status.json", state)
    background.add_task(prepare, job_id)
    return state


@app.post("/api/jobs/{job_id}/revise", status_code=202)
async def revise(job_id: UUID, change: RevisionRequest, background: BackgroundTasks):
    return queue_revision(job_id, editable_job(job_id, change.revision), change, background)


def build_manual_preview(source, staging, change, old_result, reserved_plates):
    from mcp_worker import prepare_preview
    from nesting import fixed_placement, move_part

    project = {**old_result["project"]}
    orientation = project["orientation"]
    parts = orientation.get("parts", [orientation])
    index = next((index for index, part in enumerate(parts) if part.get("instance_id") == change.instance_id), None)
    if index is None:
        raise WorkflowError("PLACEMENT_NOT_FOUND", "Выберите деталь, которая уже размещена на столе.")
    part = parts[index]
    transfer = isinstance(change, TransferRequest)
    plate_id = change.plate_id or part.get("plate_id", 1)
    new_plate = plate_id not in reserved_plates and all(item.get("plate_id", 1) != plate_id for item in parts)
    meshes = {}

    def mesh_for(item):
        model_id = item.get("model_id", 0)
        if model_id not in meshes:
            meshes[model_id] = mesh_from_stl(source_path(source.parent, model_id))
        return meshes[model_id]

    neighbors = [fixed_placement(mesh_for(other), other, i) for i, other in enumerate(parts)
                 if i != index and other.get("plate_id", 1) == plate_id]
    profile = load_profile(source / "profile")
    if transfer:
        center = tuple(origin + extent / 2 for origin, extent in zip(profile.bed_origin_mm, profile.bed_size_mm[:2]))
        if part.get("plate_id", 1) == plate_id and part.get("bounds_xy_mm"):
            left, bottom, right, top = part["bounds_xy_mm"]
            center = ((left + right) / 2, (bottom + top) / 2)
        moved = move_part(mesh_for(part), part, neighbors, profile, center, 0., automatic=True)
        moved.update(plate_id=plate_id)
        moved.pop("manual_position", None)
        target = "новый стол" if new_plate else "стол"
        activity = f"Перенос «{part['name']}» (экз. {part.get('copy_number', 1)}) на {target} № {plate_id}."
        message = f"Деталь размещена на столе № {plate_id}. Настройки печати сохранены."
    else:
        moved = move_part(mesh_for(part), part, neighbors, profile, (change.x_mm, change.y_mm), change.rotation_deg)
        moved["plate_id"] = plate_id
        activity = f"Ручное размещение «{part['name']}» на столе № {plate_id} · X {change.x_mm:.1f}, Y {change.y_mm:.1f} мм, доворот {change.rotation_deg:g}°."
        message = "Положение детали изменено вручную. Профиль и настройки печати сохранены."
    if "parts" in orientation:
        parts[index] = moved
    else:
        project["orientation"] = moved

    shutil.copytree(source / "profile", staging / "profile")
    shutil.copyfile(source / "geometry.json", staging / "geometry.json")
    save_json(staging / "project.json", project)
    reused_report = {key: old_result[key] for key in ("bridge", "warnings", "risks") if key in old_result} if transfer else None
    return project, prepare_preview(staging, reused_report), plate_id, activity, message


def compatible_layout(state, folder):
    result = state.get("result")
    if not result:
        return False
    if result["revision"] == state["revision"]:
        return True
    old_profile = folder / f"rev-{result['revision']}" / "profile" / "profile.json"
    requested_profile = folder / f"rev-{state['revision']}" / "profile" / "profile.json"
    if not old_profile.is_file() or not requested_profile.is_file() or read_json(old_profile) != read_json(requested_profile):
        return False
    layout = result["project"]["orientation"]
    prior = {item.get("instance_id") for item in [*layout.get("parts", [layout]), *layout.get("unplaced", [])]}
    counts = state.get("model_counts", [1] * len(state["models"]))
    requested = {f"{index}-{copy}" for index, count in enumerate(counts) for copy in range(count)}
    return prior == requested.difference(state.get("excluded_instances", []))


@app.post("/api/jobs/{job_id}/placement")
async def edit_placement(job_id: UUID, change: PlacementRequest | TransferRequest):
    folder = job_dir(job_id)
    async with app.state.worker:
        state = editable_job(job_id, change.revision)
        if not compatible_layout(state, folder):
            raise HTTPException(409, "Сначала подготовьте актуальную раскладку.")
        old_result = state["result"]
        source = folder / f"rev-{old_result['revision']}"
        revision = state.get("revision_counter", change.revision) + 1
        with TemporaryDirectory(prefix="layout-", dir=folder) as temp:
            staging = Path(temp)
            try:
                project, preview, plate_id, activity, message = await run_in_threadpool(
                    build_manual_preview, source, staging, change, old_result, state.get("reserved_plate_ids", []),
                )
            except WorkflowError as exc:
                raise HTTPException(422, {"code": exc.code, "message": str(exc)}) from exc
            # A different request may have approved or edited the plan during rendering.
            current = editable_job(job_id, change.revision)
            if current["status"] != state["status"]:
                raise HTTPException(409, "Версия плана изменилась. Откройте актуальную раскладку.")
            result = {key: value for key, value in state["result"].items()
                      if key not in {"metrics", "slice_warning", "execution"}}
            result.update(preview, revision=revision, plan_number=next_plan_number(state), project=project, message=message)
            state["reserved_plate_ids"] = sorted(set(state.get("reserved_plate_ids", [])) | occupied_plate_ids(state))
            assignments = {**state.get("plate_assignments", {}), change.instance_id: plate_id}
            manual = set(state.get("manual_instances", []))
            if isinstance(change, TransferRequest):
                manual.discard(change.instance_id)
            else:
                manual.add(change.instance_id)
            history = action_history(state)
            state.pop("plate_list_action", None)
            for key in ("error", "approved_revision", "artifacts", "step"):
                state.pop(key, None)
            state.update(status="review", revision=revision, revision_counter=revision, plate_assignments=assignments,
                         manual_instances=sorted(manual), result=result, history=history, activity=activity)
            destination = folder / f"rev-{revision}"
            if destination.is_dir():
                destination.rmdir()
            staging.rename(destination)
            try:
                save_json(folder / "status.json", state)
            except OSError:
                destination.rename(staging)
                raise
    return state


@app.post("/api/jobs/{job_id}/models", status_code=202)
async def add_models(
    job_id: UUID, background: BackgroundTasks,
    revision: Annotated[int, Form(ge=1)],
    model: Annotated[list[UploadFile], File(min_length=1)],
    plate_id: Annotated[int | None, Form(ge=1, le=MAX_INSTANCES)] = None,
):
    folder = job_dir(job_id)
    try:
        state = editable_job(job_id, revision)
        names, suffixes = upload_metadata(model)
        start = len(state["models"])
        counts = state.get("model_counts", [1] * start)
        if start + len(model) > MAX_MODELS or sum(counts) - len(state.get("excluded_instances", [])) + len(model) > MAX_INSTANCES:
            raise HTTPException(422, f"В одном проекте можно хранить до {MAX_MODELS} источников и {MAX_INSTANCES} деталей.")
        existing_suffixes = state.get("model_suffixes", [".stl"] * start)
        previous_size = sum(source_path(folder, index, suffix).stat().st_size
                            for index, suffix in enumerate(existing_suffixes))
        with TemporaryDirectory(prefix="add-", dir=folder) as temp:
            staged = Path(temp)
            await store_uploads(model, suffixes, staged, previous_size)
            state = editable_job(job_id, revision)
            assignments = None
            base = {
                "models": state["models"], "model_counts": counts, "model_suffixes": existing_suffixes,
                "plate_assignments": state.get("plate_assignments", {}),
            }
            if plate_id is not None:
                if plate_id not in occupied_plate_ids(state) and plate_id not in state.get("reserved_plate_ids", []):
                    raise HTTPException(409, "Выбранный стол больше недоступен.")
                assignments = {**state.get("plate_assignments", {}),
                               **{f"{index}-0": plate_id for index in range(start, start + len(model))}}
                if plate_id not in occupied_plate_ids(state):
                    state["isolated_upload_plate"] = plate_id
            state.update(models=[*state["models"], *names],
                         model_suffixes=[*existing_suffixes, *suffixes], model_counts=[*counts, *([1] * len(model))],
                         pending_upload=base)
            added = []
            try:
                for index, suffix in enumerate(suffixes):
                    target = source_path(folder, start + index, suffix)
                    source_path(staged, index, suffix).replace(target)
                    added.append(target)
                activity = "Добавлены модели · " + ", ".join(names)
                if plate_id is not None:
                    activity += f" · стол № {plate_id}"
                return queue_revision(job_id, state, RevisionRequest(
                    revision=revision, prompt=state["prompt"], plate_assignments=assignments,
                ), background, activity)
            except Exception:
                for target in added:
                    target.unlink(missing_ok=True)
                raise
    finally:
        for file in model:
            await file.close()


@app.post("/api/jobs/{job_id}/approve", status_code=202)
async def approve(job_id: UUID, approval: Approval, background: BackgroundTasks):
    state = job_state(job_id)
    if state.get("revision") != approval.revision:
        raise HTTPException(409, "Версия плана изменилась. Проверьте актуальный предпросмотр.")
    if state["status"] in {"slicing", "approved"}:
        return state
    if state["status"] != "review":
        raise HTTPException(409, "План ещё недоступен для подтверждения.")
    if state["result"]["project"]["orientation"].get("unplaced"):
        raise HTTPException(409, "Сначала разместите или исключите детали, для которых не найден стол.")
    state.pop("error", None)
    state.update(status="slicing", approved_revision=approval.revision, step="slice_model")
    save_json(job_dir(job_id) / "status.json", state)
    background.add_task(prepare, job_id, slicing=True)
    return state


@app.get("/api/jobs/{job_id}/preview/{revision}.stl")
async def preview(job_id: UUID, revision: int, plate: int = 1):
    state = job_state(job_id)
    if not 1 <= revision <= state.get("result", {}).get("revision", 0):
        raise HTTPException(404, "Предпросмотр не найден.")
    if not 1 <= plate <= MAX_INSTANCES:
        raise HTTPException(404, "Стол не найден.")
    path = plate_folder(job_dir(job_id) / f"rev-{revision}", plate) / "preview.stl"
    if not path.is_file():
        raise HTTPException(404, "Предпросмотр не найден.")
    return FileResponse(path, media_type="model/stl")


@app.get("/api/jobs/{job_id}/artifacts/{name}")
async def artifact(job_id: UUID, name: str):
    state = job_state(job_id)
    offered = artifact_paths(state.get("result", {}).get("plates", []))
    if name not in offered:
        raise HTTPException(404, "Артефакт не найден.")
    if state["status"] != "approved":
        raise HTTPException(409, "Подтвердите результат перед скачиванием.")
    folder = job_dir(job_id)
    if "revision" in state:
        folder /= f"rev-{state['revision']}"
    plate, filename = offered[name]
    path = plate_folder(folder, plate) / "output" / filename
    if not path.is_file():
        raise HTTPException(404, "Артефакт не найден.")
    return FileResponse(path, filename=name, media_type="application/octet-stream")


@app.get("/api/jobs/{job_id}/toolpaths/{revision}/{plate_id}")
async def toolpaths(job_id: UUID, revision: int, plate_id: int, layer: int | None = None):
    def available_gcode():
        state = job_state(job_id)
        if state["status"] != "approved" or state["revision"] != revision:
            raise HTTPException(409, "Предпросмотр доступен для текущей нарезанной версии.")
        if plate_id not in {plate["id"] for plate in state.get("result", {}).get("plates", [{"id": 1}])}:
            raise HTTPException(404, "Стол не найден.")
        folder = plate_folder(job_dir(job_id) / f"rev-{revision}", plate_id)
        path = folder / "output" / "result.gcode"
        if not path.is_file():
            raise HTTPException(404, "G-code стола не найден.")
        return path

    async with app.state.toolpaths:
        path = available_gcode()
        try:
            directory, layers = await run_in_threadpool(cache_layers, path)
        except WorkflowError as exc:
            raise HTTPException(422, {"code": exc.code, "message": str(exc)}) from exc
        available_gcode()
    if layer is None:
        return {"layers": layers}
    if not 1 <= layer <= len(layers):
        raise HTTPException(404, "Слой не найден.")
    return FileResponse(directory / f"{layer}.json", media_type="application/json")



@app.websocket("/api/jobs/{job_id}/events")
async def events(socket: WebSocket, job_id: UUID):
    await socket.accept()
    previous = None
    try:
        while True:
            state = job_state(job_id)
            if state != previous:
                await socket.send_json(state)
                previous = state
            if state["status"] in {"review", "approved", "failed", "awaiting_complexity", "cancelled"}:
                await socket.close()
                return
            try:
                await asyncio.wait_for(socket.receive_text(), timeout=1)
            except TimeoutError:
                pass
    except HTTPException:
        await socket.close(code=1008, reason="Unknown job")
    except WebSocketDisconnect:
        pass
