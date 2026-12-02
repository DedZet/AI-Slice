import asyncio
import logging
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response

from pydantic import Field, TypeAdapter, ValidationError

from agent import run_workflow, slice_workflow
from geometry import mesh_from_stl
from model_import import INPUT_SUFFIXES, normalize_model, source_path
from contracts import ARTIFACTS, MAX_INSTANCES, MAX_MODELS, Contract, JOBS, Slug, WorkflowError, checked_profile, job_dir, plate_folder, profile_manifests, read_json, save_json, snapshot_profile

MAX_UPLOAD = 16 * 1024**2
MAX_BATCH_UPLOAD = 128 * 1024**2
Copies = Annotated[int, Field(ge=0, le=MAX_INSTANCES, strict=True)]
PlateId = Annotated[int, Field(ge=1, le=MAX_INSTANCES, strict=True)]
counts_adapter = TypeAdapter(list[Copies])
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    JOBS.mkdir(parents=True, exist_ok=True)
    app.state.worker = asyncio.Semaphore(1)
    for path in JOBS.glob("*/status.json"):
        state = read_json(path)
        if state["status"] in {"uploading", "queued", "running", "slicing"}:
            interrupted_slice = state["status"] == "slicing"
            save_json(path, {**state, "status": "review" if interrupted_slice else "failed", "error": {
                "code": "INTERRUPTED", "message": (
                    "Нарезка прервана. Можно подтвердить план снова." if interrupted_slice
                    else "Подготовка прервана перезапуском сервера."
                ),
            }})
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
        return read_json(job_dir(job_id) / "status.json")
    except FileNotFoundError as exc:
        raise HTTPException(404, "Задача не найдена.") from exc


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
                    raise HTTPException(413, "Лимит одного файла модели составляет 16 МиБ.")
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


def build_upload_preview(folder, suffix, contents):
    source = source_path(folder, 0, suffix)
    source.write_bytes(contents)
    target = source_path(folder, 0)
    normalize_model(source, target)
    return mesh_from_stl(target).export(file_type="stl")


@app.post("/api/model-preview")
async def upload_preview(model: Annotated[UploadFile, File()]):
    try:
        suffix = Path(model.filename or "").suffix.lower()
        if suffix not in INPUT_SUFFIXES:
            raise HTTPException(415, "Поддерживаются STL, 3MF, STEP и STP.")
        contents = await model.read(MAX_UPLOAD + 1)
        if not contents or len(contents) > MAX_UPLOAD:
            raise HTTPException(413 if contents else 422, "Файл должен содержать модель размером до 16 МиБ.")
        async with app.state.worker:
            with TemporaryDirectory(prefix="preview-", dir=JOBS) as path:
                preview = await run_in_threadpool(build_upload_preview, Path(path), suffix, contents)
        return Response(preview, media_type="model/stl")
    except WorkflowError as exc:
        raise HTTPException(422, {"code": exc.code, "message": str(exc)}) from exc
    finally:
        await model.close()


async def prepare(job_id: UUID, slicing: bool = False):
    folder = job_dir(job_id)
    path = folder / "status.json"
    state = read_json(path)

    def progress(step):
        save_json(path, {**state, "status": "running", "step": step})

    revision = state["revision"]
    failure_status = "review" if slicing else "failed"
    async with app.state.worker:
        try:
            if slicing:
                sliced = await slice_workflow(job_id, revision, state["result"].get("plates", [{"id": 1}]))
                save_json(path, {
                    **state, "status": "approved", "result": {**state["result"], **sliced},
                    "artifacts": list(artifact_paths(sliced["plates"])),
                })
            else:
                result = await run_workflow(
                    job_id, folder, revision, state["prompt"], progress,
                    previous=state.get("result", {}).get("project"), history=state.get("history", []),
                )
                save_json(path, {**state, "status": "review", "result": {**result, "revision": revision}})

        except* WorkflowError as errors:
            exc = errors.exceptions[0]
            while isinstance(exc, BaseExceptionGroup):
                exc = exc.exceptions[0]
            save_json(path, {**state, "status": failure_status, "error": {"code": exc.code, "message": str(exc)}})
        except* Exception:
            logger.exception("Job %s failed", job_id)
            save_json(path, {**state, "status": failure_status, "error": {
                "code": "INTERNAL", "message": "Внутренняя ошибка подготовки модели.",
            }})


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
    return job_state(job_id)


class Approval(Contract):
    revision: Annotated[int, Field(ge=1)]


class RevisionRequest(Approval):
    prompt: Annotated[str, Field(min_length=1, max_length=4000)]
    profile_id: Slug | None = None
    model_counts: list[Copies] | None = None
    plate_assignments: dict[str, PlateId] | None = None
    excluded_instances: list[str] | None = None


def editable_job(job_id, revision):
    state = job_state(job_id)
    if state["status"] not in {"review", "failed", "approved"} or state.get("revision") != revision:
        raise HTTPException(409, "Обновите задачу, чтобы редактировать текущую версию.")
    if revision >= 20:
        raise HTTPException(409, "Достигнут лимит версий задачи.")
    return state


def queue_revision(job_id, state, change, background):
    if not change.prompt.strip():
        raise HTTPException(422, "Опишите, что нужно изменить.")
    existing_counts = state.get("model_counts", [1] * len(state["models"]))
    counts = validate_counts(change.model_counts if change.model_counts is not None else existing_counts, len(existing_counts))
    instance_ids = {f"{index}-{number}" for index, count in enumerate(counts) for number in range(count)}
    if change.excluded_instances is not None and set(change.excluded_instances) - instance_ids:
        raise HTTPException(422, "Один из удаляемых экземпляров отсутствует в проекте.")
    excluded = set(change.excluded_instances if change.excluded_instances is not None
                   else state.get("excluded_instances", [])) & instance_ids
    instance_ids -= excluded
    if not instance_ids:
        raise HTTPException(422, "В проекте должна остаться хотя бы одна деталь.")
    if change.plate_assignments is not None and change.plate_assignments.keys() - instance_ids:
        raise HTTPException(422, "Один из закрепляемых экземпляров отсутствует в проекте.")
    assignments = change.plate_assignments if change.plate_assignments is not None else {
        identifier: plate for identifier, plate in state.get("plate_assignments", {}).items()
        if identifier in instance_ids
    }
    history = [*state.get("history", []), {"role": "user", "content": state["prompt"]}]
    result = state.get("result")
    if result and result["revision"] == change.revision:
        history.append({"role": "assistant", "content": result["message"]})
    revision = change.revision + 1
    folder = job_dir(job_id)
    revision_folder = folder / f"rev-{revision}"
    revision_folder.mkdir(exist_ok=True)
    current_profile = folder / f"rev-{change.revision}" / "profile"
    profile_id = change.profile_id or state["profile_id"]
    try:
        if profile_id == state["profile_id"] and current_profile.is_dir():
            shutil.copytree(current_profile, revision_folder / "profile")
        else:
            snapshot_profile(profile_id, revision_folder / "profile")
    except WorkflowError as exc:
        raise HTTPException(422, {"code": exc.code, "message": str(exc)}) from exc
    state.pop("error", None)
    state.pop("approved_revision", None)
    state.pop("artifacts", None)
    state.update(status="queued", revision=revision, profile_id=profile_id, prompt=change.prompt.strip(), history=history,
                 model_counts=counts, plate_assignments=assignments, excluded_instances=sorted(excluded))
    save_json(folder / "status.json", state)
    background.add_task(prepare, job_id)
    return state


@app.post("/api/jobs/{job_id}/revise", status_code=202)
async def revise(job_id: UUID, change: RevisionRequest, background: BackgroundTasks):
    return queue_revision(job_id, editable_job(job_id, change.revision), change, background)


@app.post("/api/jobs/{job_id}/models", status_code=202)
async def add_models(
    job_id: UUID, background: BackgroundTasks,
    revision: Annotated[int, Form(ge=1)],
    model: Annotated[list[UploadFile], File(min_length=1)],
):
    folder = job_dir(job_id)
    try:
        state = editable_job(job_id, revision)
        names, suffixes = upload_metadata(model)
        start = len(state["models"])
        counts = state.get("model_counts", [1] * start)
        if start + len(model) > MAX_MODELS or sum(counts) + len(model) > MAX_INSTANCES:
            raise HTTPException(422, f"В одном проекте можно хранить до {MAX_MODELS} источников и {MAX_INSTANCES} деталей.")
        existing_suffixes = state.get("model_suffixes", [".stl"] * start)
        previous_size = sum(source_path(folder, index, suffix).stat().st_size
                            for index, suffix in enumerate(existing_suffixes))
        with TemporaryDirectory(prefix="add-", dir=folder) as temp:
            staged = Path(temp)
            await store_uploads(model, suffixes, staged, previous_size)
            state = editable_job(job_id, revision)
            state.update(models=[*state["models"], *names],
                         model_suffixes=[*existing_suffixes, *suffixes], model_counts=[*counts, *([1] * len(model))])
            added = []
            try:
                for index, suffix in enumerate(suffixes):
                    target = source_path(folder, start + index, suffix)
                    source_path(staged, index, suffix).replace(target)
                    added.append(target)
                return queue_revision(job_id, state, RevisionRequest(revision=revision, prompt=state["prompt"]), background)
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
            if state["status"] in {"review", "approved", "failed"}:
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
