"""MCP adapter. Each stdio process handles one API-created job."""
import os
import hashlib
import json
import shutil
from functools import wraps
from typing import Annotated, Any, Literal
from uuid import UUID
from zipfile import ZipFile

import numpy as np
import trimesh
from mcp.server.mcpserver import MCPServer
from pydantic import Field

from contracts import ARTIFACTS, MAX_BATCH_FACES, Slug, WorkflowError, job_dir, load_profile, plate_folder, process_summary, read_json, save_json
from geometry import EPS, inspect, measure_bridges, mesh_from_stl, orientations
from model_import import normalize_model, source_path
from orca import run_orca, write_plate

mcp = MCPServer("AI-SLICE")


def operation(function):
    @wraps(function)
    def invoke(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except WorkflowError as exc:
            return {"error": {"code": exc.code, "message": str(exc)}}
    return mcp.tool(structured_output=True)(invoke)


def folder_for(job_id: UUID):
    folder = job_dir(job_id) / f"rev-{int(os.environ['AISLICE_REVISION'])}"
    if str(job_id) != os.getenv("AISLICE_JOB_ID") or not (folder / "profile/profile.json").is_file():
        raise WorkflowError("JOB_NOT_FOUND", "Задача недоступна этому процессу MCP.")
    return folder


def previous(folder, filename):
    try:
        return read_json(folder / filename)
    except FileNotFoundError as exc:
        raise WorkflowError("STEP_ORDER", "Сначала выполните предыдущий этап.") from exc


def active_copies(state, index):
    counts = state.get("model_counts", [1] * len(state.get("models", ["Модель 1"])))
    excluded = set(state.get("excluded_instances", []))
    return [copy for copy in range(counts[index]) if f"{index}-{copy}" not in excluded]


def model_meshes(folder):
    state = previous(folder.parent, "status.json")
    names = state.get("models", ["Модель 1"])
    suffixes = state.get("model_suffixes", [".stl"] * len(names))
    for index, (name, suffix) in enumerate(zip(names, suffixes, strict=True)):
        if not active_copies(state, index):
            continue
        target = source_path(folder.parent, index)
        try:
            normalize_model(source_path(folder.parent, index, suffix), target)
            yield index, name, mesh_from_stl(target)
        except WorkflowError as exc:
            raise WorkflowError(exc.code, f"Модель {index + 1} ({name}). {exc}") from exc


@operation
def inspect_model(job_id: UUID) -> dict[str, Any]:
    """Validate geometry and measure bounds, volume, mass center and wall thickness across all faces."""
    folder = folder_for(job_id)
    profile = load_profile(folder / "profile")
    cache_dir = folder.parent / "geometry-cache"
    cache_dir.mkdir(exist_ok=True)
    models = []
    state = previous(folder.parent, "status.json")
    triangles = 0
    for index, name, mesh in model_meshes(folder):
        triangles += len(active_copies(state, index)) * len(mesh.faces)
        if triangles > MAX_BATCH_FACES:
            raise WorkflowError("BATCH_TOO_COMPLEX", "Суммарный лимит партии — миллион граней с учётом копий.")
        source = source_path(folder.parent, index).stat()
        key = f"{index}-{source.st_mtime_ns}-{source.st_size}-{profile.min_wall_mm}"
        cached = cache_dir / f"{key}.json"
        data = read_json(cached) if cached.is_file() else inspect(mesh, profile)
        if not cached.exists():
            save_json(cached, data)
        models.append({"model_id": index, "name": name, **data})
    if len(models) == 1:
        data = models[0]
    else:
        walls = [model["min_sampled_wall_mm"] for model in models if model["min_sampled_wall_mm"] is not None]
        data = {
            "models": models,
            "min_sampled_wall_mm": min(walls, default=None),
            "thin_wall_samples": sum(model["thin_wall_samples"] for model in models),
            "wall_faces_probed": sum(model["wall_faces_probed"] for model in models),
            "wall_faces_measured": sum(model["wall_faces_measured"] for model in models),
            "wall_unresolved_samples": sum(model["wall_unresolved_samples"] for model in models),
            "wall_probe_step_mm": max(model["wall_probe_step_mm"] for model in models),
        }
    save_json(folder / "geometry.json", data)
    return data


@operation
def analyze_orientations(
    job_id: UUID, load_model_xyz: tuple[float, float, float] = (0, 0, 0),
    priority: Literal["balanced", "stability", "min-support"] = "balanced",
) -> dict[str, Any]:
    """Rank poses by contact, stability and overhang; distribute instances across build plates."""
    folder = folder_for(job_id)
    previous(folder, "geometry.json")
    profile = load_profile(folder / "profile")
    state = previous(folder.parent, "status.json")
    assignments = state.get("plate_assignments", {})
    models = {index: (name, mesh) for index, name, mesh in model_meshes(folder)}
    copies = {index: active_copies(state, index) for index in models}
    latest = state.get("result", {}).get("project", {}).get("orientation", {})
    existing = latest.get("parts", [latest]) if latest else []
    ids = {f"{index}-{number}" for index, numbers in copies.items() for number in numbers}
    if (state.get("keep_remaining_positions") and ids < {p.get("instance_id") for p in existing}):
        parts = [p for p in existing if p["instance_id"] in ids]
        pose = {"id": "layout-1", "parts": parts, "unplaced": [],
                "minimum_gap_mm": latest.get("minimum_gap_mm", 2.0),
                **{key: sum(p[key] for p in parts) for key in ("contact_mm2", "overhang_mm2", "support_proxy_mm3", "score")}}
        save_json(folder / "orientations.json", {"load_model_xyz": load_model_xyz, "priority": priority, "choices": [pose]})
        return {"orientations": [{k: v for k, v in pose.items() if k != "parts"}]}
    plate_id = state.get("isolated_upload_plate")
    preserved, preserved_unplaced = [], []
    if plate_id is not None:
        preserved = existing
        preserved_unplaced = latest.get("unplaced", [])
        previous_ids = {item["instance_id"] for item in [*preserved, *preserved_unplaced]}
        copies = {index: [copy for copy in selected if f"{index}-{copy}" not in previous_ids]
                  for index, selected in copies.items()}
        models = {index: model for index, model in models.items() if copies[index]}
    multi = bool(preserved or preserved_unplaced or state.get("manual_instances")) or sum(map(len, copies.values())) > 1
    singleton_upload = plate_id is not None and sum(map(len, copies.values())) == 1
    ranked = {}
    for index, (_, mesh) in models.items():
        try:
            ranked[index] = orientations(mesh, profile, load_model_xyz, free_yaw=multi and not singleton_upload, priority=priority)
        except WorkflowError as exc:
            if not multi or exc.code != "DOES_NOT_FIT":
                raise
            ranked[index] = []
    choices = next(iter(ranked.values()))
    if multi:
        from nesting import MIN_GAP_MM, SUPPORT_RESERVE_MM, pack_plates

        indices = list(models)
        pools = [(models[index][1], ranked[index]) for index in indices]
        instances = [
            {"model_id": position, "instance_id": f"{index}-{number}", "name": name, "copy_number": number + 1}
            for position, (index, (name, _)) in enumerate(models.items())
            for number in copies[index]
        ]
        preferred_plates = {}
        if assignments and latest:
            earlier = latest
            preferred_plates = {part["instance_id"]: part.get("plate_id", 1)
                                for part in earlier.get("parts", [earlier]) if part.get("instance_id")}
        fixed_parts = {
            part["instance_id"]: part for part in latest.get("parts", [latest])
            if part.get("manual_position") and part.get("instance_id") in state.get("manual_instances", [])
        }
        if singleton_upload:
            instance = instances[0]
            capacity = np.asarray(profile.bed_size_mm[:2]) - 2 * profile.margin_mm
            pose = next((pose for pose in choices if (
                np.asarray(pose["extents_mm"][:2]) + (2 * SUPPORT_RESERVE_MM if pose["overhang_mm2"] > EPS else 0)
                <= capacity + EPS
            ).all()), None)
            parts = [{**pose, **instance, "plate_id": plate_id}] if pose is not None else []
            unplaced = [{**instance, "reason": f"На столе № {plate_id} не найдено допустимое положение."}] if pose is None else []
        else:
            target_assignments = {item["instance_id"]: assignments[item["instance_id"]] for item in instances
                                  if item["instance_id"] in assignments}
            parts, unplaced = pack_plates(pools, instances, profile, target_assignments, preferred_plates, fixed_parts)
        for part in [*parts, *unplaced]:
            part["model_id"] = indices[part["model_id"]]
        parts = [*preserved, *parts]
        unplaced = [*preserved_unplaced, *unplaced]
        choices = [{
            "id": "layout-1", "parts": parts, "minimum_gap_mm": MIN_GAP_MM,
            "unplaced": unplaced,
            **{key: sum(part[key] for part in parts) for key in
               ("contact_mm2", "overhang_mm2", "support_proxy_mm3", "score")},
        }]
    else:
        index, (name, _) = next(iter(models.items()))
        copy = copies[index][0]
        instance_id = f"{index}-{copy}"
        choices = [
            {**part, "model_id": index, "instance_id": instance_id, "name": name, "copy_number": copy + 1,
             "plate_id": assignments.get(instance_id, 1)}
            for part in choices
        ]
    save_json(folder / "orientations.json", {"load_model_xyz": load_model_xyz, "priority": priority, "choices": choices})
    brief = []
    for choice in choices:
        item = {key: value for key, value in choice.items() if key not in {"model_to_plate", "parts"}}
        if multi:
            item["plate_count"] = len({part["plate_id"] for part in choice["parts"]})
            item["placed_count"] = len(choice["parts"])
        brief.append(item)
    return {"orientations": brief}


@operation
def set_parameters(
    job_id: UUID, orientation_id: Slug, variant_id: Slug,
    rationale: Annotated[str, Field(max_length=1000)] = "",
) -> dict[str, Any]:
    """Select a measured pose and one process variant from the approved catalog."""
    folder = folder_for(job_id)
    data = previous(folder, "orientations.json")
    profile = load_profile(folder / "profile")
    pose = next((item for item in data["choices"] if item["id"] == orientation_id), None)
    variant = next((item for item in profile.variants if item.id == variant_id), None)
    if pose is None or variant is None:
        raise WorkflowError("INVALID_SELECTION", "Выберите доступную ориентацию и вариант профиля.")
    if pose["overhang_mm2"] > EPS and variant.supports == "none":
        raise WorkflowError("SUPPORT_REQUIRED", "Для выбранной ориентации требуется профиль с поддержками.")
    project = {
        "material": profile.material, "printer": profile.printer, "bed_type": profile.bed_type,
        "variant": variant.model_dump(mode="json", exclude={"process"}), "orientation": pose,
        "load_model_xyz": data["load_model_xyz"], "rationale": rationale,
        "layout_priority": data.get("priority", "balanced"),
        "bed_origin_mm": profile.bed_origin_mm,
        "bed_size_mm": profile.bed_size_mm,
        "settings": process_summary(folder / "profile", variant.id),
    }
    save_json(folder / "project.json", project)
    return project


@operation
def preview_model(job_id: UUID) -> dict[str, Any]:
    """Prepare the oriented mesh and flag risks before asking the user to approve."""
    return prepare_preview(folder_for(job_id))


def prepare_preview(folder, reused_report=None):
    geometry = previous(folder, "geometry.json")
    project = previous(folder, "project.json")
    orientation = project["orientation"]
    parts = orientation.get("parts", [orientation])
    profile = load_profile(folder / "profile")
    sources = {index: mesh for index, _, mesh in model_meshes(folder)}
    plate_parts = {}
    preview_parts = {}
    bridge_cache = {}
    bridges = []
    for part in parts:
        plate_parts.setdefault(part.get("plate_id", 1), []).append(part)
    for plate_id, placements in plate_parts.items():
        directory = plate_folder(folder, plate_id)
        directory.mkdir(exist_ok=True)
        meshes = []
        for part in placements:
            mesh = sources[part.get("model_id", 0)].copy()
            matrix = np.asarray(part["model_to_plate"])
            mesh.apply_transform(matrix)
            if reused_report is None:
                key = (part.get("model_id", 0), tuple(matrix[:3, :3].ravel()))
                if key not in bridge_cache:
                    bridge_cache[key] = measure_bridges(mesh, profile)
                bridges.append(bridge_cache[key])
            meshes.append(mesh)
        write_plate(directory / "plate.3mf", meshes)
        trimesh.util.concatenate(meshes).export(directory / "preview.stl")
        # The binary STL concatenates meshes in the same order as these ranges.
        preview_parts[plate_id] = [
            {"id": part["instance_id"], "faces": len(mesh.faces)}
            for part, mesh in zip(placements, meshes, strict=True)
        ]
        # All files in the fingerprint are prepared before confirmation and
        # describe exactly the geometry and presets that will enter Orca.
        variant_id = project["variant"]["id"]
        fingerprint = hashlib.sha256()
        with ZipFile(directory / "plate.3mf") as archive, archive.open("3D/3dmodel.model") as mesh_content:
            fingerprint.update(hashlib.file_digest(mesh_content, "sha256").digest())
        for path in (folder / "profile" / "machine.json", folder / "profile" / "filament.json",
                     folder / "profile" / f"process-{variant_id}.json"):
            with path.open("rb") as stream:
                fingerprint.update(hashlib.file_digest(stream, "sha256").digest())
        fingerprint.update(json.dumps(project["bed_type"]).encode())
        save_json(directory / "plate-fingerprint.json", fingerprint.hexdigest())
    plates = [
        {"id": plate_id, "instance_count": len(plate_parts[plate_id]), "preview_parts": preview_parts[plate_id]}
        for plate_id in sorted(plate_parts)
    ]
    if reused_report is not None:
        return {**reused_report, "plates": plates}
    warnings = []
    if geometry["thin_wall_samples"]:
        warnings.append({
            "title": "Тонкие стенки", "severity": "warning",
            "reason": "Измеренная толщина на отдельных участках ниже порога профиля.",
            "consequence": "Тонкая стенка может пропасть при нарезке или выйти хрупкой.",
            "action": "Проверьте траектории на этих участках или увеличьте толщину в модели.",
        })
    if geometry.get("wall_unresolved_samples"):
        warnings.append({
            "title": "Толщина определена частично", "severity": "info",
            "reason": "Часть измерительных лучей не дала надёжного результата.",
            "consequence": "Оценка на этих участках неизвестна.",
            "action": "При необходимости проверьте толщину в исходной модели.",
        })
    if any(part["contact_mm2"] <= EPS for part in parts):
        warnings.append({
            "title": "Малый контакт со столом", "severity": "warning",
            "reason": "Найдено положение почти без плоской опоры.",
            "consequence": "Деталь может оторваться от стола во время печати.",
            "action": "Попробуйте запросить более устойчивую ориентацию.",
        })
    spans = [entry["max_sampled_bridge_mm"] for entry in bridges if entry["max_sampled_bridge_mm"] is not None]
    bridge = {"bridge_samples": sum(entry["bridge_samples"] for entry in bridges),
              "max_sampled_bridge_mm": max(spans, default=None)}
    if bridge["bridge_samples"]:
        warnings.append({
            "title": "Возможные мосты", "severity": "warning",
            "reason": "В геометрии найдены участки над пустым пространством.",
            "consequence": "Провисание зависит от параметров и материала.",
            "action": "Проверьте мосты и поддержки в результате нарезки.",
        })
    return {"risks": [warning["reason"] for warning in warnings], "warnings": warnings, "bridge": bridge, "plates": plates}


@operation
def slice_model(job_id: UUID, plate_id: int = 1) -> dict[str, Any]:
    """Slice a user-approved revision using its previously prepared plate."""
    folder = folder_for(job_id)
    project = previous(folder, "project.json")
    state = previous(folder.parent, "status.json")
    if state.get("approved_revision") != state.get("revision") or state["status"] != "slicing" or state["revision"] != int(os.environ["AISLICE_REVISION"]):
        raise WorkflowError("APPROVAL_REQUIRED", "Эта версия плана ещё не подтверждена.")
    orientation = project["orientation"]
    if orientation.get("unplaced"):
        raise WorkflowError("UNPLACED_MODELS", "Сначала разместите или исключите оставшиеся детали.")
    count = sum(part.get("plate_id", 1) == plate_id for part in orientation.get("parts", [orientation]))
    if not count:
        raise WorkflowError("PLATE_NOT_FOUND", "Стол не найден в подтверждённом проекте.")
    directory = plate_folder(folder, plate_id)
    plan = directory / "plate-fingerprint.json"
    if plan.is_file():
        fingerprint = read_json(plan)
        for revision in range(state["revision"] - 1, 0, -1):
            older = plate_folder(folder.parent / f"rev-{revision}", plate_id)
            older_plan = older / plan.name
            result = older / "result.json"
            files = [older / "output" / name for name in ARTIFACTS]
            if not (result.is_file() and all(path.is_file() for path in files)
                    and older_plan.is_file() and read_json(older_plan) == fingerprint):
                continue
            output = directory / "output"
            output.mkdir(exist_ok=True)
            for path in files:
                shutil.copyfile(path, output / path.name)
            data = {**read_json(result), "reused_from_revision": revision}
            save_json(directory / "result.json", data)
            return data
    data = {"metrics": run_orca(directory, project["variant"]["id"], model_count=count, profile_folder=folder / "profile")}
    if any(value is None for value in data["metrics"].values()):
        data["slice_warning"] = "OrcaSlicer не предоставил все метрики в распознаваемом формате."
    save_json(directory / "result.json", data)
    return data


if __name__ == "__main__":
    mcp.run()
