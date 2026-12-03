"""Read layer toolpaths from the G-code emitted by OrcaSlicer."""
import math
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from contracts import WorkflowError, read_json, save_json


MAX_GCODE_BYTES = 128 * 1024**2
MAX_LAYER_SEGMENTS = 250_000
COMMAND = re.compile(r"^([GM])(\d+)", re.IGNORECASE)
WORD = re.compile(r"([XYZEIJR])\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))", re.IGNORECASE)
LAYER_MARKERS = {"LAYER_CHANGE", "CHANGE_LAYER"}
END_MARKERS = {"EXECUTABLE_BLOCK_END", "CONFIG_BLOCK_START", "FILAMENT_END_GCODE", "END_GCODE"}


def arc_points(start, end, words, clockwise):
    x, y = start
    dx, dy = end[0] - x, end[1] - y
    distance = math.hypot(dx, dy)
    if "I" in words or "J" in words:
        cx, cy = x + words.get("I", 0), y + words.get("J", 0)
    elif "R" in words and distance:
        radius = abs(words["R"])
        if distance > 2 * radius + .001:
            raise WorkflowError("TOOLPATH_ARC", "В G-code найдена дуга с некорректным радиусом.")
        offset = math.sqrt(max(0, radius**2 - (distance / 2)**2))
        direction = -1 if clockwise == (words["R"] > 0) else 1
        cx = x + dx / 2 - direction * dy * offset / distance
        cy = y + dy / 2 + direction * dx * offset / distance
    else:
        raise WorkflowError("TOOLPATH_ARC", "В G-code найдена дуга без центра или радиуса.")
    radius = math.hypot(x - cx, y - cy)
    if not radius or abs(radius - math.hypot(end[0] - cx, end[1] - cy)) > .1:
        raise WorkflowError("TOOLPATH_ARC", "В G-code найдена дуга с некорректным центром.")
    a = math.atan2(y - cy, x - cx)
    b = math.atan2(end[1] - cy, end[0] - cx)
    direction = -1 if clockwise else 1
    sweep = direction * (((b - a) * direction) % math.tau or math.tau)
    pieces = min(2048, max(1, math.ceil(abs(sweep) * max(radius, 1) / .35)))
    for index in range(1, pieces):
        angle = a + sweep * index / pieces
        yield cx + radius * math.cos(angle), cy + radius * math.sin(angle)
    yield end


def read_layers(lines):
    position = {axis: None for axis in "XYZ"}
    offset = dict.fromkeys("XYZE", 0.0)
    position["E"] = 0.0
    relative_xyz = relative_e = False
    plane = "G17"
    units = 1.0
    layer = None
    feature = "custom"
    count = 0
    for line in lines:
        code, _, raw_comment = line.partition(";")
        comment = raw_comment.strip()
        if comment in LAYER_MARKERS:
            if layer and (layer["extrusion"] or layer["support"]):
                yield layer
            layer = {"z_mm": None, "extrusion": [], "support": [], "travel": []}
            feature = ""
            count = 0
        elif comment in END_MARKERS and layer is not None:
            break
        elif comment.startswith(("Z:", "Z_HEIGHT:")) and layer is not None:
            layer["z_mm"] = float(comment.partition(":")[2])
            if not math.isfinite(layer["z_mm"]):
                raise ValueError("Invalid layer height")
        elif comment.startswith(("TYPE:", "FEATURE:")):
            feature = comment.partition(":")[2].strip().lower()
        match = COMMAND.match(code.strip())
        if not match:
            continue
        operation = match[1].upper() + str(int(match[2]))
        if operation in {"G90", "G91"}:
            relative_xyz = operation == "G91"
        elif operation in {"M82", "M83"}:
            relative_e = operation == "M83"
        elif operation in {"G17", "G18", "G19"}:
            plane = operation
        elif operation in {"G20", "G21"}:
            units = 25.4 if operation == "G20" else 1.0
        elif operation in {"G0", "G1", "G2", "G3", "G92"}:
            words = {axis.upper(): float(value) * units for axis, value in WORD.findall(code.strip()[match.end():])}
            if any(not math.isfinite(value) or abs(value) > 10**8 for value in words.values()):
                raise ValueError("Invalid motion coordinates")
            if operation == "G92":
                for axis in words.keys() & position.keys():
                    if position[axis] is None:
                        position[axis] = words[axis]
                    offset[axis] = position[axis] - words[axis]
                continue
            start = (position["X"], position["Y"])
            old_e = position["E"]
            for axis in words.keys() & position.keys():
                relative = relative_e if axis == "E" else relative_xyz
                position[axis] = words[axis] + ((position[axis] or 0.) if relative else offset[axis])
            end = (position["X"], position["Y"])
            if layer is None or None in (*start, *end) or feature == "custom":
                continue
            is_arc = operation in {"G2", "G3"}
            if start == end and not is_arc:
                continue
            if is_arc and plane != "G17":
                raise WorkflowError("TOOLPATH_ARC", "Просмотр дуг доступен для плоскости XY.")
            if layer["z_mm"] is None and position["Z"] is not None and position["E"] > old_e:
                layer["z_mm"] = position["Z"]
            role = "travel"
            if position["E"] > old_e + 1e-8:
                role = "support" if "support" in feature else "extrusion"
            points = arc_points(start, end, words, operation == "G2") if is_arc else (end,)
            for point in points:
                layer[role].extend(round(value, 4) for value in (*start, *point))
                start = point
                count += 1
                if count > MAX_LAYER_SEGMENTS:
                    raise WorkflowError("TOOLPATH_TOO_LARGE", "Один слой слишком велик для браузерного просмотра.")
    if layer and (layer["extrusion"] or layer["support"]):
        yield layer


def cache_layers(gcode):
    if gcode.stat().st_size > MAX_GCODE_BYTES:
        raise WorkflowError("TOOLPATH_TOO_LARGE", "Файл G-code превышает лимит предпросмотра в 128 МиБ.")
    directory = gcode.parent / "toolpaths-v1"
    if (directory / "layers.json").is_file():
        return directory, read_json(directory / "layers.json")
    layers = []
    with TemporaryDirectory(prefix="toolpaths-", dir=gcode.parent) as temp:
        output = Path(temp) / "index"
        output.mkdir()
        try:
            with gcode.open(encoding="utf-8", errors="replace") as stream:
                for index, layer in enumerate(read_layers(stream), start=1):
                    with (output / f"{index}.json").open("w", encoding="utf-8") as target:
                        json.dump(layer, target, allow_nan=False, separators=(",", ":"))
                    layers.append(layer["z_mm"])
        except (ValueError, OverflowError) as exc:
            raise WorkflowError("TOOLPATH_INVALID", "Не удалось прочитать траектории из G-code.") from exc
        if not layers:
            raise WorkflowError("TOOLPATH_EMPTY", "В G-code не найдены слои с экструзией для предпросмотра.")
        save_json(output / "layers.json", layers)
        output.rename(directory)
    return directory, layers
