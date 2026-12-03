"""Find collision-free placements using the full XY silhouette of each mesh."""
import itertools
import math
from dataclasses import dataclass
from time import monotonic

import numpy as np
import shapely
from shapely.affinity import rotate, translate
import trimesh

from contracts import WorkflowError
from geometry import EPS

MIN_GAP_MM = 2.
SUPPORT_RESERVE_MM = 2.
ANGLE_ORDER = (0, 90, 180, 270, *[angle for angle in range(0, 360, 15) if angle % 90])
BEAM_SIZE = 24
SEARCH_SECONDS = 25
DETAILED_OUTLINE_FACE_LIMIT = 50_000


@dataclass
class Candidate:
    pose: dict
    yaw: int
    matrix: np.ndarray
    footprint: shapely.Geometry
    width: float
    height: float
    reserve: float


@dataclass
class Placement:
    model_id: int
    candidate: Candidate
    x: float
    y: float
    footprint: shapely.Geometry

    def bounds(self):
        return self.x, self.y, self.x + self.candidate.width, self.y + self.candidate.height

    def report(self, shift):
        matrix = self.candidate.matrix.copy()
        matrix[:2, 3] += np.array([self.x, self.y]) + shift
        pose = self.candidate.pose
        # Compute the new center from the original pose frame, including the yaw.
        center = np.linalg.solve(np.asarray(pose["model_to_plate"]), [*pose["center_of_mass_plate_mm"], 1.])
        return {
            **pose,
            "model_id": self.model_id,
            "model_to_plate": matrix.tolist(),
            "center_of_mass_plate_mm": (matrix @ center)[:3].tolist(),
            "yaw_deg": self.candidate.yaw,
            "extents_mm": [self.candidate.width, self.candidate.height, pose["extents_mm"][2]],
            "bounds_xy_mm": (np.array(self.bounds()) + np.tile(shift, 2)).tolist(),
        }


def project(mesh, matrix):
    vertices = trimesh.transform_points(mesh.vertices, matrix)
    triangles = vertices[mesh.faces, :2]
    edges = triangles[:, 1:] - triangles[:, :1]
    area2 = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]
    # The union of projected faces keeps the actual notches and holes.
    polygons = shapely.polygons(triangles[np.abs(area2) > 1e-12])
    return shapely.union_all(polygons, grid_size=1e-6)


def candidates(mesh, poses, size, deadline):
    options = []
    for pose in poses:
        if monotonic() >= deadline:
            break
        original = np.asarray(pose["model_to_plate"])
        if len(mesh.faces) > DETAILED_OUTLINE_FACE_LIMIT:
            # A convex envelope conservatively encloses dense projections and
            # avoids a potentially unbounded union of overlapping triangles.
            vertices = trimesh.transform_points(mesh.vertices, original)[:, :2]
            outline = shapely.multipoints(vertices).convex_hull
        else:
            outline = project(mesh, original)
        if outline.is_empty:
            continue
        reserve = SUPPORT_RESERVE_MM if pose["overhang_mm2"] > EPS else 0.
        centroid = outline.centroid.coords[0]
        outline = translate(outline, -centroid[0], -centroid[1])
        matrix = original.copy()
        matrix[:2, 3] -= centroid
        for angle in ANGLE_ORDER:
            rotated = rotate(outline, angle, origin=(0, 0))
            left, bottom, right, top = rotated.bounds
            width, height = right - left, top - bottom
            if width + 2 * reserve > size[0] + EPS or height + 2 * reserve > size[1] + EPS:
                continue
            transform = trimesh.transformations.rotation_matrix(math.radians(angle), [0, 0, 1]) @ matrix
            transform[:2, 3] -= [left, bottom]
            options.append(Candidate(
                pose, angle, transform, translate(rotated, -left, -bottom), width, height, reserve,
            ))
    return options


def start_points(candidate, placed, bed, grid, compact=False):
    margin = candidate.reserve
    left, bottom = bed[0] + margin, bed[1] + margin
    right, top = bed[2] - candidate.width - margin, bed[3] - candidate.height - margin
    if right < left - EPS or top < bottom - EPS:
        return
    right, top = max(left, right), max(bottom, top)
    center_x, center_y = (left + right) / 2, (bottom + top) / 2
    xs, ys = [left, right, center_x], [bottom, top, center_y]
    for item in placed:
        a, b, c, d = item.bounds()
        gap = MIN_GAP_MM + margin + item.candidate.reserve
        xs.extend((c + gap, a - candidate.width - gap, a, c - candidate.width, (a + c - candidate.width) / 2))
        ys.extend((d + gap, b - candidate.height - gap, b, d - candidate.height, (b + d - candidate.height) / 2))

    def ordered_points(values, low, high):
        return list(dict.fromkeys(round(float(value), 6) for value in values if low - EPS <= value <= high + EPS))

    anchors_x, anchors_y = ordered_points(xs, left, right), ordered_points(ys, bottom, top)
    if compact:
        for y, x in itertools.product(sorted(anchors_y), sorted(anchors_x)):
            yield x, y
    else:
        yield from itertools.product(anchors_x, anchors_y)
    if grid:
        scan_x = np.linspace(left, right, min(31, math.ceil((right - left) / .25) + 1))
        scan_y = np.linspace(bottom, top, min(31, math.ceil((top - bottom) / .25) + 1))
        axial_x = ordered_points([*xs, *scan_x], left, right)
        axial_y = ordered_points([*ys, *scan_y], bottom, top)
        for x, y in itertools.product(axial_x, axial_y):
            if x not in anchors_x or y not in anchors_y:
                yield x, y


def find_placements(model_id, candidate, placed, bed, grid, deadline, limit, compact=False):
    found = 0
    for x, y in start_points(candidate, placed, bed, grid, compact):
        if monotonic() >= deadline:
            return
        near = []
        for item in placed:
            left, bottom, right, top = item.bounds()
            dx = max(left - x - candidate.width, x - right, 0.)
            dy = max(bottom - y - candidate.height, y - top, 0.)
            gap = MIN_GAP_MM + candidate.reserve + item.candidate.reserve
            if math.hypot(dx, dy) < gap:
                near.append((item, gap))
        footprint = translate(candidate.footprint, x, y)
        if any(shapely.dwithin(footprint, other.footprint, gap - 1e-5) for other, gap in near):
            continue
        yield Placement(model_id, candidate, x, y, footprint)
        found += 1
        if found >= limit:
            return


def compactness(placements):
    bounds = np.array([item.bounds() for item in placements])
    width, height = bounds[:, 2:].max(axis=0) - bounds[:, :2].min(axis=0)
    return -sum(item.candidate.pose["score"] for item in placements), width * height


def center_layout(placements, bed):
    boxes = np.array([item.bounds() for item in placements])
    reserves = np.array([item.candidate.reserve for item in placements])[:, None]
    low = (boxes[:, :2] - reserves).min(axis=0)
    high = (boxes[:, 2:] + reserves).max(axis=0)
    shift = (np.array(bed[:2]) + bed[2:] - low - high) / 2
    return [item.report(shift) for item in sorted(placements, key=lambda item: item.model_id)]


def search(options, order, bed, grid, deadline):
    states = [()]
    for index, model_id in enumerate(order):
        last = index == len(order) - 1
        next_states = []
        for placed in states:
            for candidate in options[model_id]:
                if monotonic() >= deadline:
                    return None
                if not grid and candidate.yaw % 90:
                    continue
                for item in find_placements(model_id, candidate, placed, bed, grid, deadline, 1 if last else 3):
                    if last:
                        return (*placed, item)
                    next_states.append((*placed, item))
        states = sorted(next_states, key=compactness)[:BEAM_SIZE]
        if not states:
            break
    return None


def pack(meshes, poses, profile):
    """Preserve stable poses where possible; refine yaw and positions for tight fits."""
    bed = usable_bed(profile)
    size = bed[2] - bed[0], bed[3] - bed[1]
    deadline = monotonic() + SEARCH_SECONDS
    options = [candidates(mesh, choices[:3], size, deadline) for mesh, choices in zip(meshes, poses, strict=True)]
    return pack_single(options, bed, deadline)


def usable_bed(profile):
    left, bottom = profile.bed_origin_mm
    width, depth, _ = profile.bed_size_mm
    margin = profile.margin_mm
    return left + margin, bottom + margin, left + width - margin, bottom + depth - margin


def fixed_placement(mesh, part, index):
    matrix = np.asarray(part["model_to_plate"]).copy()
    footprint = project(mesh, matrix)
    if footprint.is_empty:
        raise WorkflowError("PLACEMENT_INVALID", "У детали нет контура на столе.")
    x, y, right, top = footprint.bounds
    matrix[:2, 3] -= [x, y]
    reserve = SUPPORT_RESERVE_MM if part["overhang_mm2"] > EPS else 0.
    option = Candidate(part, part.get("yaw_deg", 0), matrix, translate(footprint, -x, -y),
                       right - x, top - y, reserve)
    return Placement(index, option, x, y, footprint)


def within_bed(bounds, bed, reserve):
    left, bottom, right, top = bounds
    return (left - reserve >= bed[0] - EPS and bottom - reserve >= bed[1] - EPS
            and right + reserve <= bed[2] + EPS and top + reserve <= bed[3] + EPS)


def placement_conflict(placement, others, bed):
    reserve = placement.candidate.reserve
    if not within_bed(placement.bounds(), bed, reserve):
        return "PLACEMENT_OUTSIDE_BED", "Деталь с необходимым запасом выходит за рабочую область стола."
    for other in others:
        gap = MIN_GAP_MM + reserve + other.candidate.reserve
        if shapely.dwithin(placement.footprint, other.footprint, gap - 1e-5):
            return "PLACEMENT_COLLISION", f"Слишком близко к соседней детали. Требуется зазор {gap:g} мм."
    return None


def move_part(mesh, part, neighbors, profile, center_xy, yaw_delta, *, automatic=False):
    matrix = np.asarray(part["model_to_plate"])
    rotation = trimesh.transformations.rotation_matrix(math.radians(yaw_delta), [0, 0, 1])
    rotated = rotation @ matrix
    points = trimesh.transform_points(mesh.vertices, rotated)[:, :2]
    low, high = points.min(axis=0), points.max(axis=0)
    shift = np.asarray(center_xy) - (low + high) / 2
    rotated[:2, 3] += shift
    model_center = np.linalg.solve(matrix, [*part["center_of_mass_plate_mm"], 1.])
    adjusted = {
        **part, "manual_position": True, "yaw_deg": (part.get("yaw_deg", 0) + yaw_delta) % 360,
        "model_to_plate": rotated.tolist(), "center_of_mass_plate_mm": (rotated @ model_center)[:3].tolist(),
    }
    bed = usable_bed(profile)
    if not neighbors:
        reserve = SUPPORT_RESERVE_MM if part["overhang_mm2"] > EPS else 0.
        bounds = np.r_[low + shift, high + shift]
        if not within_bed(bounds, bed, reserve):
            raise WorkflowError("PLACEMENT_OUTSIDE_BED", "Деталь с необходимым запасом выходит за рабочую область стола.")
        return {**adjusted, "bounds_xy_mm": bounds.tolist(),
                "extents_mm": [*(high - low).tolist(), part["extents_mm"][2]]}
    fixed = fixed_placement(mesh, adjusted, part["model_id"])
    conflict = placement_conflict(fixed, neighbors, bed)
    if conflict and automatic:
        placement = next(find_placements(part["model_id"], fixed.candidate, neighbors, bed, True,
                                         monotonic() + 2, 1), None)
        if placement is None:
            raise WorkflowError("PLACEMENT_NO_ROOM", "На выбранном столе не найдено свободное место для детали.")
        return placement.report((0., 0.))
    if conflict:
        raise WorkflowError(*conflict)
    return fixed.report((0., 0.))


def pack_single(options, bed, deadline):
    size = bed[2] - bed[0], bed[3] - bed[1]
    if all(options) and sum(min(item.footprint.area for item in pool) for pool in options) <= size[0] * size[1] + EPS:
        order = sorted(range(len(options)), key=lambda index: -options[index][0].footprint.area)
        # Test inexpensive arrangements first. For tight fits the full contour
        # search includes overlapping bounding rectangles and intermediate angles.
        best = [[item for item in pool if item.pose["id"] == pool[0].pose["id"]] for pool in options]
        started = monotonic()
        remaining = max(0., deadline - started)
        for pool, sequence, grid, fraction in (
            (best, order, False, .1),
            (best, order, True, .5),
            (options, order, False, .65),
            (options, order[::-1], True, 1.),
        ):
            result = search(pool, sequence, bed, grid, started + remaining * fraction)
            if result:
                return center_layout(result, bed)
    raise WorkflowError(
        "PLATE_LAYOUT_NOT_FOUND",
        "Не удалось разместить все детали на одной пластине с безопасным зазором. "
        "Выберите печатный стол побольше или разбейте модели на несколько заданий.",
    )


def pack_plates(models, instances, profile, assignments, preferred_plates=None, fixed_parts=None):
    """Pack large batches with first-fit decreasing, keeping approved pins."""
    bed = usable_bed(profile)
    preferred_plates = preferred_plates or {}
    fixed_parts = fixed_parts or {}
    size = bed[2] - bed[0], bed[3] - bed[1]
    deadline = monotonic() + 2 * SEARCH_SECONDS
    pools = []
    for mesh, poses in models:
        pool = candidates(mesh, poses[:3], size, deadline)
        pools.append(pool or candidates(mesh, poses[3:], size, deadline))
    if monotonic() >= deadline:
        raise WorkflowError("LAYOUT_TIMEOUT", "Раскладка превысила лимит времени. Уменьшите размер партии.")

    def part_report(instance, part, plate_id):
        return {**part, **instance, "plate_id": plate_id}

    if len(instances) <= 3 and not assignments and all(pools[item["model_id"]] for item in instances):
        try:
            parts = pack_single([pools[item["model_id"]] for item in instances], bed, min(deadline, monotonic() + SEARCH_SECONDS))
        except WorkflowError as exc:
            if exc.code != "PLATE_LAYOUT_NOT_FOUND":
                raise
        else:
            return [part_report(instances[part["model_id"]], part, 1) for part in parts], []

    def area(item):
        pool = pools[item["model_id"]]
        return pool[0].footprint.area if pool else 0

    ordered = sorted(enumerate(instances), key=lambda pair: (
        pair[1]["instance_id"] not in assignments, -area(pair[1]),
    ))
    plates = {plate_id: [] for plate_id in sorted(set(assignments.values()))}
    unplaced = []
    locked_plates = set()
    for index, item in enumerate(instances):
        part = fixed_parts.get(item["instance_id"])
        if part is None:
            continue
        plate_id = part["plate_id"]
        placed = plates.setdefault(plate_id, [])
        placement = fixed_placement(models[item["model_id"]][0], part, index)
        conflict = placement_conflict(placement, placed, bed)
        if conflict:
            unplaced.append({**item, "reason": conflict[1]})
        else:
            placed.append(placement)
            locked_plates.add(plate_id)
    for index, item in ordered:
        if item["instance_id"] in fixed_parts:
            continue
        if monotonic() >= deadline:
            raise WorkflowError("LAYOUT_TIMEOUT", "Раскладка превысила лимит времени. Уменьшите размер партии.")
        pool = pools[item["model_id"]]
        pin = assignments.get(item["instance_id"])
        if not pool:
            unplaced.append({**item, "reason": "Не найдено допустимое положение на пустом столе."})
            continue
        if pin is not None:
            choices = [pin]
        else:
            fresh = next(plate for plate in itertools.count(1) if plate not in plates)
            choices = sorted([*plates, fresh])
            preferred = preferred_plates.get(item["instance_id"])
            if preferred is not None:
                choices = [preferred, *(plate for plate in choices if plate != preferred)]
        for plate_id in choices:
            placed = plates.get(plate_id, [])
            attempt_deadline = min(deadline, monotonic() + .2)
            placement = next((
                result for option in pool if option.yaw % 90 == 0
                for result in find_placements(index, option, placed, bed, False, attempt_deadline, 1, compact=True)
            ), None)
            if placement is None and placed and (
                pool[0].footprint.area < .92 * pool[0].width * pool[0].height
                or not any(option.yaw % 90 == 0 for option in pool)
            ):
                attempt_deadline = min(deadline, monotonic() + .2)
                placement = next((
                    result for option in pool if option.yaw % 90
                    for result in find_placements(index, option, placed, bed, False, attempt_deadline, 1, compact=True)
                ), None)
            if not placed and placement is None:
                # The candidate pool already contains only orientations fitting an empty bed.
                placement = next(find_placements(index, pool[0], (), bed, False, deadline, 1), None)
            if placement is not None:
                plates.setdefault(plate_id, []).append(placement)
                break
        else:
            unplaced.append({**item, "reason": f"На выбранном столе № {pin} не найдено свободное место."
                             if pin else "Не удалось разместить деталь за отведённое время."})

    parts = [
        part_report(instances[part["model_id"]], part, plate_id)
        for plate_id, placements in plates.items() if placements
        for part in ([item.report((0., 0.)) for item in sorted(placements, key=lambda item: item.model_id)]
                     if plate_id in locked_plates else center_layout(placements, bed))
    ]
    return parts, unplaced
