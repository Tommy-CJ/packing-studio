from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from heapq import nlargest
from itertools import chain, combinations, product
from math import prod
from os import cpu_count

import numpy as np
from numba import njit
from scipy.ndimage import binary_propagation
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .models import Item, packing_collision_material, packing_material
from .packing_fft import PackingFFT


BEAM_WIDTH = 8
SEARCH_WORKERS = min(4, cpu_count() or 1)
PAIR_LIMIT = 4
PROBE_LIMIT = 8
EPS = 1e-9
CORNERS = np.array(list(product((-1, 1), repeat=3)))


def placement_rank(volume, count, low, high):
    size = high - low
    return volume, count, -round(prod(size), 9), -round(sum(size), 9), -sum(low)


@dataclass(frozen=True)
class Placement:
    item: Item
    rotation: np.ndarray
    origin_m: np.ndarray
    volume_mm3: float
    entry_offsets_m: tuple = ()

    def points_in_box(self, points):
        return points @ self.rotation.T + self.origin_m


@dataclass(frozen=True)
class Plan:
    box_mm: tuple
    grid_mm: int
    placed: tuple
    unplaced: tuple
    collision_percent: float = 0.
    collision_overrides: tuple = ()

    @property
    def utilization(self):
        return sum(position.volume_mm3 for position in self.placed) / prod(self.box_mm)

    def as_json(self):
        return {
            'container_mm': list(self.box_mm),
            'voxel_mm': self.grid_mm,
            'utilization': self.utilization,
            'collision_tolerance': {
                'global_percent': self.collision_percent,
                'item_percent': dict(self.collision_overrides),
                'basis': 'smaller_voxelized_item',
                'pair_rule': 'greater_percent',
            },
            'placements': [
                {
                    'instance_id': index,
                    'item_id': placement.item.key,
                    'name': placement.item.name,
                    'origin_mm': (placement.origin_m * 1000).round(6).tolist(),
                    'rotation_matrix': placement.rotation.round(10).tolist(),
                    'entry_offsets_mm': (np.asarray(placement.entry_offsets_m) * 1000).round(6).tolist(),
                }
                for index, placement in enumerate(self.placed, 1)
            ],
            'unplaced': [{'item_id': item.key, 'name': item.name} for item in self.unplaced],
        }


@dataclass(frozen=True)
class Orientation:
    rotation: np.ndarray
    low: np.ndarray
    extent: np.ndarray
    solid: np.ndarray
    collision_percent: float = 0.

    @cached_property
    def cells(self):
        return int(np.count_nonzero(self.solid))


@dataclass(frozen=True)
class Cargo:
    item: Item
    boxes: np.ndarray
    orientations: tuple
    volume: float


@dataclass
class State:
    occupied: np.ndarray
    loaded: tuple
    low: np.ndarray
    high: np.ndarray
    volume: float
    relaxed: bool = False

    @property
    def rank(self):
        return placement_rank(self.volume, len(self.loaded), self.low, self.high)


def grid_for(box_mm, cell_budget=100_000):
    grid_mm = 5
    while prod(np.ceil(box_mm / grid_mm)) > cell_budget:
        grid_mm += 5
    return min(grid_mm, int(min(box_mm)))


def cargo_boxes(solid, scale):
    """Greedily merge occupied voxels into cuboids without filling cavities."""
    solid = np.asarray(solid, dtype=bool)
    used = np.zeros_like(solid)
    boxes = []
    for first in np.argwhere(solid):
        x, y, z = first
        if used[x, y, z]:
            continue
        width = 1
        while x + width < solid.shape[0] and solid[x + width, y, z] and not used[x + width, y, z]:
            width += 1
        length = 1
        while y + length < solid.shape[1]:
            row = solid[x:x + width, y + length, z] & ~used[x:x + width, y + length, z]
            if not row.all():
                break
            length += 1
        height = 1
        while z + height < solid.shape[2]:
            layer = solid[x:x + width, y:y + length, z + height] & ~used[x:x + width, y:y + length, z + height]
            if not layer.all():
                break
            height += 1
        used[x:x + width, y:y + length, z:z + height] = True
        boxes.append(((x, y, z), (x + width, y + length, z + height)))
    return np.asarray(boxes, dtype=float).reshape(-1, 2, 3) * scale


def sample_rotations():
    orthogonal = Rotation.create_group('O').as_matrix().round(12)
    tilts = Rotation.from_rotvec(
        (np.eye(3)[:, None, :] * np.deg2rad([15, 30, 45])[None, :, None]).reshape(-1, 3)
    ).as_matrix()
    tilted = (tilts[:, None] @ orthogonal).reshape(-1, 3, 3)
    # Uniform unit quaternions cover combinations of roll, pitch and yaw.
    u, v, w = qmc.Sobol(d=3, scramble=True, seed=0).random_base2(6).T
    quaternions = np.array([
        np.sqrt(1 - u) * np.sin(2 * np.pi * v),
        np.sqrt(1 - u) * np.cos(2 * np.pi * v),
        np.sqrt(u) * np.sin(2 * np.pi * w),
        np.sqrt(u) * np.cos(2 * np.pi * w),
    ]).T
    return np.concatenate((orthogonal, tilted, Rotation.from_quat(quaternions).as_matrix()))


def bounds(centers, radii, rotation):
    projected = centers @ rotation.T
    radius = radii @ np.abs(rotation).T
    low = (projected - radius).min(axis=0)
    return low, (projected + radius).max(axis=0) - low


def region(origin, shape):
    return tuple(slice(int(start), int(start + length)) for start, length in zip(origin, shape))


def rasterize(centers, radii, rotation, extent):
    """Mark every lattice cell whose interior intersects a rotated source cuboid."""
    solid = np.zeros(np.ceil(extent - EPS).astype(int), dtype=bool)
    absolute = np.abs(rotation)
    world_radii = radii @ absolute.T
    aligned = np.all((absolute < EPS) | (absolute > 1 - EPS))
    axes = np.empty((0, 3))
    limits = np.empty((len(centers), 0))
    if not aligned:
        local_axes = rotation.T
        cross_axes = np.cross(np.eye(3)[:, None, :], local_axes[None, :, :]).reshape(-1, 3)
        axes = np.vstack((local_axes, cross_axes))
        lengths = np.linalg.norm(axes, axis=1)
        axes = axes[lengths > EPS] / lengths[lengths > EPS, None]
        limits = radii @ np.abs(axes @ rotation).T + .5 * np.abs(axes).sum(axis=1)
    first = np.maximum(0, np.floor(centers - world_radii + EPS).astype(np.int64))
    stop = np.minimum(solid.shape, np.ceil(centers + world_radii - EPS).astype(np.int64))
    fill_rotated_cells(solid, centers, first, stop, axes, limits)
    return solid


@njit(cache=True, nogil=True)
def fill_rotated_cells(solid, centers, first, stop, axes, limits):
    for index in range(len(centers)):
        cx, cy, cz = centers[index]
        for x in range(first[index, 0], stop[index, 0]):
            for y in range(first[index, 1], stop[index, 1]):
                for z in range(first[index, 2], stop[index, 2]):
                    if solid[x, y, z]:
                        continue
                    for axis in range(len(axes)):
                        a, b, c = axes[axis]
                        projection = a * (x + .5 - cx) + b * (y + .5 - cy) + c * (z + .5 - cz)
                        if abs(projection) >= limits[index, axis] - EPS:
                            break
                    else:
                        solid[x, y, z] = True


def make_orientation(boxes, rotation, low, extent):
    centers = boxes.mean(axis=1) @ rotation.T - low
    radii = (boxes[:, 1] - boxes[:, 0]) / 2
    return Orientation(rotation, low, extent, rasterize(centers, radii, rotation, extent))


def orientations(boxes, rotations, box, limit, refine_fit=True, *, rasterized=None):
    centers = boxes.mean(axis=1)
    radii = (boxes[:, 1] - boxes[:, 0]) / 2
    candidates = []
    for index, rotation in enumerate(rotations):
        low, extent = bounds(centers, radii, rotation)
        candidates.append((index, rotation, low, extent))

    def by_fit(entry):
        return max(entry[3] / box)

    # Refine near misses in continuous rotation space for tight diagonal fits.
    if refine_fit and by_fit(min(candidates, key=by_fit)) > 1 + EPS:
        for _, base, _, _ in sorted(candidates, key=by_fit)[:4]:
            def overflow(delta):
                rotation = Rotation.from_rotvec(delta).as_matrix() @ base
                return max(bounds(centers, radii, rotation)[1] / box)

            fit = minimize(
                overflow, np.zeros(3), method='Powell', bounds=[(-.35, .35)] * 3,
                options={'maxfev': 240, 'xtol': 1e-5, 'ftol': 1e-7},
            )
            rotation = Rotation.from_rotvec(fit.x).as_matrix() @ base
            low, extent = bounds(centers, radii, rotation)
            candidates.append((len(candidates), rotation, low, extent))

    # Keep axis-aligned options for tight joints and favor low voxel inflation elsewhere.
    candidates.sort(key=lambda entry: (entry[0] >= 24, prod(entry[3]), by_fit(entry)))
    seen = set()
    for index, rotation, low, extent in candidates:
        if np.any(extent > box + EPS):
            continue
        if rasterized is not None and index < len(rotations):
            option = rasterized(index)
        else:
            option = make_orientation(boxes, rotation, low, extent)
        key = (option.solid.shape, option.solid.tobytes(), extent.round(8).tobytes())
        if key not in seen:
            seen.add(key)
            yield option
            if len(seen) == limit:
                return


def positions(state, orientation, max_origin, free, position_width=2):
    if free is None:
        coords = np.unique(np.where(CORNERS > 0, max_origin, 0), axis=0).T
    else:
        coords = free.nonzero()
    if not len(coords[0]):
        return
    low = coords
    high = tuple(axis + extent for axis, extent in zip(coords, orientation.extent))
    if state.loaded:
        low = tuple(np.minimum(axis, edge) for axis, edge in zip(low, state.low))
        high = tuple(np.maximum(axis, edge) for axis, edge in zip(high, state.high))
    width, length, height = (upper - lower for upper, lower in zip(high, low))
    envelope = (width * length * height).round(9)
    sizes = (width + length + height).round(9)
    if state.loaded and len(envelope) > position_width:
        cutoff = np.partition(envelope, position_width - 1)[position_width - 1]
        shortlist = np.flatnonzero(envelope <= cutoff)
    else:
        shortlist = np.arange(len(envelope))
    along, across, vertical = coords
    order = np.lexsort((
        across[shortlist], along[shortlist], vertical[shortlist], sizes[shortlist], envelope[shortlist],
    ))
    order = shortlist[order]
    selected = list(order[:position_width])
    # Keep alternatives near all corners so a compact partial state does not block future cargo.
    if state.loaded:
        farthest = []
        for _, across_sign, vertical_sign in CORNERS[:4]:
            distance = -along + across_sign * across + vertical_sign * vertical
            nearest = np.flatnonzero(distance == distance.min())
            farthest_along = np.flatnonzero(distance == distance.max())
            selected.append(nearest[np.argmin(envelope[nearest])])
            farthest.append(farthest_along[np.argmin(envelope[farthest_along])])
        selected.extend(reversed(farthest))
    else:
        selected.extend(order)
    for index in dict.fromkeys(selected):
        yield (
            np.array([axis[index] for axis in coords]),
            np.array([axis[index] for axis in low]),
            np.array([axis[index] for axis in high]),
        )


def overlap_limit(first, second):
    percent = max(first.collision_percent, second.collision_percent)
    return int(min(first.cells, second.cells) * percent / 100 + EPS) if percent else 0


def free_positions(state, options, windows, collision):
    solids = tuple(option.solid for option in options)
    if not state.relaxed and not any(option.collision_percent for option in options):
        yield from collision.free(state.occupied, solids, windows)
        return

    masks = [np.ones(tuple(span.stop for span in window), dtype=bool) for window in windows]
    # Keep obstacles separate so overlap with one item cannot consume another item's allowance.
    for _, fixed, position in state.loaded:
        obstacle = np.zeros_like(state.occupied)
        obstacle[region(position, fixed.solid.shape)] = fixed.solid
        limits = tuple(overlap_limit(option, fixed) for option in options)
        for mask, pair_free in zip(masks, collision.free(obstacle, solids, windows, limits)):
            mask &= pair_free
    yield from masks


def reachable_positions(state, options, limits, collision):
    # Pad above the rim so the part can enter through the open top.
    top = state.occupied.shape[2]
    windows = tuple((slice(x + 1), slice(y + 1), slice(top + 1)) for x, y, _ in limits)
    for free, (_, _, z) in zip(free_positions(state, options, windows, collision), limits):
        entry = np.zeros(free.shape, dtype=bool)
        entry[:, :, -1] = free[:, :, -1]
        yield binary_propagation(entry, mask=free)[:, :, :z + 1]


def placement_options(state, orientations, box, collision, position_width=2):
    candidates = []
    for option in orientations:
        max_origin = np.floor(box - option.extent + EPS).astype(int)
        if (max_origin >= 0).all():
            candidates.append((option, max_origin))
    if state.loaded:
        options = tuple(option for option, _ in candidates)
        limits = tuple(origin for _, origin in candidates)
        free = reachable_positions(state, options, limits, collision)
    else:
        free = (None for _ in candidates)
    for (option, max_origin), mask in zip(candidates, free):
        for origin, low, high in positions(state, option, max_origin, mask, position_width):
            yield option, origin, low, high


def add_placement(state, index, orientation, origin, low, high, volume):
    area = region(origin, orientation.solid.shape)
    target = state.occupied[area]
    if (target & orientation.solid).any():
        if not (state.relaxed or orientation.collision_percent):
            return None
        upper = origin + orientation.solid.shape
        for _, fixed, position in state.loaded:
            begin = np.maximum(origin, position)
            end = np.minimum(upper, position + fixed.solid.shape)
            if np.any(begin >= end):
                continue
            moving = orientation.solid[region(begin - origin, end - begin)]
            obstacle = fixed.solid[region(begin - position, end - begin)]
            if np.count_nonzero(moving & obstacle) > overlap_limit(orientation, fixed):
                return None
    occupied = state.occupied.copy()
    occupied[area] |= orientation.solid
    return State(occupied, state.loaded + ((index, orientation, origin),), low, high, volume,
                 state.relaxed or orientation.collision_percent > 0)


def branch_trials(state, cargo, box, collision):
    trials = []
    used = frozenset(index for index, _, _ in state.loaded)
    considered = set()
    for index, entry in enumerate(cargo):
        if index in used or entry.item.key in considered:
            continue
        considered.add(entry.item.key)
        volume = state.volume + entry.volume
        loaded = used | {index}
        for option, origin, low, high in placement_options(state, entry.orientations, box, collision):
            rank = placement_rank(volume, len(loaded), low, high)
            trials.append((rank, loaded, state, index, option, origin, low, high))
    return trials


def search(cargo, box, blank, collision, beam_width=BEAM_WIDTH, *, progress=None, pool=None):
    best = blank
    beam = [blank]
    relaxed = any(option.collision_percent for entry in cargo for option in entry.orientations)
    for depth, _ in enumerate(cargo, 1):
        if pool is not None and len(beam) > 1:
            # Each task owns the occupied-grid state. Spectrum caching is
            # shared so branches do not transform the same solids repeatedly.
            futures = [pool.submit(branch_trials, state, cargo, box, collision.fork()) for state in beam]
            trials = [trial for future in futures for trial in future.result()]
        else:
            trials = [trial for state in beam for trial in branch_trials(state, cargo, box, collision)]
        trials.sort(key=lambda trial: trial[0], reverse=True)
        leaders = {}
        for trial in trials:
            leaders.setdefault(trial[1], trial)
            if len(leaders) == beam_width // 2:
                break
        beam = []
        distinct = set()
        for rank, loaded, state, index, option, origin, low, high in chain(leaders.values(), trials):
            child = add_placement(state, index, option, origin, low, high, rank[0])
            if child is None:
                continue
            if relaxed:
                key = tuple(sorted((idx, id(pose), tuple(position)) for idx, pose, position in child.loaded))
            else:
                key = (loaded, np.packbits(child.occupied).tobytes())
            if key in distinct:
                continue
            distinct.add(key)
            beam.append(child)
            if child.rank > best.rank:
                best = child
            if len(beam) >= beam_width:
                break
        if progress is not None:
            progress(depth, len(cargo))
        if not beam:
            break
    return best


def refine(best, cargo, box, blank, collision, *, progress=None):
    """Try smaller rotation changes with the other selected cargo held in place."""
    for step_index, (index, _, _) in enumerate(best.loaded, 1):
        base = blank
        original = None
        for other, option, origin in best.loaded:
            if other == index:
                original = option
                continue
            high = origin + option.extent
            low = np.minimum(base.low, origin) if base.loaded else origin
            high = np.maximum(base.high, high) if base.loaded else high
            base = add_placement(base, other, option, origin, low, high, base.volume + cargo[other].volume)
        entry = cargo[index]
        centers = entry.boxes.mean(axis=1)
        radii = (entry.boxes[:, 1] - entry.boxes[:, 0]) / 2
        for step in (8, 3):
            perturbations = Rotation.from_rotvec(
                np.vstack((np.zeros(3), np.eye(3), -np.eye(3))) * np.deg2rad(step)
            ).as_matrix()
            options = []
            for rotation in perturbations @ original.rotation:
                low, extent = bounds(centers, radii, rotation)
                if np.any(extent > box + EPS):
                    continue
                option = make_orientation(entry.boxes, rotation, low, extent)
                options.append(replace(option, collision_percent=original.collision_percent))
            for option, origin, low, high in placement_options(base, options, box, collision):
                if placement_rank(best.volume, len(best.loaded), low, high) <= best.rank:
                    continue
                candidate = add_placement(base, index, option, origin, low, high, best.volume)
                if candidate is not None and candidate.rank > best.rank:
                    best, original = candidate, option
        if progress is not None:
            progress(step_index, len(best.loaded))
    return best


def pair_refine(best, cargo, box, blank, collision):
    """Remove two items and try both reinsertion orders with a small beam."""
    def priority(pair):
        return sum(
            np.count_nonzero(np.isclose(origin, best.low) | np.isclose(origin + option.extent, best.high))
            for _, option, origin in pair
        )

    pairs = nlargest(PAIR_LIMIT, combinations(best.loaded, 2), key=priority)
    for (first, _, _), (second, _, _) in pairs:
        base = blank
        previous = {}
        for index, option, origin in best.loaded:
            if index in (first, second):
                previous[index] = option
                continue
            high = origin + option.extent
            low = np.minimum(base.low, origin) if base.loaded else origin
            high = np.maximum(base.high, high) if base.loaded else high
            base = add_placement(base, index, option, origin, low, high, base.volume + cargo[index].volume)
        for first_index, last_index in ((first, second), (second, first)):
            options = {
                index: (previous[index], *(option for option in cargo[index].orientations[:6] if option is not previous[index]))
                for index in (first_index, last_index)
            }
            moves = (
                (placement_rank(0, 0, low, high), option, origin, low, high)
                for option, origin, low, high in placement_options(
                    base, options[first_index], box, collision, position_width=4,
                )
            )
            for _, option, origin, low, high in nlargest(3, moves, key=lambda move: move[0]):
                state = add_placement(base, first_index, option, origin, low, high, base.volume + cargo[first_index].volume)
                if state is None:
                    continue
                for option, origin, low, high in placement_options(state, options[last_index], box, collision):
                    rank = placement_rank(best.volume, len(best.loaded), low, high)
                    if rank > best.rank:
                        candidate = add_placement(state, last_index, option, origin, low, high, best.volume)
                        if candidate is not None:
                            best = candidate
    return best


def enclosing_box_mm(extent):
    return tuple(np.maximum(10, np.ceil(extent - EPS)).astype(int).tolist())


def box_rank(dimensions):
    x, y, z = dimensions
    return prod(dimensions), x * y + y * z + z * x, x + y + z


def seed_box(models, rotations):
    """Build an upper bound by placing each cargo beside the current envelope."""
    size = np.zeros(3)
    placements = []
    ordered = sorted(models, key=lambda model: prod(model[1][:, 1].max(axis=0)), reverse=True)
    for item, boxes, volume in ordered:
        centers = boxes.mean(axis=1)
        radii = (boxes[:, 1] - boxes[:, 0]) / 2
        choices = []
        for rotation in rotations:
            low, extent = bounds(centers, radii, rotation)
            for axis in range(3):
                offset = np.zeros(3)
                offset[axis] = size[axis]
                expanded = np.maximum(size, offset + extent)
                choices.append((box_rank(enclosing_box_mm(expanded)), expanded, rotation, (offset - low) / 1000))
        _, size, rotation, origin = min(choices, key=lambda entry: entry[0])
        placements.append(Placement(item, rotation, origin, volume))
    return enclosing_box_mm(size), tuple(placements)


def search_box(items, models, rotations, box_mm, automatic=False, *, probe=False, use_gpu=None,
               progress=None, rasterized=None, tolerances=None):
    dimensions = np.asarray(box_mm, dtype=float)
    grid_mm = grid_for(dimensions, 65_000 if automatic else 100_000)
    box = dimensions / grid_mm
    shape = tuple(np.ceil(box).astype(int))
    cargo = []
    kinds = len({item.key for item in items})
    limit = 12 if probe else max(24, min(48, 240 // max(kinds, 1)))
    capacity = prod(dimensions)
    options_by_item = {}
    if progress is not None:
        progress(0, '筛选与栅格化货物姿态')
    for item, boxes_mm, volume in models:
        if volume > capacity + EPS:
            continue
        if item.key not in options_by_item:
            boxes = boxes_mm / grid_mm
            cached = None if rasterized is None else lambda index: rasterized(item.key, grid_mm, index)
            options = tuple(orientations(boxes, rotations, box, limit, refine_fit=not probe, rasterized=cached))
            if tolerances and (percent := tolerances[item.key]):
                options = tuple(replace(option, collision_percent=percent) for option in options)
            options_by_item[item.key] = Cargo(item, boxes, options, volume)
            if progress is not None:
                progress(30 * len(options_by_item) // max(kinds, 1), '筛选与栅格化货物姿态')
        entry = options_by_item[item.key]
        if entry.orientations:
            cargo.append(entry)
        elif automatic:
            return None
    blank = State(np.zeros(shape, dtype=bool), (), np.zeros(3), np.zeros(3), 0.)
    collision = insertion_fft(shape, use_gpu)
    search_progress = None
    if progress is not None:
        progress(30, '搜索摆放位置与入箱可达性')
        search_progress = lambda done, total: progress(
            30 + (70 if probe else 50) * done // total, f'搜索摆放位置 · {done}/{total} 层',
        )
    beam_width = 3 if probe else BEAM_WIDTH
    if len(cargo) >= 3 and SEARCH_WORKERS > 1:
        with ThreadPoolExecutor(max_workers=min(SEARCH_WORKERS, beam_width)) as pool:
            best = search(cargo, box, blank, collision, beam_width, progress=search_progress, pool=pool)
    else:
        best = search(cargo, box, blank, collision, beam_width, progress=search_progress)
    if automatic and len(best.loaded) < len(items):
        return None
    if not probe:
        refine_progress = None
        if progress is not None:
            progress(80, '细化摆放姿态')
            refine_progress = lambda done, total: progress(80 + 20 * done // total, '细化摆放姿态')
        best = refine(best, cargo, box, blank, collision, progress=refine_progress)
    return best, cargo, box, blank, grid_mm


def insertion_fft(shape, use_gpu):
    x, y, z = shape
    return PackingFFT((x, y, 2 * z), use_gpu=use_gpu)


def can_repack(placements, dimensions, offset, grid_mm):
    box = np.asarray(dimensions) / grid_mm
    shape = tuple(np.ceil(box).astype(int))
    state = State(np.zeros(shape, dtype=bool), (), None, None, 0.)
    collision = insertion_fft(shape, False)
    for index, option, position in placements:
        origin = position - offset
        limit = np.floor(box - option.extent + EPS).astype(int)
        if np.any(origin < 0) or np.any(origin > limit):
            return False
        if state.loaded:
            reachable, = reachable_positions(state, (option,), (limit,), collision)
            if not reachable[tuple(origin)]:
                return False
        state = add_placement(state, index, option, origin, None, None, 0.)
        if state is None:
            return False
    return True


def format_plan(items, box_mm, best, cargo, grid_mm, automatic=False):
    offset = np.zeros(3, dtype=int)
    if automatic and best.loaded:
        compact = enclosing_box_mm((best.high - best.low) * grid_mm)
        shift = best.low.astype(int)
        if can_repack(best.loaded, compact, shift, grid_mm):
            box_mm, offset = compact, shift
    placed = tuple(
        Placement(
            cargo[index].item, option.rotation, (origin - option.low - offset) * (grid_mm / 1000),
            cargo[index].volume,
        )
        for index, option, origin in best.loaded
    )
    remaining = Counter(position.item.key for position in placed)
    unplaced = []
    for item in items:
        if remaining[item.key]:
            remaining[item.key] -= 1
        else:
            unplaced.append(item)
    return Plan(tuple(box_mm), grid_mm, placed, tuple(unplaced))


def entry_path(free, origin):
    """Trace horizontal and vertical translations from the open top."""
    x, y, z = start = tuple(origin)
    if free[x, y, z:].all():
        return [(x, y, free.shape[2] - 1), start]
    parents = {start: None}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node[2] == free.shape[2] - 1:
            path = []
            while node is not None:
                path.append(node)
                node = parents[node]
            points = np.asarray(path)
            turns = np.any(np.diff(points, axis=0)[1:] != np.diff(points, axis=0)[:-1], axis=1)
            return points[np.r_[True, turns, True]]
        for direction in ((0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, -1)):
            next_node = tuple(a + b for a, b in zip(node, direction))
            if next_node not in parents and all(0 <= a < b for a, b in zip(next_node, free.shape)) and free[next_node]:
                parents[next_node] = node
                queue.append(next_node)
    raise ValueError('无法复现装入路径。')


def attach_entry_paths(plan, placements, offset, use_gpu, progress=None):
    box = np.asarray(plan.box_mm) / plan.grid_mm
    shape = tuple(np.ceil(box).astype(int))
    state = State(np.zeros(shape, dtype=bool), (), None, None, 0.)
    collision = insertion_fft(shape, use_gpu)
    result = []
    for placement, (index, option, position) in zip(plan.placed, placements):
        origin = position - offset
        x, y, z = np.floor(box - option.extent + EPS).astype(int)
        if np.any(origin < 0) or np.any(origin > (x, y, z)):
            raise ValueError('装箱方案超出箱体内尺寸。')
        window = (slice(x + 1), slice(y + 1), slice(shape[2] + 1))
        free, = free_positions(state, (option,), (window,), collision)
        next_state = add_placement(state, index, option, origin, None, None, 0.)
        if next_state is None or not free[tuple(origin)]:
            raise ValueError('装箱方案超过碰撞阈值。')
        route = entry_path(free, origin)
        motion = (np.asarray(route) - origin) * (plan.grid_mm / 1000)
        result.append(replace(placement, entry_offsets_m=tuple(map(tuple, motion))))
        state = next_state
        if progress is not None:
            progress(len(result), len(plan.placed))
    return replace(plan, placed=tuple(result))


def box_probes(best, models, rotations, cargo_volume):
    edges = np.array(best.box_mm, dtype=float)
    # Screen cheap bounding extents before rasterizing any candidate orientations.
    extents = []
    for _, boxes, _ in models:
        centers = boxes.mean(axis=1)
        radii = (boxes[:, 1] - boxes[:, 0]) / 2
        extents.append(np.array([bounds(centers, radii, rotation)[1] for rotation in rotations]))
    seen = set()
    candidates = []
    for first, second in product((.70, .85, 1., 1.15, 1.35), repeat=2):
        for fraction in (.97, .88):
            ratio = np.array([first, second, fraction / (first * second)])
            step = min(best.grid_mm, 10)
            dimensions = enclosing_box_mm(np.round(edges * ratio / step) * step)
            shape_key = tuple(sorted(dimensions))
            if shape_key in seen or not cargo_volume <= prod(dimensions) < prod(best.box_mm):
                continue
            if not all(np.any(np.all(options <= np.asarray(dimensions) + EPS, axis=1)) for options in extents):
                continue
            seen.add(shape_key)
            candidates.append(dimensions)
    candidates.sort(key=lambda dimensions: prod(dimensions), reverse=True)
    return candidates[:PROBE_LIMIT]


def solve(items, box_mm=None, *, use_gpu=None, progress=None, collision_percent=0., collision_overrides=None):
    if progress is None:
        def progress(percent, message):
            pass

    if box_mm is not None:
        box_mm = tuple(box_mm)
        dimensions = np.asarray(box_mm, dtype=float)
        if dimensions.shape != (3,) or not np.isfinite(dimensions).all() or np.any(dimensions < 10):
            raise ValueError('容器的各边须至少为 10 mm。')
    items = tuple(items)
    collision_percent = float(collision_percent)
    overrides = {key: float(value) for key, value in (collision_overrides or {}).items()}
    if not all(0 <= value <= 100 for value in (collision_percent, *overrides.values())):
        raise ValueError('碰撞阈值须在 0% 至 100% 之间。')
    tolerances = {item.key: overrides.get(item.key, collision_percent) for item in items}
    models = []
    geometry = {}
    progress(0, '读取货物材料体素')
    for index, item in enumerate(items, 1):
        if item.needs_rebuild:
            continue
        if item.key not in geometry:
            material = packing_material(item)
            collision = packing_collision_material(item, material)
            boxes = cargo_boxes(collision.solid, collision.pitch * 1000) + collision.origin * 1000
            volume = float(material.solid.sum() * (material.pitch * 1000) ** 3)
            geometry[item.key] = boxes, volume
        boxes, volume = geometry[item.key]
        if len(boxes):
            models.append((item, boxes, volume))
        progress(8 * index // len(items), '读取货物材料体素')
    rotations = sample_rotations()

    def finish(plan, search, offset):
        progress(92, '生成入箱路径')
        if search is not None:
            plan = attach_entry_paths(plan, search.loaded, offset, use_gpu, progress=lambda done, total: progress(
                92 + 7 * done // total, f'生成入箱路径 · {done}/{total} 件',
            ))
        progress(100, '装箱规划完成')
        return replace(plan, collision_percent=collision_percent,
                       collision_overrides=tuple((key, value) for key, value in overrides.items() if key in tolerances))

    if box_mm is not None:
        state, cargo, _, _, grid_mm = search_box(
            items, models, rotations, box_mm, use_gpu=use_gpu, tolerances=tolerances,
            progress=lambda percent, message: progress(8 + 83 * percent // 100, message),
        )
        plan = format_plan(items, box_mm, state, cargo, grid_mm)
        return finish(plan, state, np.zeros(3, dtype=int))
    if not items or len(models) != len(items):
        raise ValueError('自动生成箱子需要至少一件具有有效占用体素的货物。')

    progress(8, '构造可行箱体')
    seed_dimensions, seed_placements = seed_box(models, rotations[:24])
    best = Plan(seed_dimensions, grid_for(np.asarray(seed_dimensions), 65_000), seed_placements, ())
    # Summed material volume stops being a lower bound once overlaps are allowed.
    cargo_volume = 0 if any(tolerances.values()) else sum(model[2] for model in models)
    seed_edges = np.asarray(seed_dimensions)
    wider = enclosing_box_mm(np.clip(seed_edges.mean(), seed_edges, 1.3 * seed_edges))
    best_search = None
    best_offset = np.zeros(3, dtype=int)

    @lru_cache(maxsize=128)
    def rasterized(key, grid_mm, index):
        boxes = geometry[key][0] / grid_mm
        rotation = rotations[index]
        centers = boxes.mean(axis=1)
        low, extent = bounds(centers, (boxes[:, 1] - boxes[:, 0]) / 2, rotation)
        return make_orientation(boxes, rotation, low, extent)

    def try_box(dimensions, start, end, title, *, probe=False):
        nonlocal best, best_search, best_offset
        result = search_box(
            items, models, rotations, dimensions, automatic=True, probe=probe, use_gpu=use_gpu,
            tolerances=tolerances,
            progress=lambda percent, stage: progress(start + (end - start) * percent // 100, f'{title} · {stage}'),
            rasterized=rasterized,
        )
        if result is None:
            return
        state, cargo, box, blank, grid_mm = result
        plan = format_plan(items, dimensions, state, cargo, grid_mm, automatic=True)
        if box_rank(plan.box_mm) <= box_rank(best.box_mm):
            best, best_search = plan, (state, cargo, box, blank, grid_mm)
            best_offset = plan_offset(plan, state, grid_mm)

    seeds = tuple(dict.fromkeys((seed_dimensions, wider)))
    for index, dimensions in enumerate(seeds):
        if prod(best.box_mm) <= cargo_volume + EPS:
            break
        try_box(dimensions, 10 + 22 * index // len(seeds), 10 + 22 * (index + 1) // len(seeds), '检查初始箱体')
    if prod(best.box_mm) <= cargo_volume + EPS:
        return finish(best, None if best_search is None else best_search[0], best_offset)

    progress(32, '筛选更小的候选箱体')
    probes = box_probes(best, models, rotations, cargo_volume)
    for index, dimensions in enumerate(probes):
        if prod(dimensions) < prod(best.box_mm):
            try_box(
                dimensions, 33 + 49 * index // len(probes), 33 + 49 * (index + 1) // len(probes),
                f'候选箱体 {index + 1}/{len(probes)}', probe=True,
            )
    if best_search is not None and prod(best.box_mm) > cargo_volume + EPS:
        progress(83, '联合调整两件货物的摆放')
        state, cargo, box, blank, grid_mm = best_search
        improved = pair_refine(state, cargo, box, blank, insertion_fft(blank.occupied.shape, use_gpu))
        planning_dimensions = tuple(np.rint(box * grid_mm).astype(int))
        plan = format_plan(items, planning_dimensions, improved, cargo, grid_mm, automatic=True)
        if box_rank(plan.box_mm) < box_rank(best.box_mm):
            best = plan
            best_search = (improved, cargo, box, blank, grid_mm)
            best_offset = plan_offset(plan, improved, grid_mm)
    return finish(best, None if best_search is None else best_search[0], best_offset)


def plan_offset(plan, state, grid_mm):
    _, option, position = state.loaded[0]
    origin = plan.placed[0].origin_m * (1000 / grid_mm)
    return np.rint(position - option.low - origin).astype(int)
