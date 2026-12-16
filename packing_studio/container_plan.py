from dataclasses import dataclass
from itertools import permutations, product
import json
from math import prod
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np


# Representative internal dimensions (X length, Y width, Z height), in mm.
CONTAINERS = {
    '20GP': ('20 英尺普柜', (5900, 2352, 2393)),
    '40GP': ('40 英尺普柜', (12032, 2352, 2393)),
    '40HC': ('40 英尺高柜', (12032, 2352, 2698)),
    '45HC': ('45 英尺高柜', (13556, 2352, 2698)),
}


@dataclass(frozen=True)
class Carton:
    key: str
    name: str
    box_mm: tuple
    packing: dict


def load_cartons(data):
    path = data / 'cartons.json'
    if not path.exists():
        return []
    presets = json.loads(path.read_text(encoding='utf-8'))
    cartons = []
    for row in presets:
        size = tuple(row['box_mm'])
        if len(size) != 3 or any(type(edge) is not int or edge <= 0 for edge in size):
            raise ValueError('已保存的打包箱尺寸无效。')
        cartons.append(Carton(row['key'], row['name'], size, row['packing']))
    return cartons


def save_cartons(data, cartons):
    data.mkdir(exist_ok=True, parents=True)
    presets = [dict(key=box.key, name=box.name, box_mm=box.box_mm, packing=box.packing) for box in cartons]
    with NamedTemporaryFile(dir=data, delete=False, mode='w', encoding='utf-8') as stream:
        temporary = Path(stream.name)
        try:
            json.dump(presets, stream, ensure_ascii=False, indent=2)
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(data / 'cartons.json')
    finally:
        temporary.unlink(missing_ok=True)


def carton_from_plan(name, plan, exterior):
    return Carton(uuid4().hex, name, tuple(exterior), plan.as_json())


@dataclass(frozen=True)
class CartonPlacement:
    carton: Carton
    start_mm: tuple
    size_mm: tuple
    axes: tuple

    def points_in_container(self, points):
        outer = np.asarray(self.carton.box_mm) / 1000
        inner = np.asarray(self.carton.packing['container_mm']) / 1000
        points = (np.asarray(points) + (outer - inner) / 2)[..., self.axes].copy()
        # Keep the rotation right-handed after an odd axis permutation.
        if is_odd(self.axes):
            points[..., 0] = self.size_mm[0] / 1000 - points[..., 0]
        return points + np.asarray(self.start_mm) / 1000


@dataclass(frozen=True)
class ContainerPlan:
    model: str
    box_mm: tuple
    placed: tuple
    unplaced: tuple

    @property
    def utilization(self):
        return sum(prod(p.size_mm) for p in self.placed) / prod(self.box_mm)

    def as_json(self):
        cartons = {p.carton.key: p.carton for p in self.placed}
        return {
            'container_model': self.model,
            'container_mm': list(self.box_mm),
            'utilization': self.utilization,
            'cartons': {key: {'name': carton.name, 'box_mm': carton.box_mm, 'packing': carton.packing}
                        for key, carton in cartons.items()},
            'placements': [
                {'instance_id': i, 'carton_id': p.carton.key, 'origin_mm': p.start_mm,
                 'size_mm': p.size_mm, 'axes': p.axes, 'reverse_x': is_odd(p.axes)}
                for i, p in enumerate(self.placed, 1)
            ],
            'unplaced': [
                {'carton_id': carton.key, 'name': carton.name, 'quantity': count}
                for carton, count in self.unplaced
            ],
        }


def is_odd(axes):
    a, b, c = axes
    return (a - b) * (b - c) * (a - c) > 0


def carton_orientations(size):
    seen = set()
    for axes in permutations(range(3)):
        placed = tuple(size[axis] for axis in axes)
        if placed not in seen:
            seen.add(placed)
            yield placed, axes


def block_counts(room, quantity, order):
    counts = [1, 1, 1]
    for axis in order:
        counts[axis] = min(quantity, room[axis])
        quantity //= counts[axis]
    return tuple(counts)


def box_layout(box_mm, choices, quantities, growth, split, preference):
    spaces = [((0, 0, 0), box_mm)]
    remaining = list(quantities)
    packed = []
    while spaces and any(remaining):
        start, capacity = spaces.pop()
        candidate, best = None, None
        for index, options in enumerate(choices):
            if not remaining[index]:
                continue
            for dimensions, axes in options:
                room = tuple(available // size for available, size in zip(capacity, dimensions))
                if not all(room):
                    continue
                counts = block_counts(room, remaining[index], growth)
                size = tuple(a * b for a, b in zip(counts, dimensions))
                volume = prod(size)
                if preference:
                    slack = tuple(a - b for a, b in zip(capacity, size))
                    score = (volume, -min(slack), prod(dimensions))
                else:
                    score = (volume, prod(dimensions), size[2])
                if best is None or score > best:
                    best, candidate = score, (index, dimensions, axes, counts, size)
        if candidate is None:
            continue
        index, dimensions, axes, counts, size = candidate
        remaining[index] -= prod(counts)
        packed.extend(
            (index, tuple(offset + step * dimension for offset, step, dimension in zip(start, coordinate, dimensions)),
             dimensions, axes)
            for coordinate in product(*(range(count) for count in counts))
        )
        # Split the floor around the new block. Only the area directly above
        # the new block is available for stacking.
        extent = list(capacity)
        children = []
        for axis in (*split, 2):
            available = extent[axis] - size[axis]
            if available:
                child_start, child_size = list(start), extent.copy()
                child_start[axis] += size[axis]
                child_size[axis] = available
                children.append((tuple(child_start), tuple(child_size)))
            extent[axis] = size[axis]
        children.sort(key=lambda space: (-space[0][2], prod(space[1])))
        spaces.extend(children)
    volume = sum((count - left) * prod(choices[index][0][0])
                 for index, (count, left) in enumerate(zip(quantities, remaining)))
    return (volume, len(packed)), packed, remaining


def solve_container(model, lots, *, progress=None):
    _, box_mm = CONTAINERS[model]
    if not lots:
        raise ValueError('请至少选择一种打包箱，并设置装柜数量。')
    cartons, quantities = zip(*lots)
    choices = [tuple(carton_orientations(carton.box_mm)) for carton in cartons]
    upper = min(prod(box_mm), sum(prod(carton.box_mm) * n for carton, n in lots))
    best = (-1, 0)
    layouts = tuple(product(permutations(range(3)), ((0, 1), (1, 0)), (False, True)))
    for index, (growth, split, preference) in enumerate(layouts, 1):
        if progress is not None:
            progress(95 * (index - 1) // len(layouts), f'比较分区和堆叠顺序 · {index}/{len(layouts)}')
        score, packed, remaining = box_layout(box_mm, choices, quantities, growth, split, preference)
        if score > best:
            best, placements, counts = score, packed, remaining
        if best[0] == upper:
            break
    # Animate from the floor up, loading the far end of each layer first.
    placements.sort(key=lambda row: (row[1][2], -row[1][0], row[1][1]))
    plan = ContainerPlan(
        model, box_mm, tuple(CartonPlacement(cartons[index], start, size, axes)
                             for index, start, size, axes in placements),
        tuple((carton, count) for carton, count in zip(cartons, counts) if count),
    )
    if progress is not None:
        progress(100, '装柜规划完成')
    return plan
