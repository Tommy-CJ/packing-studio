from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


GRID = 0.01
MAX_BASE_GAP = .050


def body_indices(points, linkage=.014):
    """Return the main 3D component after thinning the samples."""
    finite = np.flatnonzero(np.isfinite(points).all(axis=1))
    if len(finite) < 2:
        return finite
    samples = points[finite]
    _, inverse, counts = np.unique(
        np.floor(samples / .004).astype(np.int64), axis=0, return_inverse=True, return_counts=True,
    )
    centers = np.column_stack([
        np.bincount(inverse, weights=axis) / counts for axis in samples.T
    ])
    pairs = cKDTree(centers).query_pairs(linkage, output_type='ndarray')
    graph = coo_matrix(
        (np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])),
        shape=(len(centers), len(centers)),
    ).tocsr()
    _, labels = connected_components(graph, directed=False)
    main = np.argmax(np.bincount(labels, weights=counts))
    return finite[labels[inverse] == main]


@lru_cache(maxsize=12)
def _load_clean_cloud(path, modified_ns):
    cloud = o3d.io.read_point_cloud(str(path))
    if cloud.is_empty() or not cloud.has_colors():
        raise ValueError('无法读取保存的彩色点云')
    points, colors = np.asarray(cloud.points), np.asarray(cloud.colors)
    chosen = body_indices(points)
    if not len(chosen):
        raise ValueError('点云中没有有效的货物主体')
    return points[chosen], colors[chosen], len(points) - len(chosen)


def load_clean_cloud(item):
    path = item.folder / 'color.ply'
    return _load_clean_cloud(path, path.stat().st_mtime_ns)


def height_grid(points):
    # Include every sample, even when it lies just past a cell boundary.
    xy = np.maximum(0, np.ceil(points[:, :2] / GRID - 1e-8).astype(int) - 1)
    height = np.maximum(1, np.ceil(points[:, 2] / GRID - 1e-8).astype(int))
    heights = np.zeros(tuple(xy.max(axis=0) + 1), dtype=np.int32)
    np.maximum.at(heights, tuple(xy.T), height)
    footprint = heights > 0
    padded = np.pad(footprint, 1)
    closed = ndimage.binary_closing(padded)[1:-1, 1:-1] | footprint
    filled = ndimage.binary_fill_holes(closed)
    nearest = ndimage.distance_transform_edt(~footprint, return_distances=False, return_indices=True)
    return np.where(filled, heights[tuple(nearest)], 0)


def packing_material(item):
    if item.material is not None:
        return item.material
    heights = item.heights
    if item.source == 'phone':
        points, _, _ = load_clean_cloud(item)
        heights = height_grid(points)
    levels = np.arange(1, int(heights.max()) + 1)
    return MaterialGrid(heights[:, :, None] >= levels, GRID, np.zeros(3))


def packing_collision_material(item, material):
    # Center-sampled material can miss cells crossed by the closed surface.
    # Include those cells for collision checks and keep the measured volume.
    path = item.folder / 'model.obj'
    if item.material is None or not (path.is_file() and (item.folder / 'texture.png').is_file()):
        return material
    return _include_mesh_surface(path, material)


def _include_mesh_surface(path, material):
    import pyvista as pv

    surface = pv.read(path).triangulate()
    if not surface.n_faces:
        return material
    points = np.asarray(surface.points)
    faces = surface.faces.reshape(-1, 4)[:, 1:]
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(points), o3d.utility.Vector3iVector(faces))
    pitch, origin = material.pitch, material.origin
    shift = np.minimum(0, np.floor((points.min(axis=0) - origin) / pitch).astype(int))
    lower = origin + shift * pitch
    upper = np.maximum(points.max(axis=0), origin + np.asarray(material.solid.shape) * pitch)
    shell = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(mesh, pitch, lower, upper)
    indices = np.asarray([voxel.grid_index for voxel in shell.get_voxels()], dtype=int).reshape(-1, 3)
    start = np.minimum(0, indices.min(axis=0, initial=0))
    stop = np.maximum(np.asarray(material.solid.shape) - shift, indices.max(axis=0, initial=-1) + 1)
    solid = np.zeros(stop - start, dtype=bool)
    interior = -shift - start
    solid[tuple(slice(begin, begin + size) for begin, size in zip(interior, material.solid.shape))] = material.solid
    solid[tuple((indices - start).T)] = True
    return MaterialGrid(solid, pitch, lower + start * pitch)


@dataclass(frozen=True)
class MaterialGrid:
    solid: np.ndarray
    pitch: float
    origin: np.ndarray

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as content:
            solid, pitch, origin = (content[key] for key in ('solid', 'pitch', 'origin'))
        if (solid.ndim != 3 or solid.dtype != bool or not solid.any()
                or pitch.ndim != 0 or not np.isfinite(pitch) or pitch <= 0
                or origin.shape != (3,) or not np.isfinite(origin).all()):
            raise ValueError('三维材料体素无效')
        return cls(solid, float(pitch), origin)


@dataclass(frozen=True)
class Item:
    key: str
    name: str
    folder: Path
    heights: np.ndarray
    source: str = 'phone'
    needs_rebuild: bool = False
    material: MaterialGrid | None = None

    @property
    def size_mm(self):
        if self.material is not None:
            return tuple(round(size * self.material.pitch * 1000) for size in self.material.solid.shape)
        return tuple(value * 10 for value in (*self.heights.shape, int(self.heights.max())))


def write_item(data: Path, name: str, staged: Path, cloud, heights, capture_width, source='phone',
               *, material=None, needs_rebuild=False):
    key = uuid4().hex
    if not o3d.io.write_point_cloud(str(staged / 'color.ply'), cloud):
        raise OSError('写入彩色 PLY 失败')
    np.save(staged / 'heights.npy', heights, allow_pickle=False)
    if material is not None:
        np.savez_compressed(staged / 'material.npz', solid=material.solid, pitch=material.pitch, origin=material.origin)
    (staged / 'item.json').write_text(
        json.dumps(
            {'key': key, 'name': name, 'capture_width': capture_width, 'source': source,
             'support_checked': True, 'needs_rebuild': needs_rebuild},
            ensure_ascii=False,
        ),
        encoding='utf-8',
    )
    destination = data / key
    staged.rename(destination)
    return Item(key, name, destination, heights, source, needs_rebuild, material)


def trash_item(data: Path, item: Item):
    root = data.resolve()
    source = item.folder.resolve()
    trash = root / '.trash'
    if source.parent != root or not (source / 'item.json').is_file() or source == trash:
        raise ValueError('货物目录无效。')
    if trash.resolve() != trash:
        raise ValueError('回收目录必须位于项目数据目录内。')
    trash.mkdir(exist_ok=True)
    destination = trash / source.name
    if destination.exists():
        destination = trash / f'{source.name}-{uuid4().hex}'
    source.rename(destination)
    return destination


def load_items(data: Path):
    items = []
    failed = []
    for path in sorted(data.glob('*/item.json'), key=lambda entry: entry.stat().st_mtime):
        try:
            metadata = json.loads(path.read_text(encoding='utf-8'))
            heights = np.load(path.parent / 'heights.npy', allow_pickle=False)
            if heights.ndim != 2 or not heights.size or not np.any(heights > 0):
                raise ValueError('无有效的货物体素')
            if not (path.parent / 'color.ply').is_file():
                raise FileNotFoundError('缺少彩色点云')
            name = metadata['name']
            legacy_source = 'demo' if name.startswith('示例') or name in ('L 形货物', '小货物') else 'phone'
            source = metadata.get('source', legacy_source)
            needs_rebuild = metadata.get('needs_rebuild', False)
            if source == 'phone' and not metadata.get('support_checked'):
                cloud = o3d.io.read_point_cloud(str(path.parent / 'color.ply'))
                vertical = np.asarray(cloud.points)[:, 2]
                needs_rebuild = not len(vertical) or np.percentile(vertical, 3) > MAX_BASE_GAP
            material_path = path.with_name('material.npz')
            material = MaterialGrid.load(material_path) if material_path.is_file() else None
            items.append(Item(metadata['key'], name, path.parent, heights, source, needs_rebuild, material))
        except (ValueError, OSError, KeyError):
            failed.append(path.parent.name)
    return items, failed
