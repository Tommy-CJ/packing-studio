from math import ceil, log2, prod

import numpy as np
import open3d as o3d
from scipy.ndimage import distance_transform_edt, gaussian_filter, grey_erosion, minimum_filter
from scipy.spatial import cKDTree
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkFiltersCore import vtkFlyingEdges3D

from .models import MaterialGrid


MAX_GRID_POINTS = 2_000_000
QUERY_BATCH = 100_000


def clean_mesh(mesh, min_area=None):
    mesh.merge_close_vertices(1e-6)
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_non_manifold_edges()
    if mesh.has_triangles():
        labels, _, areas = mesh.cluster_connected_triangles()
        areas = np.asarray(areas)
        keep = np.arange(len(areas)) == areas.argmax()
        if min_area is not None:
            keep |= areas >= max(min_area, areas.max() * .01)
        mesh.remove_triangles_by_mask(~keep[np.asarray(labels)])
    return mesh.remove_unreferenced_vertices()


def observed_mesh(recording, cloud):
    extracted = recording.volume.extract_triangle_mesh(weight_threshold=recording.minimum_views - 1).cpu()
    if extracted.is_empty():
        return o3d.geometry.TriangleMesh()
    world = extracted.vertex.positions.numpy()
    vertices = recording.last_transform.apply(world)
    faces = extracted.triangle.indices.numpy()
    radius = max(.010, recording.voxel_size * 2.75)
    distances = cKDTree(np.asarray(cloud.points)).query(vertices, distance_upper_bound=radius)[0]
    supported = np.isfinite(distances[faces]).all(axis=1)
    if recording.silhouettes and supported.any():
        supported[supported] = recording.preserve_silhouette(world[faces[supported]].mean(axis=1))
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces[supported]),
    )
    return clean_mesh(mesh, min_area=12 * recording.voxel_size**2)


def fit_surface(mesh, pitch):
    if len(mesh.vertices) < 20:
        raise ValueError('有效的三角面太少，无法拟合缺失表面。')
    if len(mesh.cluster_connected_triangles()[1]) == 1 and mesh.is_watertight():
        return mesh, True

    # Screened Poisson extends the measured positions and normals across
    # missing parts of the surface, including curved undersides.
    mesh.compute_vertex_normals()
    samples = o3d.geometry.PointCloud(mesh.vertices)
    samples.normals = mesh.vertex_normals
    samples = samples.voxel_down_sample(pitch * .75).normalize_normals()
    extent = np.ptp(np.asarray(samples.points), axis=0).max()
    depth = int(np.clip(ceil(log2(extent / pitch)) + 1, 6, 9))
    open_fit = None
    for scale in (1.2, 1.55, 2.):
        fitted, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            samples, depth=depth, scale=scale, n_threads=6,
        )
        fitted = clean_mesh(fitted)
        if fitted.has_triangles() and fitted.is_watertight():
            return fitted, True
        if fitted.has_triangles():
            open_fit = fitted
    if open_fit is not None:
        # Poisson can cut its isosurface at the octree boundary. Close those
        # outer loops before sampling the fitted field near the object.
        fitted = o3d.t.geometry.TriangleMesh.from_legacy(open_fit).fill_holes(hole_size=3 * extent).to_legacy()
        fitted = clean_mesh(fitted)
        if fitted.has_triangles() and fitted.is_watertight():
            return fitted, True
        # The Poisson extractor already orients its faces. Use the measured
        # normals to verify the sign of the open fit locally; the final
        # contour still has to pass closedness and intersection checks.
        closest = ray_scene(open_fit).compute_closest_points(
            o3d.core.Tensor(np.asarray(samples.points), dtype=o3d.core.Dtype.Float32), nthreads=6,
        )
        alignment = np.einsum('ij,ij->i', closest['primitive_normals'].numpy(), np.asarray(samples.normals))
        if np.median(alignment) < 0:
            triangles = np.asarray(open_fit.triangles)
            triangles[:, [1, 2]] = triangles[:, [2, 1]]
        return open_fit, False
    raise ValueError('缺口周围的表面不足以拟合闭合曲面，请补扫缺口的侧边。')


def depth_views(observations):
    chosen = []
    for view in observations:
        pose = view[0]
        if any(
            np.linalg.norm(pose[:3, 3] - other[0][:3, 3]) < .025
            and pose[:3, 2] @ other[0][:3, 2] > .995 for other in chosen
        ):
            continue
        chosen.append(view)
    for index in np.linspace(0, len(chosen) - 1, min(len(chosen), 32), dtype=int):
        pose, intrinsics, depth, _ = chosen[index]
        # Use a full pixel neighbourhood. Missing returns and depth edges
        # provide no reliable evidence for removing a thin wall.
        usable = np.where(np.isfinite(depth) & (depth > .12) & (depth < 1.8), depth, 0)
        yield pose, intrinsics, minimum_filter(usable, size=3, mode='constant')


def free_distance(points, views, margin):
    strongest = np.zeros(len(points), dtype=np.float32)
    second = np.zeros_like(strongest)
    for pose, (fx, fy, cx, cy), depth in views:
        optical = (points - pose[:3, 3]) @ pose[:3, :3]
        in_front = np.flatnonzero(optical[:, 2] > .12)
        x, y, z = optical[in_front].T
        cols = np.rint(fx * x / z + cx).astype(int)
        rows = np.rint(fy * y / z + cy).astype(int)
        h, w = depth.shape
        inside = (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h)
        ids = in_front[inside]
        gap = depth[rows[inside], cols[inside]] - z[inside]
        second[ids] = np.maximum(second[ids], np.minimum(strongest[ids], gap))
        strongest[ids] = np.maximum(strongest[ids], gap)
    return np.maximum(second - margin, strongest - 3 * margin)


def ray_scene(mesh):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene


def underside_limit(measured, origin, shape, pitch):
    cells = np.rint((measured[:, :2] - origin[:2]) / pitch).astype(int)
    heights = np.full(shape[:2], np.inf)
    np.minimum.at(heights, tuple(cells.T), measured[:, 2])
    # Low samples on the side of a foot also constrain its interior columns.
    # Propagate their height with a distance penalty to avoid flattening nearby
    # regions that have a higher observed underside.
    radius = ceil(.030 / pitch)
    x, y = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    distance = np.hypot(x, y) * pitch
    heights = grey_erosion(heights, footprint=distance <= radius * pitch, structure=-.65 * distance)
    nearest = distance_transform_edt(~np.isfinite(heights), return_distances=False, return_indices=True)
    envelope = gaussian_filter(heights[tuple(nearest)], sigma=1.)
    # Limit unsupported downward extrapolation relative to the local
    # contour. The desk remains the lower bound in contact areas.
    extension = np.clip(5 * pitch, .012, .024)
    return np.maximum(0., envelope - extension)


def sample_surface(recording, measured, fitted, cancelled, progress=None):
    mesh, closed = fitted
    lower, upper = measured.min(axis=0), measured.max(axis=0)
    lower[2] = 0.
    pitch = recording.voxel_size
    while True:
        low = np.floor(lower / pitch).astype(int) - 3
        high = np.ceil(upper / pitch).astype(int) + 3
        shape = tuple(high - low)
        if prod(shape) <= MAX_GRID_POINTS:
            break
        pitch *= 1.1
    origin = (low + .5) * pitch
    underside = underside_limit(measured, origin, shape, pitch)
    field = np.empty(shape, dtype=np.float32)
    flat = field.ravel()
    scene = ray_scene(mesh)
    tree = cKDTree(measured)
    views = tuple(depth_views(recording.observations))
    margin = max(.008, pitch * 2)
    for start in range(0, len(flat), QUERY_BATCH):
        if cancelled():
            return None
        stop = min(start + QUERY_BATCH, len(flat))
        nodes = np.column_stack(np.unravel_index(np.arange(start, stop), shape))
        locations = origin + nodes * pitch
        points = o3d.core.Tensor(locations, dtype=o3d.core.Dtype.Float32)
        if closed:
            signed = scene.compute_signed_distance(points, nthreads=6, nsamples=3).numpy()
        else:
            # An isosurface cut by the Poisson domain cannot use ray parity.
            # The oriented fit still defines a local inside at each sample.
            closest = scene.compute_closest_points(points, nthreads=6)
            difference = locations - closest['points'].numpy()
            side = np.einsum('ij,ij->i', difference, closest['primitive_normals'].numpy())
            signed = np.copysign(np.linalg.norm(difference, axis=1), side)
        candidates = np.flatnonzero((signed < 0) & (locations[:, 2] >= 0))
        if len(candidates) and views:
            local = locations[candidates]
            free = free_distance(recording.last_transform.inverse(local), views, margin)
            measured_distance = tree.query(local, distance_upper_bound=2 * pitch)[0]
            free = np.minimum(free, measured_distance - pitch)
            signed[candidates] = np.maximum(signed[candidates], free)
        flat[start:stop] = np.maximum(signed, underside[nodes[:, 0], nodes[:, 1]] - locations[:, 2])
        if progress is not None:
            progress(72 + 9 * stop // len(flat), '校验观测深度与曲面')
    for axis in range(3):
        boundary = np.moveaxis(field, axis, 0)
        boundary[0] = np.maximum(boundary[0], pitch)
        boundary[-1] = np.maximum(boundary[-1], pitch)
    return field, origin, pitch


def contour(field, origin, pitch, level):
    grid = vtkImageData()
    grid.SetDimensions(*field.shape)
    grid.SetOrigin(*origin)
    grid.SetSpacing(pitch, pitch, pitch)
    grid.GetPointData().SetScalars(numpy_to_vtk(field.ravel(order='F'), deep=True))
    surface = vtkFlyingEdges3D()
    surface.SetInputData(grid)
    surface.SetValue(0, level)
    surface.ComputeNormalsOff()
    surface.Update()
    result = surface.GetOutput()
    if not result.GetNumberOfPolys():
        return None
    vertices = vtk_to_numpy(result.GetPoints().GetData()).astype(float)
    polys = result.GetPolys()
    faces = vtk_to_numpy(polys.GetConnectivityArray()).reshape(-1, 3)
    return checked_mesh(vertices, faces)


def checked_mesh(vertices, faces):
    mesh = clean_mesh(o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces),
    ))
    if not mesh.has_triangles() or not mesh.orient_triangles() or not mesh.is_watertight():
        return None
    triangles = np.asarray(mesh.triangles)
    a, b, c = np.asarray(mesh.vertices)[triangles].transpose(1, 0, 2)
    if np.einsum('ij,ij->', a, np.cross(b, c)) < 0:
        triangles[:, [1, 2]] = triangles[:, [2, 1]]
    return mesh


def material_from_surface(mesh, field, origin, pitch, level, cancelled, progress=None):
    scene = ray_scene(mesh)
    candidates = np.argwhere(field < level)
    solid = np.zeros(field.shape, dtype=bool)
    for start in range(0, len(candidates), QUERY_BATCH):
        if cancelled():
            return None
        nodes = candidates[start:start + QUERY_BATCH]
        points = o3d.core.Tensor(origin + nodes * pitch, dtype=o3d.core.Dtype.Float32)
        solid[tuple(nodes.T)] = scene.compute_occupancy(points, nthreads=6, nsamples=3).numpy() > .5
        if progress is not None:
            progress(85 + 3 * min(start + QUERY_BATCH, len(candidates)) // len(candidates), '计算材料占用体素')
    occupied = np.argwhere(solid)
    if not len(occupied):
        raise ValueError('未生成有效的三维材料体素。')
    low, high = occupied.min(axis=0), occupied.max(axis=0) + 1
    bounds = tuple(slice(start, stop) for start, stop in zip(low, high))
    return MaterialGrid(solid[bounds].copy(), pitch, origin + (low - .5) * pitch)


def complete_surface(recording, observed, cancelled, *, progress=None):
    if cancelled():
        return None
    if progress is not None:
        progress(68, '拟合缺失表面')
    measured = np.asarray(observed.vertices)
    fitted = fit_surface(observed, recording.voxel_size)
    if progress is not None:
        progress(72, '校验观测深度与曲面')
    sampled = sample_surface(recording, measured, fitted, cancelled, progress)
    if sampled is None:
        return None
    field, origin, pitch = sampled
    if progress is not None:
        progress(82, '提取并验证闭合网格')
    for sigma in (0., .45):
        smooth = gaussian_filter(field, sigma) if sigma else field
        for minimum_distance in (0., .05 * pitch, .15 * pitch, .4 * pitch):
            if cancelled():
                return None
            # Keep lattice signs while avoiding sliver triangles where a zero
            # crossing falls almost exactly on a grid node.
            adjusted = np.copysign(np.maximum(abs(smooth), minimum_distance), smooth)
            mesh = contour(adjusted, origin, pitch, 0.)
            if mesh is not None:
                material = material_from_surface(mesh, adjusted, origin, pitch, 0., cancelled, progress)
                return None if material is None else (mesh, material)
    raise ValueError('拟合后仍有开放边或自交，请补扫缺口周围。')
