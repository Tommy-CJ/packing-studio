from dataclasses import dataclass, replace
from math import atan2, pi

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation

from .frames import Frame, depth_rays
from .models import GRID, body_indices
from .support_plane import SupportPlane, estimate_support


MAX_DEPTH = 1.8
SURFACE_VOXEL = .0045
MASK_VOXEL = .006
MIN_PIXELS = 80
NEIGHBORS = np.ones((3, 3, 3), dtype=bool)


def tsdf_volume(voxel_size, device=None):
    if device is None:
        device = o3d.core.Device('CUDA:0' if o3d.core.cuda.is_available() else 'CPU:0')
    return o3d.t.geometry.VoxelBlockGrid(
        attr_names=('tsdf', 'weight', 'color'),
        attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
        attr_channels=((1,), (1,), (3,)),
        voxel_size=voxel_size, block_resolution=8, block_count=1024, device=device,
    )


def point_cloud(points, colors):
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.colors = o3d.utility.Vector3dVector(colors)
    return cloud


def remove_preview_fragments(mesh, pitch):
    mesh.remove_degenerate_triangles()
    if mesh.has_triangles():
        labels, _, areas = mesh.cluster_connected_triangles()
        areas = np.asarray(areas)
        main = int(areas.argmax())
        # Keep separate surface patches when there is enough measured area.
        # A few disconnected triangles should never set the camera bounds.
        minimum = np.clip(areas[main] * .012, 1.5 * pitch ** 2, 6 * pitch ** 2)
        keep = areas >= minimum
        keep[main] = True
        mesh.remove_triangles_by_mask(~keep[np.asarray(labels)])
    return mesh.remove_unreferenced_vertices()


@dataclass(frozen=True)
class TargetSelection:
    anchor: np.ndarray
    mask: np.ndarray
    floor: SupportPlane


@dataclass(frozen=True)
class ModelTransform:
    rotation: np.ndarray
    offset: np.ndarray
    floor: float

    def apply(self, vertices):
        points = np.asarray(vertices).copy()
        points[:, :2] = points[:, :2] @ self.rotation - self.offset
        points[:, 2] -= self.floor
        return points

    def inverse(self, vertices):
        points = np.asarray(vertices).copy()
        points[:, :2] = (points[:, :2] + self.offset) @ self.rotation.T
        points[:, 2] += self.floor
        return points


@dataclass
class PreparedView:
    frame: Frame
    depth: np.ndarray
    pose: np.ndarray
    surface: np.ndarray
    holes: np.ndarray | None
    registration_points: np.ndarray
    reference: cKDTree | None
    integrated: bool


class Reconstruction:
    def __init__(
        self, capture_width, foreground=None, *, voxel_size=SURFACE_VOXEL,
        minimum_views=2, refine_pose=False, depth_filter=False, loop_closure=False,
    ):
        self.capture_width = capture_width
        self.foreground = foreground
        self.voxel_size = voxel_size
        self.minimum_views = minimum_views
        self.refine_pose = refine_pose
        self.depth_filter = depth_filter
        self.loop_closure = loop_closure
        self.prepared_views = []
        self.loop_updates = 0
        self.target = None
        self.floor = None
        self.clearance = .012
        self.support_heights = []
        self.views = 0
        self.sectors = set()
        self.overhead = False
        self.last_pose = None
        self.ray_cache = None
        self.support = None
        self.support_points = np.empty((0, 3))
        self.observed = None
        self.observations = []
        self.camera_preview = None
        self.last_mask = None
        self.last_foreground_mask = None
        self.last_fused_pose = None
        self.last_transform = None
        self.registration_reference = None
        self.registration_tree = None
        self.initial_reference = None
        self.initial_pose = None
        self.pose_changes = []
        self.silhouettes = []
        self.volume = tsdf_volume(voxel_size)
        self.status = '请把镜头中心对准货物，保留周围可见桌面'

    def project(self, frame):
        key = (frame.depth.shape, tuple(frame.intrinsics))
        if self.ray_cache is None or self.ray_cache[0] != key:
            self.ray_cache = (key, depth_rays(*key))
        valid = np.isfinite(frame.depth) & (frame.depth > .12) & (frame.depth < MAX_DEPTH)
        rays = self.ray_cache[1]
        indices = valid.nonzero()
        pose = frame.camera_to_world
        points = (rays[indices] * frame.depth[indices][:, None]) @ pose[:3, :3].T + pose[:3, 3]
        return indices, points

    def prepare_selection(self, frame, position):
        indices, points = self.project(frame)
        height, width = frame.depth.shape
        boxed = len(position) == 4
        bounds = np.asarray(position).reshape(-1, 2) * [width, height]
        pixel_bounds = np.clip(bounds.astype(int), 0, [width - 1, height - 1])
        if boxed:
            masks, scores = self.foreground.masks_for_box(frame, pixel_bounds.ravel())
            (left, top), (right, bottom) = pixel_bounds
            inside_box = np.zeros((height, width), dtype=bool)
            inside_box[top:bottom + 1, left:right + 1] = True
            masks &= inside_box
        else:
            column, row = pixel_bounds[0]
            masks, scores = self.foreground.masks_for_point(frame, [column, row])
            nearby = (np.abs(indices[0] - row) <= 5) & (np.abs(indices[1] - column) <= 5)
        best = None
        warning = '没有找到可用的目标轮廓，请重新点选或框选物体。'
        for index in np.argsort(scores)[::-1]:
            mask = masks[index]
            if not MIN_PIXELS <= mask.sum() <= height * width * .60:
                continue
            inside = mask[indices]
            if not boxed and (not mask[row, column] or (nearby & inside).sum() < 12):
                continue
            if best is None:
                best = mask
            floor = estimate_support(points, indices, mask)
            if floor is None:
                warning = '目标旁的桌面无法确认，请让物体底部和周围桌面入镜。'
                continue
            if boxed:
                center_x, center_y = bounds.mean(axis=0)
                candidates = np.flatnonzero(inside & (points[:, 2] > floor.height + floor.clearance))
                if len(candidates) < 12:
                    warning = '框内有效的物体深度不足，请调整角度或缩小选框。'
                    continue
                distance = (indices[0][candidates] - center_y)**2 + (indices[1][candidates] - center_x)**2
                selected = candidates[np.argmin(distance)]
                row, column = indices[0][selected], indices[1][selected]
                nearby = (np.abs(indices[0] - row) <= 5) & (np.abs(indices[1] - column) <= 5)
                inside &= points[:, 2] > floor.height + floor.clearance
            seed = nearby & inside
            anchor = np.median(points[seed], axis=0)
            if anchor[2] <= floor.height + floor.clearance:
                warning = '选点太靠近桌面，请点选物体主体上方。'
                continue
            return TargetSelection(anchor, mask, floor), mask, '检查高亮轮廓。Shift 点击补选，Ctrl 点击或拖框减选。'
        return None, best, warning

    def extend_selection(self, frame, selection, position):
        height, width = frame.depth.shape
        point = np.clip((np.asarray(position) * [width, height]).astype(int), 0, [width - 1, height - 1])
        mask = self.foreground.component_at(frame, point)
        if mask is None or mask.sum() < MIN_PIXELS:
            return None
        combined = selection.mask | mask
        if combined.sum() > height * width * .60:
            return None
        pixels, points = self.project(frame)
        floor = estimate_support(points, pixels, combined)
        if floor is None or selection.anchor[2] <= floor.height + floor.clearance:
            return None
        added = mask[pixels] & ~selection.mask[pixels]
        if np.count_nonzero(added & (points[:, 2] > floor.height + floor.clearance)) < 12:
            return None
        return TargetSelection(selection.anchor, combined, floor)

    def reduce_selection(self, frame, selection, position):
        height, width = frame.depth.shape
        bounds = (np.asarray(position).reshape(-1, 2) * [width, height]).astype(int)
        bounds = np.clip(bounds, 0, [width - 1, height - 1])
        mask = selection.mask
        pixels, points = self.project(frame)
        if len(bounds) == 2:
            (left, top), (right, bottom) = bounds
            remaining = mask.copy()
            remaining[top:bottom + 1, left:right + 1] = False
        else:
            column, row = bounds[0]
            if not mask[row, column]:
                return None
            candidates, scores = self.foreground.masks_for_point(frame, [column, row])
            anchor_distance = np.linalg.norm(points - selection.anchor, axis=1)
            anchor_pixel = tuple(axis[np.argmin(anchor_distance)] for axis in pixels)
            removals = [part for part, _ in sorted(zip(candidates, scores), key=lambda entry: -entry[1])
                        if part[row, column] and not part[anchor_pixel]
                        and np.count_nonzero(mask & part) <= mask.sum() * .65]
            if not removals:
                return None
            remaining = mask & ~removals[0]
        if np.array_equal(remaining, mask):
            return None
        inside = remaining[pixels]
        if np.count_nonzero(inside) < MIN_PIXELS:
            return None
        floor = estimate_support(points, pixels, remaining) or selection.floor
        keep = inside & (points[:, 2] > floor.height + floor.clearance)
        if np.count_nonzero(keep) < MIN_PIXELS:
            return None
        nearby = points[keep]
        nearest = np.argmin(np.linalg.norm(nearby - selection.anchor, axis=1))
        return TargetSelection(nearby[nearest], remaining, floor)

    def add(self, frame, selection=None):
        pose = frame.camera_to_world
        if self.last_pose is not None:
            moved = np.linalg.norm(pose[:3, 3] - self.last_pose[:3, 3])
            looking = pose[:3, 2] @ self.last_pose[:3, 2]
            if moved < .014 and looking > .997:
                return False
        indices, points = self.project(frame)
        if len(points) < MIN_PIXELS:
            self.status = '有效深度不足，请拉开一些距离并对准货物'
            return False
        target, floor = self.target, self.floor
        support = None
        if selection is not None:
            target, floor = selection.anchor, selection.floor.height
            support = selection.floor
            self.clearance = support.clearance
        elif target is None:
            height, width = frame.depth.shape
            central = (np.abs(indices[0] - height // 2) <= 5) & (np.abs(indices[1] - width // 2) <= 5)
            if central.sum() < 12:
                self.status = '画面中心的深度不足，请对准货物表面'
                return False
            target = np.median(points[central], axis=0)
            floor = self.find_floor(points, target)
            if floor is None:
                self.status = '正在寻找桌面，请让货物四周的桌面进入画面'
                return False

        relative = points - target
        region = np.linalg.norm(relative[:, :2], axis=1) < self.capture_width / 2
        region &= (points[:, 2] > floor + self.clearance) & (relative[:, 2] < self.capture_width * .55)
        if self.foreground is not None:
            if selection is not None:
                mask = selection.mask
            else:
                match = None
                if self.support is not None:
                    distance, _ = self.support.query(points, distance_upper_bound=.026)
                    match = region & np.isfinite(distance)
                mask = self.foreground.select(frame, target, indices, region, match)
            if mask is None:
                self.status = '当前画面没有可靠的目标轮廓，已跳过这帧'
                return False
            region &= mask[indices]
            if selection is None:
                support = estimate_support(points, indices, mask)
                if support is not None and abs(support.height - floor) > .018:
                    if not self.refine_pose:
                        self.status = '当前视角的桌面高度与已确认的基准不符，已跳过这帧'
                        return False
                    support = None
        core_height = np.clip((target[2] - floor) * .30, self.clearance, .040)
        core = points[:, 2] > floor + core_height
        candidate = np.flatnonzero(region & core)
        if len(candidate) < MIN_PIXELS:
            self.status = '当前视角缺少目标深度，已跳过这帧'
            return False
        component = self.target_component(points[candidate], target)
        if component is None:
            self.status = '当前视角未匹配到目标，已跳过这帧'
            return False

        core_indices = candidate[component]
        base_indices = np.flatnonzero(region & ~core)
        footprint = cKDTree(points[core_indices, :2])
        base_distance, _ = footprint.query(points[base_indices, :2], distance_upper_bound=.012)
        if self.foreground is not None:
            # The segmentation already bounds the target. Preserve feet and
            # flared rims that sit outside the higher part's XY projection.
            anchor_tree = cKDTree(points[core_indices])
            linked = anchor_tree.query(points[base_indices], distance_upper_bound=.024)[0]
            base_distance = np.minimum(base_distance, linked)
        selected = np.concatenate((core_indices, base_indices[np.isfinite(base_distance)]))
        if self.depth_filter:
            selected = self.filter_depth_edges(frame, indices, selected)
            if len(selected) < MIN_PIXELS:
                self.status = '当前视角的深度边缘噪声过多，已跳过这帧'
                return False
        pixels = tuple(axis[selected] for axis in indices)
        depth = np.zeros(frame.depth.shape, dtype=np.uint16)
        depth[pixels] = np.rint(frame.depth[pixels] * 1000).astype(np.uint16)
        corrected_pose = pose
        current_points = points[selected]
        registration_points = points[core_indices]
        reference = self.registration_tree
        if self.refine_pose and self.registration_reference is not None:
            corrected_pose = self.refine_camera_pose(registration_points, pose)
            if corrected_pose is None:
                self.status = '当前视角与目标表面的重叠不足，已跳过这帧'
                return False
            optical_points = (current_points - pose[:3, 3]) @ pose[:3, :3]
            current_points = optical_points @ corrected_pose[:3, :3].T + corrected_pose[:3, 3]
        integrated = self.integrate(frame, depth, corrected_pose)
        if not self.loop_closure and not integrated:
            self.status = '目标深度无法融合，已跳过这帧'
            return False

        self.target, self.floor = target, floor
        if support is not None:
            self.support_heights.append(support.height)
        self.update_support(current_points[core[selected]])
        if not self.loop_closure:
            observed = current_points if self.observed is None else np.concatenate((self.observed.data, current_points))
            voxels = np.floor(observed / (self.voxel_size / 2)).astype(int)
            _, distinct = np.unique(voxels, axis=0, return_index=True)
            self.observed = cKDTree(observed[distinct])
        self.last_mask = depth > 0
        if self.foreground is not None:
            self.last_foreground_mask = mask
        self.last_fused_pose = corrected_pose
        interior = None
        if self.foreground is not None and self.depth_filter:
            holes = ndimage.binary_fill_holes(mask) & ~mask
            interior = ndimage.binary_erosion(holes, iterations=1)
            if not interior.any():
                interior = None
        if self.loop_closure:
            self.prepared_views.append(PreparedView(
                replace(frame, camera_rgb=None, texture_jpeg=None), depth, corrected_pose,
                points[selected], interior, registration_points, reference, integrated,
            ))
        elif self.foreground is not None:
            self.observations.append((corrected_pose, frame.intrinsics, frame.depth, self.last_mask))
            self.camera_preview = np.where(depth[:, :, None] > 0, frame.rgb, frame.rgb // 4)
            if interior is not None:
                self.silhouettes.append((corrected_pose, frame.intrinsics, frame.depth, interior))
        self.last_pose = pose
        if self.refine_pose:
            if self.loop_closure:
                registered_core = self.move_points(registration_points, pose, corrected_pose)
                self.update_registration_reference(registered_core)
            else:
                self.update_registration_reference(current_points)
            if self.initial_reference is None:
                self.initial_reference = self.registration_tree
                self.initial_pose = pose
        self.views += 1
        direction = pose[:3, 3] - target
        angle = atan2(direction[1], direction[0])
        self.sectors.add(int((angle % (2 * pi)) / (pi / 6)) % 12)
        self.overhead |= direction[2] > np.linalg.norm(direction[:2])
        action = '已融合' if integrated else '通过配准'
        self.status = f'{self.views} 帧{action} · {len(self.sectors)}/12 个环绕方位'
        if self.overhead:
            self.status += ' · 已扫斜上方'
        return True

    @staticmethod
    def move_points(points, source_pose, target_pose):
        optical = (points - source_pose[:3, 3]) @ source_pose[:3, :3]
        return optical @ target_pose[:3, :3].T + target_pose[:3, 3]

    @staticmethod
    def alignment_score(distances):
        return np.mean(distances <= .012), np.sqrt(np.mean(np.minimum(distances, .012)**2))

    @staticmethod
    def alignment_passes(overlap, error):
        return overlap >= .40 and error <= .009

    def fuse_prepared(self, cancelled, *, loop_progress=None):
        if not self.loop_closure:
            raise RuntimeError('当前扫描没有待融合的位姿。')
        self.close_prepared_loop(cancelled, loop_progress)
        if self.loop_updates:
            self.volume = tsdf_volume(self.voxel_size, self.volume.hashmap().device)
        self.observations.clear()
        self.silhouettes.clear()
        self.views = 0
        self.sectors.clear()
        observed = []
        for view in self.prepared_views:
            if cancelled.is_set():
                return
            frame, pose = view.frame, view.pose
            integrated = self.integrate(frame, view.depth, pose) if self.loop_updates else view.integrated
            if not integrated:
                yield None
                continue
            observed.append(self.move_points(view.surface, frame.camera_to_world, pose))
            mask = view.depth > 0
            self.observations.append((pose, frame.intrinsics, frame.depth, mask))
            if view.holes is not None:
                self.silhouettes.append((pose, frame.intrinsics, frame.depth, view.holes))
            self.views += 1
            relative = pose[:3, 3] - self.target
            self.sectors.add(int((atan2(relative[1], relative[0]) % (2 * pi)) / (pi / 6)) % 12)
            yield mask, pose
        if observed:
            points = np.concatenate(observed)
            cells = np.floor(points / (self.voxel_size / 2)).astype(int)
            _, unique = np.unique(cells, axis=0, return_index=True)
            self.observed = cKDTree(points[unique])
        self.prepared_views.clear()

    def close_prepared_loop(self, cancelled, progress=None):
        if len(self.prepared_views) < 8:
            return
        initial_pose, initial_tree = self.initial_pose, self.initial_reference
        candidates = range(len(self.prepared_views) - 1, len(self.prepared_views) * 3 // 4 - 1, -1)
        for checked, index in enumerate(candidates, 1):
            if cancelled.is_set():
                return
            if progress is not None:
                progress(checked / len(candidates) * .5)
            view = self.prepared_views[index]
            original = view.frame.camera_to_world
            if np.linalg.norm(original[:3, 3] - initial_pose[:3, 3]) > .18:
                continue
            if original[:3, 2] @ initial_pose[:3, 2] < np.cos(np.deg2rad(45)):
                continue
            points = view.registration_points
            current = self.move_points(points, original, view.pose)
            overlap, error = self.alignment_score(initial_tree.query(current)[0])
            if overlap < .55:
                continue
            updated = self.refine_camera_pose(points, original, reference_tree=initial_tree)
            if updated is None:
                continue
            proposed = self.move_points(points, original, updated)
            overlap, updated_error = self.alignment_score(initial_tree.query(proposed)[0])
            if overlap < .55 or updated_error > error - .0003:
                continue
            correction = updated @ np.linalg.inv(view.pose)
            rotation = Rotation.from_matrix(correction[:3, :3]).as_rotvec()
            for step, intermediate in enumerate(self.prepared_views[1:index], 1):
                if cancelled.is_set():
                    return
                if progress is not None:
                    progress(.5 + .5 * step / index)
                fraction = step / index
                pose = intermediate.pose
                proposed_pose = pose.copy()
                proposed_pose[:3, :3] = Rotation.from_rotvec(rotation * fraction).as_matrix() @ pose[:3, :3]
                proposed_pose[:3, 3] += fraction * (
                    correction[:3, :3] @ pose[:3, 3] + correction[:3, 3] - pose[:3, 3]
                )
                raw = intermediate.frame.camera_to_world
                if not self.within_pose_limits(raw, proposed_pose):
                    continue
                source = intermediate.registration_points
                tree = intermediate.reference
                before = self.move_points(source, raw, pose)
                after = self.move_points(source, raw, proposed_pose)
                _, error_before = self.alignment_score(tree.query(before)[0])
                coverage, error_after = self.alignment_score(tree.query(after)[0])
                if self.alignment_passes(coverage, error_after) and error_after <= error_before + .00015:
                    intermediate.pose = proposed_pose
                    self.loop_updates += 1
            view.pose = updated
            self.loop_updates += 1
            return

    @staticmethod
    def within_pose_limits(original, pose):
        translation = np.linalg.norm(pose[:3, 3] - original[:3, 3])
        rotation = Rotation.from_matrix(pose[:3, :3] @ original[:3, :3].T).magnitude()
        return translation <= .004 + 1e-9 and rotation <= np.deg2rad(3) + 1e-9

    def find_floor(self, points, target):
        relative = points - target
        nearby = (np.linalg.norm(relative[:, :2], axis=1) < self.capture_width * .7)
        lower = points[nearby & (relative[:, 2] < -.022)]
        if len(lower) < 140:
            return None
        step = .006
        bins = np.rint(lower[:, 2] / step).astype(int)
        values, counts = np.unique(bins, return_counts=True)
        for index in np.argsort(counts)[::-1][:6]:
            nominal = values[index] * step
            plane = lower[np.abs(lower[:, 2] - nominal) < .008]
            if len(plane) < 140:
                continue
            span = np.ptp(plane[:, :2], axis=0)
            if span.min() >= self.capture_width * .38:
                return float(np.median(plane[:, 2]))
        return None

    def target_component(self, points, target):
        indices = np.floor((points - points.min(axis=0)) / MASK_VOXEL).astype(int)
        grid = np.zeros(tuple(indices.max(axis=0) + 1), dtype=bool)
        grid[tuple(indices.T)] = True
        labels, _ = ndimage.label(grid, NEIGHBORS)
        groups = labels[tuple(indices.T)]
        sizes = np.bincount(groups)
        substantial = sizes[groups] >= MIN_PIXELS
        if self.support is None:
            distances = np.linalg.norm(points - target, axis=1)
            eligible = np.where(substantial, distances, np.inf)
            closest = np.argmin(eligible)
            return groups == groups[closest] if eligible[closest] <= .025 else None

        distances, _ = self.support.query(points, distance_upper_bound=.031)
        overlap = np.bincount(groups[np.isfinite(distances) & substantial], minlength=len(sizes))
        scores = overlap / np.sqrt(np.maximum(sizes, 1))
        scores[overlap < max(35, MIN_PIXELS // 2)] = 0
        scores[overlap < sizes * .30] = 0
        best = np.argmax(scores)
        return groups == best if scores[best] else None

    def update_support(self, points):
        merged = np.concatenate((self.support_points, points))
        voxels = np.floor(merged / MASK_VOXEL).astype(int)
        _, unique = np.unique(voxels, axis=0, return_index=True)
        self.support_points = merged[unique]
        self.support = cKDTree(self.support_points)

    def filter_depth_edges(self, frame, indices, selected):
        selected_pixels = np.zeros(frame.depth.shape, dtype=bool)
        selected_pixels[indices[0][selected], indices[1][selected]] = True
        dense_depth = np.where(selected_pixels, frame.depth, np.nan)
        padded = np.pad(dense_depth, 1, constant_values=np.nan)
        selected_rows, selected_columns = indices[0][selected], indices[1][selected]
        neighborhoods = np.stack([
            padded[selected_rows + row, selected_columns + column]
            for row in range(3) for column in range(3)
        ])
        neighbor_count = np.sum(np.isfinite(neighborhoods), axis=0)
        median_depth = np.nanmedian(neighborhoods, axis=0)
        values = frame.depth[selected_rows, selected_columns]
        disagreement = np.abs(values - median_depth)
        isolated = neighbor_count < 2
        inconsistent = (disagreement > .018) & (neighbor_count >= 6)
        return selected[~(isolated | inconsistent)]

    def refine_camera_pose(self, points, pose, *, reference_tree=None):
        sampled = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points)).voxel_down_sample(.004)
        current = np.asarray(sampled.points)
        if len(current) < 45 or len(self.registration_reference.points) < 45:
            return None if self.loop_closure else pose

        tree = reference_tree if reference_tree is not None else self.registration_tree
        # A return to the starting view provides an independent reference
        # against accumulated alignment drift.
        if not self.loop_closure and self.views >= 8 and self.initial_pose is not None:
            nearby = np.linalg.norm(pose[:3, 3] - self.initial_pose[:3, 3]) < .045
            same_view = pose[:3, 2] @ self.initial_pose[:3, 2] > .987
            if nearby and same_view:
                distances, _ = self.initial_reference.query(current)
                if np.mean(distances <= .012) >= .55:
                    tree = self.initial_reference
        reference = tree.data
        baseline, _ = tree.query(current)
        within = baseline <= .012
        baseline_overlap, initial_rmse = self.alignment_score(baseline)
        fallback = pose if not self.loop_closure or self.alignment_passes(baseline_overlap, initial_rmse) else None
        if np.mean(within) < .30:
            return None
        pivot = np.median(current[within], axis=0)
        centered = current - pivot
        radius = max(np.median(np.linalg.norm(centered[within], axis=1)), .025)
        angle = np.zeros(3)
        shift = np.zeros(3)
        # Restrict ICP to small corrections around the observed object. A rounded
        # surface can otherwise match another side with a large spurious rotation.
        for _ in range(5):
            rotated = Rotation.from_rotvec(angle).apply(centered)
            transformed = rotated + pivot + shift
            distance, nearest = tree.query(transformed)
            keep = distance <= .010
            if keep.sum() < 35:
                break
            points = rotated[keep]
            rotations = np.cross(np.eye(3)[None, :, :], points[:, None, :]).transpose(0, 2, 1) / radius
            translations = np.broadcast_to(np.eye(3), rotations.shape)
            jacobian = np.concatenate((rotations, translations), axis=2).reshape(-1, 6)
            residual = (reference[nearest[keep]] - transformed[keep]).ravel()
            weights = np.repeat(np.minimum(1., .004 / np.maximum(distance[keep], 1e-6)), 3)
            weighted = jacobian.T * weights
            regularization = np.diag([.45, .45, .45, .08, .08, .08]) * keep.sum()
            prior = np.r_[angle * radius, shift]
            delta = np.linalg.solve(weighted @ jacobian + regularization, weighted @ residual - regularization @ prior)
            angle += delta[:3] / radius
            shift += delta[3:]
            angle *= min(1., np.deg2rad(2) / max(np.linalg.norm(angle), 1e-8))
            shift *= min(1., .003 / max(np.linalg.norm(shift), 1e-8))
        rotation = Rotation.from_rotvec(angle).as_matrix()
        refined, _ = tree.query(centered @ rotation.T + pivot + shift)
        refined_overlap, refined_rmse = self.alignment_score(refined)
        if refined_overlap < baseline_overlap or refined_rmse > initial_rmse - .0003:
            return fallback
        correction = np.eye(4)
        correction[:3, :3] = rotation
        correction[:3, 3] = pivot + shift - rotation @ pivot
        candidate = correction @ pose
        if self.loop_closure and (
            not self.within_pose_limits(pose, candidate) or not self.alignment_passes(refined_overlap, refined_rmse)
        ):
            return fallback
        self.pose_changes.append((initial_rmse, refined_rmse))
        return candidate

    def update_registration_reference(self, points):
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points)).voxel_down_sample(.004)
        if self.registration_reference is None:
            self.registration_reference = cloud
        else:
            self.registration_reference = (
                self.registration_reference + cloud
            ).voxel_down_sample(.004)
        if len(self.registration_reference.points) > 30000:
            step = int(np.ceil(len(self.registration_reference.points) / 30000))
            self.registration_reference = self.registration_reference.uniform_down_sample(step)
        self.registration_tree = cKDTree(np.asarray(self.registration_reference.points))

    def integrate(self, frame, masked_depth, camera_to_world):
        device = self.volume.hashmap().device
        fx, fy, cx, cy = frame.intrinsics
        intrinsic = o3d.core.Tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], o3d.core.float64)
        extrinsic = o3d.core.Tensor(np.linalg.inv(camera_to_world), o3d.core.float64)
        depth = o3d.t.geometry.Image(o3d.core.Tensor.from_numpy(masked_depth).to(device))
        color = o3d.t.geometry.Image(o3d.core.Tensor.from_numpy(np.ascontiguousarray(frame.rgb)).to(device))
        blocks = self.volume.compute_unique_block_coordinates(depth, intrinsic, extrinsic, 1000., MAX_DEPTH, 4.)
        if not blocks.shape[0]:
            return False
        self.volume.integrate(blocks, depth, color, intrinsic, extrinsic, 1000., MAX_DEPTH, 4.)
        return True

    def surface(self, weight):
        cloud = self.volume.extract_point_cloud(weight_threshold=weight).cpu().to_legacy()
        points = np.asarray(cloud.points)
        if not len(points):
            return cloud
        nearby, _ = self.observed.query(points, distance_upper_bound=.0075)
        keep = (points[:, 2] > self.floor + min(.008, self.clearance)) & np.isfinite(nearby)
        if self.observations:
            valid = np.flatnonzero(keep)
            confirmed = self.consistent_surface(points[valid], minimum=self.minimum_views if weight else 1)
            keep[valid] = confirmed
        if self.silhouettes:
            valid = np.flatnonzero(keep)
            keep[valid] = self.preserve_silhouette(points[valid])
        return cloud.select_by_index(np.flatnonzero(keep))

    def preserve_silhouette(self, points):
        directions = np.zeros(len(points), dtype=np.uint16)
        for pose, intrinsics, depth, background in self.silhouettes:
            optical = (points - pose[:3, 3]) @ pose[:3, :3]
            front = np.flatnonzero(optical[:, 2] > .12)
            xyz = optical[front]
            fx, fy, cx, cy = intrinsics
            cols = np.rint(fx * xyz[:, 0] / xyz[:, 2] + cx).astype(int)
            rows = np.rint(fy * xyz[:, 1] / xyz[:, 2] + cy).astype(int)
            height, width = depth.shape
            inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
            candidates, rows, cols = front[inside], rows[inside], cols[inside]
            measured = depth[rows, cols]
            visible_background = background[rows, cols] & np.isfinite(measured)
            visible_background &= measured - optical[candidates, 2] > .010
            relative = pose[:3, 3] - self.target
            sector = int((atan2(relative[1], relative[0]) % (2 * pi)) / (pi / 6)) % 12
            directions[candidates[visible_background]] |= 1 << sector
        return (directions & (directions - 1)) == 0

    def consistent_surface(self, points, minimum):
        supporting = np.zeros(len(points), dtype=int)
        contradicting = np.zeros(len(points), dtype=int)
        for pose, intrinsics, depth, mask in self.observations:
            optical = (points - pose[:3, 3]) @ pose[:3, :3]
            positive = np.flatnonzero(optical[:, 2] > .12)
            fx, fy, cx, cy = intrinsics
            xyz = optical[positive]
            cols = np.rint(fx * xyz[:, 0] / xyz[:, 2] + cx).astype(int)
            rows = np.rint(fy * xyz[:, 1] / xyz[:, 2] + cy).astype(int)
            height, width = depth.shape
            inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
            indices, rows, cols = positive[inside], rows[inside], cols[inside]
            measured = depth[rows, cols]
            residual = optical[indices, 2] - measured
            valid = np.isfinite(measured) & (measured > .12) & (measured < MAX_DEPTH)
            good = valid & mask[rows, cols] & (np.abs(residual) <= .022)
            supporting[indices[good]] += 1
            # A mask miss at matching depth is inconclusive. A ray only
            # contradicts the surface when it measured farther through it.
            farther = valid & (residual < -.022)
            if farther.any():
                usable = np.where(np.isfinite(depth) & (depth > .12) & (depth < MAX_DEPTH), depth, 0)
                nearest = ndimage.minimum_filter(usable, size=3, mode='constant')
                clear = nearest[rows[farther], cols[farther]] - optical[indices[farther], 2] > .022
                contradicting[indices[farther][clear]] += 1
        return (supporting >= minimum) & (supporting * 2 >= contradicting)

    def preview_mesh(self):
        if self.volume.hashmap().size() == 0:
            return None
        weight = 1. if self.views >= 4 and self.minimum_views > 1 else 0.
        mesh = self.volume.extract_triangle_mesh(weight_threshold=weight).cpu().to_legacy()
        if weight and len(mesh.triangles) < 24:
            mesh = self.volume.extract_triangle_mesh(weight_threshold=0.).cpu().to_legacy()
        if not mesh.has_triangles():
            return None
        pitch = max(.008, 2 * self.voxel_size)
        mesh = mesh.simplify_vertex_clustering(voxel_size=pitch)
        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.triangles)
        if self.floor is not None:
            floor = float(np.median(self.support_heights)) if self.support_heights else self.floor
            above_floor = vertices[:, 2] > floor + min(.008, self.clearance)
            if self.support is not None:
                # Ignore isolated or extended surfaces away from the tracked object.
                distance, _ = self.support.query(vertices, distance_upper_bound=max(.028, 3 * pitch))
                above_floor &= np.isfinite(distance)
            mesh.remove_triangles_by_mask(~above_floor[faces].all(axis=1))
        mesh = remove_preview_fragments(mesh, pitch)
        if mesh.has_triangles():
            return np.asarray(mesh.vertices).copy(), np.asarray(mesh.triangles).copy()

    def finish(self):
        if self.views < 3 or len(self.sectors) < 2:
            raise ValueError('至少从两个方向采集到目标表面后才能完成重建。')
        cloud = self.surface(self.minimum_views - 1)
        if len(cloud.points) < 80:
            raise ValueError('多视角重叠的表面太少。请放慢移动速度，让相邻视角看到同一部分。')
        radius = max(.014, 2.5 * self.voxel_size)
        clean, _ = cloud.remove_radius_outlier(nb_points=4, radius=radius)
        clean = clean.select_by_index(body_indices(np.asarray(clean.points), radius).tolist())
        if len(clean.points) < 80:
            raise ValueError('重建结果过于稀疏，请增加有效视角。')
        floor = self.floor
        if self.foreground is not None:
            if len(self.support_heights) < 2:
                raise ValueError('桌面基准需要另一个有效视角复核。请补拍物体底部和周围桌面。')
            floor = float(np.median(self.support_heights))
        cloud, heights, self.last_transform = build_item_geometry(clean, floor)
        return cloud, heights


def align_outline(points):
    try:
        rim = points[ConvexHull(points[:, :2]).vertices, :2]
    except QhullError as error:
        raise ValueError('扫描未覆盖完整的货物轮廓') from error
    edges = np.roll(rim, -1, axis=0) - rim
    angles = np.unique(np.round(np.mod(np.arctan2(edges[:, 1], edges[:, 0]), pi / 2), 4))
    best_area = float('inf')
    best_matrix = np.eye(2)
    for angle in angles:
        cosine, sine = np.cos(angle), np.sin(angle)
        matrix = np.array([[cosine, -sine], [sine, cosine]])
        area = np.prod(np.ptp(rim @ matrix, axis=0))
        if area < best_area:
            best_area, best_matrix = area, matrix
    return best_matrix


def build_item_geometry(cloud, floor):
    points = np.asarray(cloud.points).copy()
    rotation = align_outline(points)
    points[:, :2] = points[:, :2] @ rotation
    offset = points[:, :2].min(axis=0)
    points[:, :2] -= offset
    points[:, 2] -= floor
    shape = np.maximum(1, np.ceil((points[:, :2].max(axis=0) - 1e-6) / GRID).astype(int))
    xy = np.clip((points[:, :2] / GRID).astype(int), 0, shape - 1)
    height = np.maximum(1, np.ceil((points[:, 2] - .0005) / GRID).astype(np.int16))
    heights = np.zeros(shape, dtype=np.int16)
    np.maximum.at(heights, (xy[:, 0], xy[:, 1]), height)
    footprint = heights > 0
    padded = np.pad(footprint, 1)
    closed = ndimage.binary_closing(padded, iterations=1)[1:-1, 1:-1] | footprint
    filled = ndimage.binary_fill_holes(closed)
    regions, count = ndimage.label(filled, structure=np.ones((3, 3)))
    if not count:
        raise ValueError('未生成可用的货物占用网格')
    component = np.argmax(np.bincount(regions.ravel())[1:]) + 1
    outline = regions == component
    nearest = ndimage.distance_transform_edt(~footprint, return_distances=False, return_indices=True)
    heights = np.where(outline, heights[tuple(nearest)], 0).astype(np.int16)
    chosen = outline[xy[:, 0], xy[:, 1]]
    bounds = np.argwhere(outline)
    low, high = bounds.min(axis=0), bounds.max(axis=0) + 1
    points[:, :2] -= low * GRID
    transform = ModelTransform(rotation, offset + low * GRID, floor)
    return point_cloud(points[chosen], np.asarray(cloud.colors)[chosen]), heights[low[0]:high[0], low[1]:high[1]], transform
