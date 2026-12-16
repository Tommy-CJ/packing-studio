import cv2
import numpy as np
from scipy.spatial import cKDTree

from .frames import depth_rays


class MaskedPreview:
    def __init__(self, selection, width):
        self.selection = selection
        self.width = width
        self.calibration = None
        self.rays = None

    def apparent_area(self, frame, mask):
        # Compare equal-sized objects across changes in distance and resolution.
        distance = np.linalg.norm(frame.camera_to_world[:3, 3] - self.selection.anchor)
        return np.count_nonzero(mask) * distance ** 2 / np.prod(frame.intrinsics[:2])

    @staticmethod
    def correction_mask(mask, used_depth):
        # Keep the original silhouette near depth accepted by reconstruction.
        # The small margin retains edges removed by depth filtering.
        nearby = cv2.dilate(used_depth.astype(np.uint8), np.ones((5, 5), np.uint8))
        return mask & (nearby != 0)

    def draw(self, frame, mask):
        depth = frame.depth
        key = depth.shape, tuple(frame.intrinsics)
        if self.calibration != key:
            self.calibration = key
            self.rays = depth_rays(*key)
        rows, cols = np.nonzero(mask & np.isfinite(depth) & (depth > .12) & (depth < 1.8))
        pose = frame.camera_to_world
        points = (self.rays[rows, cols] * depth[rows, cols, None]) @ pose[:3, :3].T + pose[:3, 3]
        relative = points - self.selection.anchor
        floor = self.selection.floor
        keep = ((relative[:, :2] ** 2).sum(axis=1) < (self.width / 2) ** 2)
        keep &= (points[:, 2] > floor.height + floor.clearance) & (relative[:, 2] < self.width * .55)
        masked = np.zeros_like(depth)
        masked[rows[keep], cols[keep]] = depth[rows[keep], cols[keep]]
        return draw_masked_mesh(frame, masked)


def draw_masked_mesh(frame, masked, *, sample_step=1):
    # Check the edge midpoints as well as the vertices of every 2-pixel
    # triangle, so a missing or background pixel breaks the mesh at a hole.
    height, width = masked.shape
    rows, cols = (height - 1) // 2, (width - 1) // 2
    y, x = np.indices((rows + 1, cols + 1)) * 2
    source = frame.camera_rgb if frame.camera_rgb is not None else frame.rgb
    pixels = np.stack((x, y), axis=-1).astype(np.int32)
    a, b, c, d = pixels[:-1, :-1], pixels[:-1, 1:], pixels[1:, :-1], pixels[1:, 1:]

    def samples(offsets):
        return [masked[dy:dy + 2 * rows:2, dx:dx + 2 * cols:2] for dy, dx in offsets]

    faces = []
    for vertices, offsets in (
        ((a, b, c), ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0))),
        ((b, d, c), ((0, 2), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2))),
    ):
        depths = samples(offsets)
        low, high = np.minimum.reduce(depths), np.maximum.reduce(depths)
        valid = (low > 0) & (high - low < .030)
        faces.append(np.stack([vertex[valid] for vertex in vertices], axis=1))
    triangles = np.concatenate(faces)
    if not len(triangles):
        return source, 0
    scale = np.array(source.shape[1::-1]) / frame.depth.shape[::-1]
    triangles = np.rint((triangles * sample_step + .5) * scale - .5).astype(np.int32)
    image = source.copy()
    cv2.polylines(image, list(triangles), True, (112, 233, 218), 1, cv2.LINE_AA)
    return cv2.addWeighted(image, .52, source, .48, 0.), len(triangles)


class LivePreview:
    def __init__(self, selection, width):
        self.anchor = selection.anchor
        self.floor = selection.floor
        self.width = width
        self.cell = .007
        self.points = np.empty((0, 3))
        self.tree = None
        self.ray_cache = {}
        self.overlay = None
        self.triangles = 0

    def add(self, frame, first_mask=None):
        key = frame.depth.shape, tuple(np.round(frame.intrinsics, 1))
        rays = self.ray_cache.get(key)
        if rays is None:
            rays = depth_rays(frame.depth.shape, frame.intrinsics)[::2, ::2]
            if len(self.ray_cache) >= 16:
                self.ray_cache.clear()
            self.ray_cache[key] = rays
        depth = frame.depth[::2, ::2]
        valid = np.isfinite(depth) & (depth > .12) & (depth < 1.8)
        if first_mask is not None:
            valid &= first_mask[::2, ::2]
        pixels = np.argwhere(valid)
        if len(pixels) < 25:
            return False
        rows, cols = pixels.T
        pose = frame.camera_to_world
        points = (rays[rows, cols] * depth[rows, cols, None]) @ pose[:3, :3].T + pose[:3, 3]
        relative = points - self.anchor
        keep = (
            ((relative[:, :2] ** 2).sum(axis=1) < (self.width / 2) ** 2)
            & (points[:, 2] > self.floor.height + self.floor.clearance)
            & (relative[:, 2] < self.width * .55)
        )
        candidates = np.flatnonzero(keep)
        if self.tree is not None and len(candidates):
            distances, _ = self.tree.query(points[candidates], distance_upper_bound=.026)
            candidates = candidates[np.isfinite(distances)]
        if len(candidates) < 25:
            return False
        rows, cols = rows[candidates], cols[candidates]
        chosen = points[candidates]
        merged = np.concatenate((self.points, chosen))
        indices = np.floor((merged - self.anchor) / self.cell).astype(np.int64) + 1024
        keys = (indices[:, 0] << 22) | (indices[:, 1] << 11) | indices[:, 2]
        _, unique = np.unique(keys, return_index=True)
        self.points = merged[unique]
        self.tree = cKDTree(self.points)
        # Connect neighbors in this depth image only. A depth jump or a
        # missing sample breaks the mesh at that edge.
        masked = np.zeros_like(depth)
        masked[rows, cols] = depth[rows, cols]
        self.overlay, self.triangles = draw_masked_mesh(frame, masked, sample_step=2)
        return True
