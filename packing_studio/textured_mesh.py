from math import ceil, sqrt
from dataclasses import replace

import cv2
import numpy as np
from scipy.ndimage import binary_dilation

from .frames import Frame


MAX_TEXTURE_VIEWS = 16
TILE_SIZE = 768
TILE_PADDING = 2


def project_points(points, frame):
    pose = frame.camera_to_world
    optical = (points - pose[:3, 3]) @ pose[:3, :3]
    fx, fy, cx, cy = frame.intrinsics
    z = np.maximum(optical[:, 2], .01)
    return np.column_stack((fx * optical[:, 0] / z + cx, fy * optical[:, 1] / z + cy)), optical[:, 2]


def write_textured_mesh(folder, mesh, transform, cloud, views, cancelled, *, stem='model', progress=None):
    vertices_local = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    vertices = transform.inverse(vertices_local)
    count = min(MAX_TEXTURE_VIEWS, len(views))
    selections = np.linspace(0, len(views) - 1, count, dtype=int)
    fallback = count
    centers = vertices[triangles].mean(axis=1)
    first, second, third = vertices[triangles].transpose(1, 0, 2)
    normals = np.cross(second - first, third - first)
    normal_length = np.maximum(np.linalg.norm(normals, axis=1), 1e-10)
    normals /= normal_length[:, None]
    winner = np.full(len(triangles), -1, dtype=int)
    confidence = np.zeros(len(triangles))
    coordinates = np.zeros((len(triangles), 3, 2))
    columns = ceil(sqrt(count + 1))
    rows = ceil((count + 1) / columns)
    atlas = np.zeros((rows * TILE_SIZE, columns * TILE_SIZE, 3), dtype=np.uint8)

    for tile, selection in enumerate(selections):
        if cancelled():
            return
        if progress is not None:
            progress(tile, count + 1)
        frame_path, mask, *pose = views[selection]
        frame = Frame.load(frame_path)
        if pose:
            frame = replace(frame, camera_to_world=pose[0])
        image = frame.texture_rgb()
        height, width = frame.depth.shape
        tile_x, tile_y = tile % columns * TILE_SIZE, tile // columns * TILE_SIZE
        texture_size = TILE_SIZE - 2 * TILE_PADDING
        resized = cv2.resize(image, (texture_size, texture_size), interpolation=cv2.INTER_LINEAR)
        atlas[tile_y:tile_y + TILE_SIZE, tile_x:tile_x + TILE_SIZE] = cv2.copyMakeBorder(
            resized, TILE_PADDING, TILE_PADDING, TILE_PADDING, TILE_PADDING, cv2.BORDER_REPLICATE,
        )
        pixels, z = project_points(vertices, frame)
        pixels_center, z_center = project_points(centers, frame)
        image_bounds = (pixels >= 0).all(axis=1) & (pixels < [width, height]).all(axis=1) & (z > .12)
        candidates = np.flatnonzero(image_bounds[triangles].all(axis=1))
        if not len(candidates):
            continue
        sample_x, sample_y = np.clip(np.rint(pixels_center[candidates]).astype(int), 0, [width - 1, height - 1]).T
        error = np.abs(frame.depth[sample_y, sample_x] - z_center[candidates])
        in_mask = binary_dilation(mask, iterations=1)[sample_y, sample_x]
        direction = frame.camera_to_world[:3, 3] - centers[candidates]
        distance_to_camera = np.linalg.norm(direction, axis=1)
        facing = np.sum(normals[candidates] * direction, axis=1) / np.maximum(distance_to_camera, .01)
        if stem == 'observed':
            facing = abs(facing)
        score = np.maximum(facing, 0.) * np.clip(1 - error / .018, 0, 1)
        good = in_mask & (score > confidence[candidates])
        chosen = candidates[good]
        confidence[chosen] = score[good]
        winner[chosen] = tile
        texture_pixels = (pixels[triangles[chosen]] + .5) / [width, height] * texture_size
        texture_pixels += [tile_x + TILE_PADDING, tile_y + TILE_PADDING]
        coordinates[chosen] = texture_pixels / [atlas.shape[1], atlas.shape[0]]
        coordinates[chosen, :, 1] = 1. - coordinates[chosen, :, 1]

    missing = winner < 0
    x, y = fallback % columns * TILE_SIZE, fallback // columns * TILE_SIZE
    color = np.median(np.asarray(cloud.colors), axis=0)
    atlas[y:y + TILE_SIZE, x:x + TILE_SIZE] = np.rint(np.clip(color, 0, 1) * 255).astype(np.uint8)
    winner[missing] = fallback
    coordinates[missing] = [(x + TILE_SIZE / 2) / atlas.shape[1], 1 - (y + TILE_SIZE / 2) / atlas.shape[0]]

    pairs = np.column_stack((triangles.ravel(), np.repeat(winner, 3)))
    _, unique, uv_indices = np.unique(pairs, return_index=True, return_inverse=True, axis=0)
    uvs = coordinates.reshape(-1, 2)[unique]
    uv_indices = uv_indices.reshape(-1, 3)

    if cancelled():
        return
    if progress is not None:
        progress(count, count + 1)
    texture_path = folder / ('texture.png' if stem == 'model' else f'{stem}.png')
    encoded, buffer = cv2.imencode('.png', cv2.cvtColor(atlas, cv2.COLOR_RGB2BGR))
    if not encoded:
        raise OSError('写入模型贴图失败')
    texture_path.write_bytes(buffer.tobytes())
    (folder / f'{stem}.mtl').write_text(f'newmtl ScanTexture\nKd 1 1 1\nmap_Kd {texture_path.name}\n', encoding='ascii')
    with (folder / f'{stem}.obj').open('w', encoding='ascii') as model:
        model.write(f'mtllib {stem}.mtl\nusemtl ScanTexture\n')
        np.savetxt(model, vertices_local, fmt='v %.9f %.9f %.9f')
        np.savetxt(model, uvs, fmt='vt %.7f %.7f')
        corners = np.stack((triangles + 1, uv_indices + 1), axis=2).reshape(-1, 6)
        np.savetxt(model, corners, fmt='f %d/%d %d/%d %d/%d')
    return len(triangles)
