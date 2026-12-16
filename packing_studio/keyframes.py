import numpy as np


def select_keyframes(paths, limit, anchor):
    if not limit or len(paths) <= limit:
        return paths

    poses = []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            poses.append(archive['camera_to_world'])
    poses = np.asarray(poses)
    positions = poses[:, :3, 3]
    relative = positions - (anchor if anchor is not None else np.median(positions, axis=0))
    distances = np.linalg.norm(relative, axis=1)
    directions = relative / np.maximum(distances[:, None], .01)
    radius = np.log(np.maximum(distances, .05) / max(float(np.median(distances)), .05))
    features = np.column_stack((directions, .45 * poses[:, :3, 2], .4 * radius))

    chosen = set(np.linspace(0, len(paths) - 1, limit * 2 // 3, dtype=int))
    nearest = np.full(len(paths), np.inf)
    for index in chosen:
        nearest = np.minimum(nearest, ((features - features[index]) ** 2).sum(axis=1))
    while len(chosen) < limit:
        nearest[list(chosen)] = -1.
        index = int(np.argmax(nearest))
        chosen.add(index)
        nearest = np.minimum(nearest, ((features - features[index]) ** 2).sum(axis=1))
    return [paths[index] for index in sorted(chosen)]
