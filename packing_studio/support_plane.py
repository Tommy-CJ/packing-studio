from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class SupportPlane:
    height: float
    clearance: float


def estimate_support(points, pixels, mask):
    inside = mask[pixels]
    object_points = points[inside]
    if len(object_points) < 80:
        return None
    low = np.percentile(object_points[:, 2], 8)
    distances = ndimage.distance_transform_edt(~mask)[pixels]
    near_outline = (distances >= 3) & (distances <= 30)
    context = points[near_outline & (points[:, 2] <= low + .013)]
    nearby = context[context[:, 2] >= low - .060]
    return fit_horizontal(nearby) or fit_horizontal(context)


def fit_horizontal(local):
    if len(local) < 90:
        return None
    step = .004
    bins = np.rint(local[:, 2] / step).astype(int)
    levels, counts = np.unique(bins, return_counts=True)
    for level in levels[np.argsort(counts)[-5:][::-1]]:
        inliers = local[np.abs(local[:, 2] - level * step) < .006]
        if len(inliers) < max(90, len(local) * .20):
            continue
        spread = np.ptp(np.percentile(inliers[:, :2], [5, 95], axis=0), axis=0)
        if np.min(spread) < .024:
            continue
        height = float(np.median(inliers[:, 2]))
        noise = np.median(np.abs(inliers[:, 2] - height))
        return SupportPlane(height, float(np.clip(2.5 * noise, .003, .007)))
    return None
