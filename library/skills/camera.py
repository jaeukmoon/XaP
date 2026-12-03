"""Pixel measurements derived from the current head RGB image."""

import numpy as np


def estimate_xy(pixels, positions, target):
    """Local planar approximation using three observed gripper pixels and measured arm poses."""
    uv = np.asarray(pixels, dtype=float)
    xy = np.asarray(positions, dtype=float)[:, :2]
    basis = (uv[1:] - uv[0]).T
    if np.linalg.svd(basis, compute_uv=False)[-1] < 3 or np.linalg.cond(basis) > 12:
        return None
    weights = np.linalg.solve(basis, np.asarray(target) - uv[0])
    return xy[0] + weights @ (xy[1:] - xy[0])
