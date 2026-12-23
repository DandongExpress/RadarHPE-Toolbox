# From the Agile mmWave HPE repository (models/motion_filter.py, commit bb54c6f, Apache License 2.0, see LICENSE in this folder), without changes:
# https://github.com/DandongExpress/Agile-MmWave-Hpe
from __future__ import annotations

import numpy as np


def filter_step(pose, previous, gain, dead_zone_mm):
    """One step of a causal filter: follow the new pose, but ignore changes of a joint below the dead zone.

    y_t = y_(t-1) + gain * max(0, 1 - dead_zone / |d|) * d   with   d = x_t - y_(t-1),   joint by joint, in mm
    """
    if previous is None:
        return pose
    change = pose - previous
    distance = np.linalg.norm(change, axis=-1, keepdims=True)
    return previous + gain * np.maximum(0.0, 1.0 - dead_zone_mm / np.maximum(distance, 1e-6)) * change


def filter_recordings(poses, recording, frame, gain, dead_zone_mm):
    """Applies ``filter_step`` to every recording in time order. poses [N, joints, 3]."""
    out, previous = np.empty_like(poses), None
    order = np.lexsort((frame, recording))
    for k, i in enumerate(order):
        if k == 0 or recording[i] != recording[order[k - 1]]:
            previous = None
        out[i] = previous = filter_step(poses[i], previous, gain, dead_zone_mm)
    return out
