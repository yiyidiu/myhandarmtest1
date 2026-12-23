"""Unchanged geometry helpers used by the shared continuous retargeter."""
import numpy as np
from scipy.spatial.transform import Rotation


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(n < 1e-7) or not np.isfinite(n).all():
        raise ValueError("degenerate hand geometry")
    return v / n


def coordinate(node, key):
    return np.array([float(x) for x in node.get(key, "0 0 0").split()])


def matrices(rotation):
    # ROS Noetic ships SciPy 1.3, in which as_matrix was named as_dcm.
    return rotation.as_matrix() if hasattr(rotation, "as_matrix") else rotation.as_dcm()


def direction_alignment(source, target):
    """Shortest proper rotation from each calibrated human segment to its robot segment."""
    result = []
    for a, b in zip(source.reshape(-1, 3), target.reshape(-1, 3)):
        axis = np.cross(a, b)
        sine = np.linalg.norm(axis)
        cosine = np.clip(a @ b, -1.0, 1.0)
        if sine > 1e-8:
            rotvec = axis * (np.arctan2(sine, cosine) / sine)
        elif cosine < 0:
            rotvec = np.pi * unit(np.cross(a, np.eye(3)[np.argmin(np.abs(a))]))
        else:
            rotvec = np.zeros(3)
        result.append(matrices(Rotation.from_rotvec(rotvec)))
    return np.array(result).reshape(source.shape[:-1] + (3, 3))


def palm_basis(reference):
    forward = unit(reference[9] - reference[0])
    side = reference[13] - reference[5]
    side = unit(side - (side @ forward) * forward)
    return np.column_stack((np.cross(side, forward), side, forward))
