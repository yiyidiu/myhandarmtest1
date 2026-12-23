"""Geometric separations of the reconstructed distal finger surfaces."""
import ctypes

import numpy as np


class ManoSurfaceGaps:
    def __init__(self, library, faces, skinning_weights, distal_joints):
        # MANO labels are fixed in the neutral topology and do not depend on
        # which fingers are near each other in the current image.
        faces = np.asarray(faces, dtype=np.int32)
        weights = np.asarray(skinning_weights)
        if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or weights.ndim != 2
                or faces.min() < 0 or faces.max() >= len(weights)):
            raise ValueError("Invalid MANO face topology")
        self.vertex_count = len(weights)
        ownership = weights[faces].mean(axis=1).argmax(axis=1)
        patches = [faces[ownership == j] for j in distal_joints]
        if len(patches) not in (4, 5) or any(len(p) == 0 for p in patches):
            raise ValueError("Missing MANO distal phalanx surface")
        self.faces = np.concatenate(patches)
        self.offsets = np.cumsum([0] + [len(p) for p in patches], dtype=np.int32)
        self.lib = ctypes.CDLL(str(library))
        self.measure = self.lib.fr3_distal_patch_gaps
        array = np.ctypeslib.ndpointer
        self.measure.argtypes = [array(np.float64, ndim=3, flags="C_CONTIGUOUS"),
                                 ctypes.c_int, ctypes.c_int,
                                 array(np.int32, ndim=1, flags="C_CONTIGUOUS"),
                                 array(np.float64, ndim=1, flags="C_CONTIGUOUS")]
        self.measure.restype = ctypes.c_int

    def distances(self, vertices):
        vertices = np.asarray(vertices)
        if vertices.shape != (self.vertex_count, 3):
            raise ValueError("Invalid MANO vertex geometry")
        triangles = np.ascontiguousarray(vertices[self.faces], dtype=np.float64)
        digits = len(self.offsets) - 1
        gaps = np.empty(digits - 1)
        if (not np.isfinite(triangles).all() or
                not self.measure(triangles, len(triangles), digits, self.offsets, gaps)):
            raise ValueError("Invalid reconstructed distal surfaces")
        return gaps
