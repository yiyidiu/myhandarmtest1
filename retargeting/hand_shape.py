"""Isolate digit articulation from a moving rigid palm, before robot retargeting."""
import numpy as np

from retarget import unit


PALM = [0, 5, 9, 13, 17]
CHAINS = np.arange(1, 21).reshape(5, 4)  # all human fingers, thumb first


class PalmRegistration:
    """Register only the five palm anchors and retain the operator's C-frame bone lengths."""
    def __init__(self, reference):
        self.reference = reference.copy()
        self.palm = reference[PALM] - reference[PALM].mean(axis=0)
        self.lengths = np.linalg.norm(np.diff(reference[CHAINS], axis=1), axis=2)
        self.width = np.linalg.norm(reference[5]-reference[17])

    def register(self, points, anchors=None):
        """Fit the original palm anchors, then transfer the three bone directions."""
        roots = (points if anchors is None else anchors)[PALM]
        palm = roots - roots.mean(axis=0)
        u, s, vt = np.linalg.svd(palm.T @ self.palm)
        if s[1] < .012*s[0] or s[0] < 1e-6:
            raise ValueError("掌骨坐标退化，等待可用手形")
        u[:, -1] *= np.linalg.det(u @ vt)
        to_reference = u @ vt
        directions = unit(np.diff(points[CHAINS], axis=1)) @ to_reference
        candidate = self.reference.copy()
        candidate[CHAINS[:, 1:]] = (self.reference[CHAINS[:, :1]] +
                                     np.cumsum(self.lengths[..., None]*directions, axis=1))
        return candidate, to_reference
