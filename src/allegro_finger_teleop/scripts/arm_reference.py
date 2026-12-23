"""URDF clearance of the rigid Allegro joint housings."""

import ctypes
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import rospkg
from scipy.spatial.transform import Rotation
from retarget import matrices


class SelfClearance:
    def __init__(self, description, joint_names, workbench_world=None):
        try:
            self.lib = ctypes.CDLL("libfr3_arm_clearance.so")
        except OSError:
            package = Path(rospkg.RosPack().get_path("allegro_finger_teleop"))
            library = package.parents[1] / ".build/housing/devel/lib/libfr3_arm_clearance.so"
            self.lib = ctypes.CDLL(str(library))
        vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, shape=(23,), flags="C_CONTIGUOUS")
        self.lib.fr3_guard_new.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self.lib.fr3_guard_new.restype = ctypes.c_void_p
        self.lib.fr3_guard_free.argtypes = [ctypes.c_void_p]
        self.lib.fr3_guard_free.restype = None
        self.lib.fr3_guard_allows.argtypes = [ctypes.c_void_p, vector, vector]
        self.lib.fr3_guard_allows.restype = ctypes.c_int
        self.lib.fr3_thumb_housings_allow.argtypes = [ctypes.c_void_p, vector, vector]
        self.lib.fr3_thumb_housings_allow.restype = ctypes.c_int
        self.lib.fr3_thumb_housing_clearance.argtypes = [ctypes.c_void_p, vector]
        self.lib.fr3_thumb_housing_clearance.restype = ctypes.c_double
        self.handle = self.lib.fr3_guard_new(description.encode(), " ".join(joint_names).encode())
        if not self.handle:
            raise ValueError("无法加载臂手碰撞几何")

        if workbench_world:
            data = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
            self.lib.fr3_guard_table.argtypes = [ctypes.c_void_p, data, data]
            self.lib.fr3_guard_table.restype = ctypes.c_int
            table = ET.parse(workbench_world).find(".//model[@name='workbench']")
            if table is None:
                raise ValueError("仿真场景中缺少工作台模型")

            def transform(node):
                values = np.fromstring(node.findtext("pose", "0 0 0 0 0 0"), sep=" ")
                frame = np.eye(4)
                frame[:3, 3] = values[:3]
                frame[:3, :3] = matrices(Rotation.from_euler("xyz", values[3:]))
                return frame

            for link in table.findall("link"):
                for collision in link.findall("collision"):
                    size = np.fromstring(collision.findtext("geometry/box/size", ""), sep=" ")
                    frame = transform(table) @ transform(link) @ transform(collision)
                    if (
                        size.shape != (3,)
                        or not np.all(size > 0)
                        or not self.lib.fr3_guard_table(self.handle, np.ascontiguousarray(frame[:3]), size)
                    ):
                        raise ValueError("工作台碰撞几何无效")

    def allows(self, previous, future):
        return bool(self.handle and self.lib.fr3_guard_allows(self.handle, previous, future))

    def housing_shortfall(self, hand, margin):
        """Signed clearance deficit within the solver's active band, in metres."""
        state = np.r_[np.zeros(7), hand]
        distance = self.lib.fr3_thumb_housing_clearance(self.handle, state)
        if not np.isfinite(distance):
            raise ValueError("无法计算机械手外壳间隙")
        jac = np.zeros(16)
        # Plan away from the swept guard's 3 mm boundary, which remains authoritative.
        planning_clearance = .006
        if distance >= planning_clearance + margin:
            return -margin, jac
        delta = 1.e-4
        for j in (0, 4, 8, 12, 13, 14, 15):
            state[7+j] += delta
            plus = self.lib.fr3_thumb_housing_clearance(self.handle, state)
            state[7+j] -= 2*delta
            minus = self.lib.fr3_thumb_housing_clearance(self.handle, state)
            state[7+j] += delta
            jac[j] = (minus-plus)/(2*delta)
        return planning_clearance-distance, jac

    def limit_hand(self, previous, goal):
        """Keep the thumb clear of rigid housings while the other phalanges continue."""
        # All tested links are in the palm frame, so arm angles cancel.
        start = np.r_[np.zeros(7), previous]
        def allowed(hand):
            return bool(self.lib.fr3_thumb_housings_allow(self.handle, start, np.r_[start[:7], hand]))

        if allowed(goal):
            return goal
        free = goal.copy()
        free[12:] = previous[12:]
        if not allowed(free):
            # These three base axes are the only long-finger joints that move a housing.
            free[[0, 4, 8]] = previous[[0, 4, 8]]
        if not allowed(free):
            return previous.copy()
        # Advance to the largest checked prefix from the independent-finger command.
        low, high = 0., 1.
        for _ in range(6):
            mid = (low + high) / 2.
            if allowed(free + mid * (goal - free)):
                low = mid
            else:
                high = mid
        return free + low * (goal - free)

    def close(self):
        if self.handle:
            self.lib.fr3_guard_free(self.handle)
            self.handle = None
