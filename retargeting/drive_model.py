"""Kinematic interface for independently driven and tendon-coupled hands.

The mapping core receives motor coordinates. Encoder samples always describe
physical joints, including their passive displacement. Distances use metres.
"""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from continuous_hand import distances
from surface_model import SurfaceModel

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / ".build/geometry/devel/lib/libsurface_distance.so"
STL = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])


def model_input(profile):
    """Read exactly the description used in Gazebo, including xacro limits."""
    if profile == "allegro":
        import xacro
        from allegro_v4_limits import apply_limits
        pkg = ROOT / "src/allegro_finger_teleop"
        fc = ROOT / "src/fr3_allegro_sim"
        xml = apply_limits(xacro.process_file(str(pkg / "launch/contact_hand.urdf.xacro"),
                                              mappings={"control_point": "wrist"}).toxml(encoding="utf-8"))
        control = pkg / "config/fr3_whole_wrist.yaml"
    elif profile == "shadow":
        pkg = fc = ROOT / "src/ur10e_shadow"
        xml = (pkg / "urdf/ur10e_shadow.urdf").read_bytes()
        control = pkg / "config/whole_wrist.yaml"
    else:
        raise ValueError("Unknown robot profile")
    return (xml, yaml.safe_load((pkg / "config/hand.yaml").read_text()),
            yaml.safe_load((fc / "config/controllers.yaml").read_text()), yaml.safe_load(control.read_text()))


def digit_model(root, spec):
    item = dict(spec)
    if item.get("surface") == "collision_mesh":
        mesh = root.find("link[@name='%s']/collision/geometry/mesh" % item["link"])
        if mesh is None or not mesh.get("filename", "").startswith("package://"):
            raise ValueError("Missing contact mesh")
        path = ROOT / "src" / mesh.get("filename")[10:]
        tris = np.fromfile(path, dtype=STL, offset=84)
        if not len(tris):
            raise ValueError("Empty collision mesh")
        item["vertices"] = np.unique(tris["vertices"].reshape(-1, 3), axis=0)
        # The contact point, normal and vertices must be in the same distal frame.
        origin = root.find("link[@name='%s']/collision/origin" % item["link"])
        if (mesh.get("scale") is not None or
                (origin is not None and any(float(x) for row in origin.attrib.values() for x in row.split()))):
            raise ValueError("Unmodelled distal mesh transform")
    return item


def chain_names(root, tip_link, palm):
    parents = {j.find("child").get("link"): j for j in root.findall("joint")}
    names = []
    link = tip_link
    while link != palm:
        j = parents.get(link)
        if j is None or j.get("name") in names:
            raise ValueError("Broken chain ending in " + tip_link)
        names.append(j.get("name"))
        link = j.find("parent").get("link")
    return names


class DriveModel:
    """One contact model and a lift from independent drives to physical axes."""

    def __init__(self, description, names, open_joints, spec, *, observed_pairs=4):
        root = ET.fromstring(description)
        if root.get("name") != spec["robot_name"] or observed_pairs not in (3, 4):
            raise ValueError("Robot and hand profile disagree")
        all_digits = spec["digits"]
        if [row["tip"] for row in all_digits] not in ([8, 12, 16, 4], [8, 12, 16, 20, 4]):
            raise ValueError("Expected ordered long fingers followed by thumb")
        digits, inactive = [], set()
        for item in all_digits:
            if item["tip"] // 4 - 2 >= observed_pairs:
                inactive.update(chain_names(root, item["link"], spec["palm"]))
            else:
                digits.append(digit_model(root, item))
        self.tip_links = tuple(d["link"] for d in digits)
        self.active = np.array([i for i, n in enumerate(names) if n not in inactive])
        self.home = np.asarray(open_joints, dtype=float)
        physical = [names[k] for k in self.active]
        self.chain = SurfaceModel(description, physical, spec["palm"], digits, library=LIBRARY)
        if (len(spec.get("coupled", {})) != spec["tendon_count"]
                or set(spec["effort_limit_nm"]) != set(names)):
            raise ValueError("Controller and drive data disagree")
        drives = {}
        for motor, joints in spec.get("coupled", {}).items():
            if (len(joints) != 2 or motor in names or not set(joints) <= set(names)
                    or set(joints).intersection(drives) or len(set(joints)) != 2):
                raise ValueError("Bad tendon specification " + motor)
            if set(joints) <= inactive:
                continue
            if len(set(self.chain.owner[physical.index(j)] for j in joints)) != 1:
                raise ValueError("Coupled drive crosses finger chains")
            drives.update(dict.fromkeys(joints, motor))
        self.names = list(dict.fromkeys(drives.get(n, n) for n in physical))
        self.n = len(self.names)
        ids = np.array([self.names.index(drives.get(n, n)) for n in physical])
        self.sum_joints = np.eye(self.n)[ids].T
        self.distribution = self.sum_joints.T / self.sum_joints.sum(1)[None, :]
        self._split = None
        self.owner = self.chain.owner[self.sum_joints.argmax(1)]
        self.indices = ids[self.chain.indices]
        self.flexion_only = np.array([i for i, n in enumerate(self.names) if n in spec["flexion_only"]], dtype=int)
        self.pad_palm_clearance = .005  # same as the non-adjacent sweep
        # Physical terminal joint speeds, including the passive side of
        # a coupled drive. This scale is not a measured impact velocity.
        rim_speed = self.chain.pad_radii * self.chain.speed[self.chain.indices[:, -1]]
        self.touch_speed = rim_speed[:-1] + rim_speed[-1]
        self.lower, self.upper, self.speed = [
            self.sum_joints @ a for a in (self.chain.lower, self.chain.upper, self.chain.speed)]
        for actual in (self.chain.lower, self.chain.upper, self.chain.speed):
            if not np.allclose(self.distribution @ self.sum_joints @ actual, actual):
                raise ValueError("Joint range or speed prevents equal sharing")
        if (len(self.home) != len(names) or not np.allclose(self.joints(self.motors(self.home)), self.home)
                or (self.home[self.active] < self.chain.lower).any() or (self.home[self.active] > self.chain.upper).any()):
            raise ValueError("Home violates drive model")

    def reserve_feedback(self, period):
        reserve = .75*self.speed*period
        thumb = self.owner == self.chain_size - 1
        reserve[thumb] = reserve[thumb].max()
        home = self.motors(self.home)
        self.lower = np.minimum(home, self.lower+reserve)
        self.upper = np.maximum(home, self.upper-reserve)

    def __getattr__(self, name):
        # Geometry such as tips, pads and palm boxes belongs to the physical
        # chain. Only actuator-domain fields above replace joint-domain ones.
        return getattr(self.chain, name)

    def motors(self, measured):
        return self.sum_joints @ np.asarray(measured)[self.active]

    def observe_split(self, measured=None, closed=None):
        """Refresh a one-step prediction for a confirmed closing target.

        Never extrapolate a passive offset to push farther into contact.
        Opening, interrupted observations and a new C clear the offset.
        """
        self._split = None
        if self.n == len(self.active) or measured is None or closed is None or not np.any(closed):
            return
        supported = np.ones_like(closed)
        if np.count_nonzero(closed) == 1:
            nominal = self.forward(self.motors(measured), False)
            actual = self.forward(measured, False)
            supported = closed & (distances(self, actual)[0] > distances(self, nominal)[0])
            if not supported.any():
                return
        # All digits share one trajectory duration. During simultaneous
        # contact, predicting an even passive split on an uninvolved finger
        # can make its undriven motion pace the whole hand. Preserve every
        # measured split at fixed motor sum, including on free digits.
        q = np.asarray(measured)[self.active]
        offset = q - self.distribution @ (self.sum_joints @ q)
        self._split = offset * np.r_[supported, False][self.chain.owner]

    def _allocate(self, command):
        angles = self.distribution @ command
        if self._split is None:
            return angles, self.distribution
        angles += self._split
        limited = angles.clip(self.chain.lower, self.chain.upper)
        if np.array_equal(angles, limited):
            return angles, self.distribution
        # Project onto the joint stops at fixed J0. Use the derivative
        # of the same allocation for the IK and the checked waypoint.
        lift = self.sum_joints.T * (angles == limited)[:, None]
        lift /= np.maximum(lift.sum(0), 1.)
        return limited + lift @ (command-self.sum_joints @ limited), lift

    def joints(self, command):
        reference = self.home.copy()
        reference[self.active] = self._allocate(command)[0]
        return reference

    def forward(self, q, derivatives=True):
        if np.shape(q) == self.home.shape and self.n != len(self.home):
            if derivatives:
                raise ValueError("编码器反馈只用于计算实际姿态")
            return self.chain.forward(np.asarray(q)[self.active], False)
        angles, lift = self._allocate(q)
        state = self.chain.forward(angles, derivatives)
        return state[:4] + tuple(j @ lift for j in state[4:])


def inspect(profile):
    xml, spec, controllers, control = model_input(profile)
    root = ET.fromstring(xml)
    gs = control["full_robot_self_collision_guard"]
    arm = controllers["arm_controller"]["joints"]
    hand = controllers["hand_controller"]["joints"]
    ref = control["egm_position_reference_adapter"]
    motors = [n.get("name") for n in root.findall("transmission/joint")]
    if (arm != ref["arm_joints"] or arm != gs["arm_joint_names"] or arm != control["shared_teleop"]["control"]["arm_joints"]
            or hand != gs["hand_reference_joint_names"] or arm+hand != gs["required_joint_names"]
            or sorted(arm+hand) != sorted(motors) or len(set(motors)) != len(motors)
            or not np.allclose(controllers["open_hand"], gs["initial_hand_reference"])):
        raise ValueError("Controller, reference and simulated joints disagree")
    for group in ("arm_controller", "hand_controller"):
        if set(controllers[group]["gains"]) != set(controllers[group]["joints"]):
            raise ValueError("Controller gain coverage")
    for i, name in enumerate(arm):
        limit = root.find("joint[@name='%s']/limit" % name)
        for key, field in [("lower", "lower_limits"), ("upper", "upper_limits"), ("velocity", "maximum_velocity")]:
            if not np.isclose(float(limit.get(key)), ref[field][i]):
                raise ValueError(name + " " + field)
    m = DriveModel(xml, hand, controllers["open_hand"], spec)
    # The effort projection assumes two identical position servos. If the
    # gains differ, a passive angle change would create a motor command.
    gains = controllers["hand_controller"]["gains"]

    def servo(name):
        axis = root.find("joint[@name='%s']" % name)
        return (gains[name], float(axis.find("dynamics").get("damping")),
                spec["effort_limit_nm"][name])

    for motor, (left, right) in spec.get("coupled", {}).items():
        if servo(left) != servo(right):
            raise ValueError("Inconsistent shared drive parameters for " + motor)
    if (list(m.tip_links) != gs["digit_tips"] or gs["palm_link"] != spec["palm"]
            or not gs["reserve_hardware_stopping_distance"]
            or root.find("gazebo[@reference='%s']/sensor/contact/collision" % m.tip_links[-1]) is None):
        raise ValueError("Guard, sensor and contact geometry disagree")
    measured = m.forward(m.home, False)
    if np.any(distances(m, measured)[0] <= 0.):
        raise ValueError("Closed fingertip at open reference")
    print("模型已核对，臂腕 %d 轴，手指 %d 个物理关节，%d 个独立驱动量。" % (len(arm), len(hand), m.n), file=sys.stderr)
    labels = {spec["palm"]: "掌面"}
    names = {8: "食指", 12: "中指", 16: "无名指", 20: "小指"}
    parent = {j.find("child").get("link"): j.find("parent").get("link") for j in root.findall("joint")}
    for digit in spec["digits"][:-1]:
        link = digit["link"]
        for part in ("末节", "中节", "近节", "指根"):
            if link == spec["palm"]:
                break
            labels[link] = names[digit["tip"]] + part
            link = parent[link]
    return labels


if __name__ == "__main__":
    print(json.dumps(inspect(sys.argv[1]), ensure_ascii=False))
