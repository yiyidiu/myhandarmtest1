"""Validate a single camera/C stream and dispatch its two observable motion channels."""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from retarget import HUMAN, MIDDLE_WEIGHTS, Retargeter, ThumbFilter, unit
from hand_shape import HandShape
from side_contact_tracker import SideContactTracker
from wrist_arm import WristArm, read_wrist
from wrist_motion import PalmMotionSupport


BASELINE = "teleop-wrist-qb0-20261120"
FRAME = "wrist_qb0_openpose21_m"


def read_landmarks(observation):
    if not isinstance(observation, dict) or observation.get("frame") != FRAME:
        raise ValueError("缺少腕环坐标系下的 21 点")
    points = np.asarray(observation.get("points"), dtype=float)
    conf = float(observation.get("confidence", 0))
    if points.shape != (21, 3) or not np.isfinite(points).all() or not 0.35 <= conf <= 1.0:
        raise ValueError("手部关键点或置信度无效")
    # Validate each phalanx. Absolute distances are MANO metres, never depth-camera translation.
    bones = np.linalg.norm(np.diff(points[1:].reshape(5, 4, 3), axis=1), axis=2)
    if np.any((bones < .006) | (bones > .11)) or np.max(np.linalg.norm(points, axis=1)) > .32:
        raise ValueError("手指骨段尺度异常")
    return points


@dataclass
class Commands:
    dt: float
    hand: Optional[np.ndarray] = None
    points: Optional[np.ndarray] = None
    arm: Optional[np.ndarray] = None
    palm_target: Optional[tuple] = None


class FingerStream:
    def __init__(self, model, open_q, arm_model=None, middle_weights=MIDDLE_WEIGHTS, require_wrist_support=False, housing_guard=None, object_pinch=None, pinch_references=None):
        self.model = model
        self.object_pinch = object_pinch
        self.pinch_references = pinch_references
        self.side_pose = None
        self.last_side_shape = None
        self.housing_guard = housing_guard
        self.middle_weights = middle_weights
        self.require_wrist_support = require_wrist_support
        self.arm_model = arm_model
        self.arm_map = None
        self.last_hand_goal = None
        self.goal_velocity = np.zeros((4, 4))
        self.palm_support = None
        self.open_q = np.asarray(open_q)
        self.token = None
        self.retargeter = None
        self.session = None
        self.epoch = 0
        self.closed_epoch = 0
        self.last_capture = -np.inf
        self.last_sequence = -1
        self.last_source = None
        self.last_sim = None
        self.last_presence = None
        self.q = None
        self.reason = "等待张开左手按 C"

    def accept(self, packet, now, sim_time, measured):
        """Original hand-only interface."""
        result = self.accept_frame(packet, now, sim_time, measured)
        if result is not None and result.hand is not None:
            return result.hand, result.points, result.dt
        return None

    def filter_finger_goals(self, goal, previous, prior_goal, dt, restart):
        """Give each digit more bandwidth during sustained angular motion."""
        if restart:
            self.goal_velocity.fill(0.)
        rate = ((goal-prior_goal)/dt).reshape(4, 4)
        self.goal_velocity += (rate-self.goal_velocity)*dt/(dt+1./(2*np.pi*2.))
        cutoff = np.minimum(18., 1.5+3.*np.max(np.abs(self.goal_velocity), axis=1))
        gain = np.repeat(dt/(dt+1./(2*np.pi*cutoff)), 4)
        return previous + gain*(goal-previous)

    def accept_frame(self, packet, now, sim_time, measured, arm_measured=None, arm_reference=None):
        try:
            return self._accept(packet, now, sim_time, measured, arm_measured, arm_reference)
        except (TypeError, ValueError, KeyError, FloatingPointError, np.linalg.LinAlgError) as exc:
            self.reason = str(exc)
            return None

    def _accept(self, packet, now, sim_time, measured, arm_measured, arm_reference):
        if not isinstance(packet, dict) or packet.get("schema") != "handarm_hamer_pose_v1":
            raise ValueError("未知相机数据格式")
        timing = packet.get("timing") or {}
        if not isinstance(timing, dict):
            raise ValueError("缺少采集时间")
        capture = float(packet.get("capture_monotonic_s", -np.inf))
        if (not np.isfinite(capture) or not -0.002 <= now-capture <= .25
                or capture <= self.last_capture):
            raise ValueError("跳过过期或乱序的相机帧")
        session = packet["session_id"]
        seq = int(timing["capture_sequence"])
        epoch = int(packet["control_reference_epoch"])
        if session == self.session and seq <= self.last_sequence:
            raise ValueError("跳过重复的采集帧")
        if session != self.session:
            self.token, self.retargeter, self.closed_epoch = None, None, 0
            self.epoch = 0
        self.session, self.last_sequence, self.last_capture = session, seq, capture
        if packet.get("control_enabled") is not True:
            self.closed_epoch = max(self.closed_epoch, epoch)
            self.token = None
            if packet.get("control_gate_reason") == "HAND_IDENTITY_CHANGED_REQUIRES_NEW_C":
                raise ValueError("控制手已更换，张开左手按 C 重新标定")
            raise ValueError("等待张开左手按 C")
        fixed_hand = packet.get("control_reference_policy") == "fixed_hand"
        if fixed_hand and packet.get("hand_identity_present") is not True:
            raise ValueError("左手暂时不可见，保持当前位置，重新识别左手后继续跟随")
        if (not session or epoch <= self.closed_epoch or epoch < self.epoch or packet.get("control_identity_present") is not True
                or packet.get("hand_identity_present") is not True or packet.get("hand_is_right") is not False
                or packet.get("control_hand_is_right") is not False):
            raise ValueError("等待已标定的同一只左手")
        presence, active = int(packet["presence_generation"]), int(packet["active_hand_generation"])
        bound_presence = int(packet["control_presence_generation"])
        expected = "{}:{}:p{}:h{}:L".format(session, epoch, bound_presence, active)
        if (min(presence, bound_presence, active) < 0 or expected != packet.get("control_reference_token")
                or (epoch == self.epoch and self.token != expected)
                or presence < bound_presence or (presence != bound_presence and not fixed_hand)
                or (self.token == expected and self.last_presence is not None and presence < self.last_presence)
                or active != packet.get("control_active_hand_generation")):
            raise ValueError("手部身份或标定序号不匹配")
        if (packet.get("valid") is not True or (self.arm_model is not None and packet.get("wrist_pose_baseline") != BASELINE)
                or timing.get("inference_executed") is not True
                or not 0 <= float(timing.get("capture_to_publish_s", -1)) <= .25):
            raise ValueError("当前帧缺少有效的腕姿或手指观测")
        if not 0 <= float(packet["stamp"]) < 2**32 or not 0 <= seq < 2**32:
            raise ValueError("采集时间或帧号无效")
        if self.token != expected:
            ref = packet["control_reference_pose"]
            if not 0 <= int(ref["sequence"]) <= int(packet["sequence"]):
                raise ValueError("标定参考帧序号无效")
            if not ref.get("hand_landmarks"):
                raise ValueError("C 帧未看清张开的手，腕部可跟随；需要四指控制时张开左手再按 C")
            reference = read_landmarks(ref["hand_landmarks"])
            self.retargeter = Retargeter(self.model, self.open_q, reference, self.middle_weights)
            self.last_hand_goal = None
            self.shape = HandShape(reference, ref["hand_landmarks"], ref.get("measured_wrist_rotation_row_major"))
            self.side_pinch = SideContactTracker(self.pinch_references)
            self.side_pose = None
            self.last_side_shape = None
            self.thumb_filter = ThumbFilter(reference)
            self.arm_map = None
            self.palm_support = None
            self.q = np.clip(np.asarray(measured), self.model.lower, self.model.upper)
            self.token = expected
            self.epoch = epoch
            self.last_source, self.last_sim = None, None
            self.last_presence = None
            self.closed_epoch = epoch-1
        dt = 1/30 if self.last_sim is None else min(capture-self.last_source, sim_time-self.last_sim, .12)
        if dt <= 1e-5:
            raise ValueError("等待仿真时钟推进")
        resuming = (self.last_source is not None and
                    (capture-self.last_source > .25 or presence != self.last_presence))
        if resuming:
            # Restart the trajectory from feedback, with one ordinary frame of
            # motion budget. The human and robot poses recorded at C stay fixed.
            dt = min(dt, 1/30)
            self.shape.interrupt()
            self.side_pinch.interrupt(same_hand=presence == self.last_presence)
            self.side_pose = None
            self.last_side_shape = None
            self.retargeter.settled_thumb = None
            self.retargeter.fist_thumb_target = None
        commands = Commands(dt)
        reasons = []
        fresh_rotation = packet.get("orientation_held") is False and packet.get("orientation_channel_valid") is True
        try:
            observation = packet.get("hand_landmarks")
            points = read_landmarks(observation)
            if not fresh_rotation and observation.get("wrist_frame_measured") is not True:
                raise ValueError("等待同帧腕姿和手指观测")
            rotation = packet.get("measured_wrist_rotation_row_major")
            previous_partner = self.side_pinch.partner
            pair = self.side_pinch.match(points, rotation, observation, capture)
            if pair is not None and pair[1] != previous_partner:
                self.side_pose = self.last_side_shape = None
            shape = self.shape.update(points, observation, rotation,
                                      released_partner=previous_partner if pair is None else None)
            observed, separated, only = self.shape.observed_tip, self.shape.separated_tip, self.shape.edge_on
            if pair is not None:
                source, partner = pair
                # Rebind the currently measured bend to its own knuckle. Do
                # not drive the other finger from the mislabeled, bent chain.
                current, _ = self.shape.register(points)
                exchange = ((source, partner), (partner, source)) if source != partner else ((source, source),)
                for dest, src in exchange:
                    chain = HUMAN[dest]
                    bones = unit(np.diff(current[HUMAN[src]], axis=0))
                    shape[chain[1:]] = current[chain[0]] + np.cumsum(bones*self.shape.lengths[dest, :, None], axis=0)
                shape[HUMAN[3]] = current[HUMAN[3]]
                if self.side_pinch.partial_view and self.last_side_shape is not None:
                    # A short loss of the pads can preserve their identity but
                    # cannot establish a new articulation of a bystander.
                    shape = self.last_side_shape.copy()
                elif self.side_pinch.same_pair_shape and self.side_pose is not None:
                    digits = [0, 1, 2, 3] if self.side_pinch.same_free_shapes else [partner, 3]
                    shape[HUMAN[digits]] = self.side_pose[HUMAN[digits]]
                else:
                    self.side_pose = shape.copy()
                if self.last_side_shape is not None and self.side_pinch.confirmed:
                    # A relabelled bend measures the selected finger. Corroborate
                    # each free digit independently before changing its posture.
                    supported = self.shape.image_motion.copy()
                    if source != partner:
                        supported[source] &= self.shape.image_motion[partner]
                    keep = (np.arange(3) != partner) & ~supported
                    held = HUMAN[:3][keep]
                    shape[held] = self.last_side_shape[held]
                observed = np.arange(3) == partner
                separated, only = ~observed, True
            elif self.side_pinch.evaluating_single_pair or (previous_partner is not None and self.shape.edge_on):
                # An unresolved silhouette is not a new index contact. Keep the
                # continuous shape tasks, including opening, active meanwhile.
                observed, only = np.zeros(3, dtype=bool), True
            self.last_side_shape = shape.copy() if pair is not None else None
            direct_thumb = self.shape.fist_thumb and pair is None and not observed.any()
            filtered = self.thumb_filter.update(shape, dt, direct=direct_thumb)
            # Gazebo effort feedback can overshoot a stop by a few microradians.
            # Do not seed the smoothing state outside the URDF command bounds:
            # it would converge from outside and reject every whole-hand frame.
            previous = (np.clip(measured, self.model.lower, self.model.upper)
                        if resuming else self.q)
            prior_goal = previous if resuming or self.last_hand_goal is None else self.last_hand_goal
            goal = self.retargeter.step(filtered, prior_goal, dt, measured=measured,
                                        observed_tip=observed, separated_tip=separated, retained_only=only,
                                        approach_digit=pair[1] if pair is not None and self.object_pinch is None else None,
                                        stationary_pair=self.side_pinch.same_pair_shape,
                                        fist_thumb=direct_thumb and self.object_pinch is None)
            if self.object_pinch is not None:
                if resuming or self.last_hand_goal is None:
                    self.object_pinch.partners = ()
                goal = self.object_pinch.approach(goal, previous, self.retargeter.contacts, dt)
                goal = self.object_pinch.apply(goal, measured, shape, self.retargeter.contacts, sim_time)
            if self.shape.edge_on and self.shape.hidden_partners.any():
                # HandShape already holds unobserved human joints. Continue
                # reaching their last accepted target instead of stranding a
                # partially executed robot trajectory when a knuckle is hidden.
                reasons.append("侧视下部分指位待确认，继续跟随已确认手形")
            averaged = goal
            if self.shape.image_required:
                averaged = self.filter_finger_goals(goal, previous, prior_goal, dt,
                                                    resuming or self.last_hand_goal is None)
                if pair is not None:
                    # The identified pads already have a speed-bounded IK goal.
                    # Filtering that limited step again slowed short changes of partner.
                    participants = np.unique([source, partner, 3])
                    averaged.reshape(4, 4)[participants] = goal.reshape(4, 4)[participants]
                elif direct_thumb:
                    averaged[12:] = goal[12:]
            limit = self.model.speed*dt
            self.q = np.clip(averaged, np.maximum(self.model.lower, previous-limit),
                             np.minimum(self.model.upper, previous+limit))
            if self.housing_guard is not None:
                safe = self.housing_guard.limit_hand(previous, self.q)
                limited = np.abs(safe - self.q) > 1e-8
                goal[limited] = safe[limited]
                self.goal_velocity.reshape(-1)[limited] = 0.
                self.q = safe
            self.last_hand_goal = goal
            commands.hand, commands.points = self.q, points
        except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
            self.shape.interrupt()
            self.side_pinch.interrupt(same_hand=presence == self.last_presence)
            reasons.append(str(exc))
        if self.arm_model is not None and arm_measured is not None:
            try:
                confidence = np.asarray(packet.get("confidence"), dtype=float)
                if (confidence.shape != (6,) or not np.isfinite(confidence).all() or np.any(confidence[:3] <= 0)
                        or packet.get("frame_id") != "camera_color_optical_frame"
                        or packet.get("position_source")
                        != "D455_WRIST_RING_CENTER_FROM_SAME_PIXEL_SURFACE_OFFSET"):
                    raise ValueError("缺少有效的腕环中心深度")
                held_rotation = packet.get("orientation_held") is True and np.all(confidence[3:] == 0)
                if not (held_rotation or (fresh_rotation and np.all(confidence[3:] > 0))):
                    raise ValueError("腕部旋转观测无效")
                position, rotation = read_wrist(packet)
                if self.arm_map is None:
                    self.arm_map = WristArm(self.arm_model, packet["control_reference_pose"],
                                            self.retargeter.basis, arm_measured, arm_reference)
                ref = packet["control_reference_pose"]
                uses_depth = self.require_wrist_support or "wrist_motion_support" in ref or "wrist_motion_support" in packet
                if self.palm_support is None and uses_depth:
                    self.palm_support = PalmMotionSupport(ref.get("wrist_motion_support"),
                                                          self.arm_map.hpos, self.arm_map.hrot, ref.get("wrist_palm_rays"))
                if held_rotation:
                    rotation = self.arm_map.last_rotation
                if self.palm_support is not None:
                    if resuming:
                        self.palm_support.interrupt()
                    position, rotation = self.palm_support.update(packet.get("wrist_motion_support"),
                                                                  position, rotation, capture, not held_rotation,
                                                                  packet.get("wrist_palm_rays"))
                    if self.palm_support.mode == "translation":
                        reasons.append("掌部平移可验证，保持腕部转角")
                    if not self.palm_support.available:
                        reasons.append("掌部深度点不足或不一致，保持腕部目标")
                if resuming:
                    self.arm_map.command = np.clip(arm_measured, self.arm_model.lower, self.arm_model.upper)
                commands.arm, commands.palm_target = self.arm_map.step((position, rotation), arm_measured, dt)
            except (KeyError, ValueError, TypeError) as exc:
                reasons.append(str(exc))
        self.reason = "，".join(reasons) if reasons else "正在跟随左手"
        if commands.arm is None and commands.hand is None:
            return None
        self.last_source, self.last_sim = capture, sim_time
        self.last_presence = presence
        return commands
