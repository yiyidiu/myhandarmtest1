"""Consume the shared, time-checked camera/C stream on the finger branch."""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from continuous_hand import ContinuousHand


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


class FingerStream:
    def __init__(self, model, housing=None, *, replay=False, compression_cap=0.):
        self.compression_cap = compression_cap
        self.replay = replay
        self.housing = housing
        self.model = model
        self.open_q = model.motors(model.home)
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
        self.hand_interrupted = True
        self.reason = "等待张开左手按 C"

    def accept_frame(self, packet, now, sim_time, measured, *, tip_contacts=None, previous_sample=None):
        try:
            return self._accept(packet, now, sim_time, measured, tip_contacts, previous_sample)
        except (TypeError, ValueError, KeyError, FloatingPointError, np.linalg.LinAlgError) as exc:
            self.reason = str(exc)
            return None

    def _accept(self, packet, now, sim_time, measured, tip_contacts, previous_sample):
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
        if (packet.get("valid") is not True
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
                raise ValueError("C 帧未看清张开的手，请张开左手再按 C")
            reference = read_landmarks(ref["hand_landmarks"])
            self.model.observe_split()
            self.retargeter = ContinuousHand(self.model, self.open_q, reference, ref["hand_landmarks"],
                                             self.housing, compression_cap=self.compression_cap)
            self.hand_interrupted = True
            self.q = np.clip(self.model.motors(measured), self.model.lower, self.model.upper)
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
        commands = Commands(dt)
        reasons = []
        fresh_rotation = packet.get("orientation_held") is False and packet.get("orientation_channel_valid") is True
        try:
            observation = packet.get("hand_landmarks")
            points = read_landmarks(observation)
            if not fresh_rotation and observation.get("wrist_frame_measured") is not True:
                raise ValueError("等待同帧腕姿和手指观测")
            previous = np.clip(self.model.motors(measured), self.model.lower, self.model.upper) if resuming else self.q
            waiting = observation.get("rgbd_fingers") is None
            if waiting:
                # No motion for an unmeasured hand. An occasional missing secondary
                # image track is not a new session: keep the last command and clock.
                # The next observed step still obeys both clocks and the resume bound.
                reasons.append("等待同帧彩色指节与深度")
            else:
                if self.hand_interrupted:
                    previous = np.clip(self.model.motors(measured), self.model.lower, self.model.upper)
                hand_dt = min(dt, 1/30) if self.hand_interrupted else dt
                source = float(packet["observation_time_s"]) if self.replay else capture
                if not np.isfinite(source):
                    raise ValueError("观测时间无效")
                self.q = self.retargeter.step(points, observation, previous, hand_dt, measured=measured,
                                              tip_contacts=tip_contacts,
                                              previous_sample=previous_sample,
                                              restart=self.hand_interrupted or resuming, source_time=source)
                if self.housing is not None:
                    self.q = self.housing.limit_hand(previous, self.q)
            if not waiting:
                self.hand_interrupted = False
                commands.hand, commands.points = self.q, points
        except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
            self.hand_interrupted = True
            reasons.append(str(exc))
        self.reason = "，".join(reasons) if reasons else "正在跟随左手"
        if commands.hand is None:
            return None
        self.last_source, self.last_sim = capture, sim_time
        self.last_presence = presence
        return commands
