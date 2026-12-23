#!/usr/bin/env python3
"""Accept one camera packet, solve in motor coordinates, request a checked waypoint."""
import json
import os
from pathlib import Path
from queue import Empty, Full, Queue
import time

import numpy as np
import rospy
from gazebo_msgs.msg import ContactsState
from sensor_msgs.msg import JointState, PointCloud2, PointField
from sensor_msgs.point_cloud2 import create_cloud
from std_msgs.msg import Bool, Header, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


from after_home import pin_gazebo_physics
from continuous_hand import segment_duration
from finger_stream import FingerStream
from drive_model import DriveModel


NS = os.environ["TELEOP_NAMESPACE"]
FIELDS = [PointField(name, offset, kind, 1) for name, offset, kind in (
    ("x", 0, PointField.FLOAT32), ("y", 4, PointField.FLOAT32), ("z", 8, PointField.FLOAT32),
    ("landmark_id", 12, PointField.UINT32), ("capture_sequence", 16, PointField.UINT32))]


def publish_joints(publisher, names, q, dt):
    command = JointTrajectory(header=Header(stamp=rospy.Time.now()), joint_names=names)
    command.points = [JointTrajectoryPoint(positions=q.tolist(), time_from_start=rospy.Duration(dt))]
    publisher.publish(command)


def main():
    rospy.init_node("common_fingers")
    mode = rospy.get_param("~source")
    names = rospy.get_param(NS + "/hand_controller/joints")
    description = rospy.get_param("/robot_description")
    shared_digits = rospy.get_param("~shared_digits", False)
    if shared_digits and mode != "replay":
        raise RuntimeError("仅允许旧录制回放使用三对间隙")
    spec = rospy.get_param(NS + "/structure")
    model = DriveModel(description, names, rospy.get_param(NS + "/open_hand"), spec,
                       observed_pairs=3 if shared_digits else 4)
    housing = None
    if spec.get("guard_housings"):
        from arm_reference import SelfClearance
        housing = SelfClearance(description, rospy.get_param(NS + "/arm_controller/joints") + names)
        rospy.on_shutdown(housing.close)
    sample_period = 1./rospy.get_param(NS + "/joint_state_controller/publish_rate")
    horizon = rospy.get_param("/full_robot_self_collision_guard/prediction_horizon_s")
    if not np.isfinite(horizon) or horizon <= 0.:
        raise ValueError("手指运动检查时长无效")
    model.reserve_feedback(sample_period)
    rospy.loginfo("映射 %d 指，%d 个驱动量，%d 个物理手指关节", model.chain_size, model.n, len(names))
    if shared_digits:
        rospy.logwarn("旧录制仅提供三对间隙，回放时小指保持张开，不作为五指验证。")
    follow_wrist = rospy.get_param("~follow_wrist", True)
    # The arm already validates C and captures the robot zero. Do not
    # independently activate the hand with an older, already-enabled stream.
    accepted_reference = [None]

    def on_reference(msg):
        status = json.loads(msg.data)
        if status.get("reference_ready"):
            accepted_reference[0] = status.get("active_reference_token")
        elif status.get("reason") == "WAITING_FOR_NEW_C_REFERENCE_AFTER_STARTUP":
            accepted_reference[0] = None

    if follow_wrist:
        rospy.Subscriber("/shared_teleop/trend_diagnostics", String, on_reference, queue_size=1)
    state = [None]
    def observe(msg):
        positions = dict(zip(msg.name, msg.position))
        if all(name in positions for name in names):
            q = np.array([positions[n] for n in names])
            if np.isfinite(q).all():
                stamp, prior = msg.header.stamp.to_sec(), state[0]
                previous_sample = None
                if prior is not None and 0. < stamp-prior[0] <= 2.*sample_period:
                    previous_sample = prior[1], sample_period/(stamp-prior[0])
                state[0] = stamp, q, previous_sample
    # Entry into the fist depends on current measured pad position. Avoid
    # receiving a batch of old 100 Hz samples at the next camera frame.
    rospy.Subscriber(NS + "/joint_states", JointState, observe, queue_size=1, tcp_nodelay=True)
    # Only a contact of the two distal links can confirm pad arrival.
    # A shaft, the palm or a different model must not start a pinch.
    contact = [None]
    def on_contact(msg):
        touching = set()
        for hit in msg.states:
            links = [name.split("::") for name in (hit.collision1_name, hit.collision2_name)]
            if all(len(p) == 3 and p[0] == NS[1:] for p in links):
                pair = {p[1] for p in links}
                if model.tip_links[-1] in pair:
                    touching.update(pair)
        contact[0] = msg.header.stamp.to_sec(), np.array([n in touching for n in model.tip_links[:-1]])
    rospy.Subscriber(NS + "/thumb_contacts", ContactsState, on_contact, queue_size=1, tcp_nodelay=True)
    # A fixed wrist still leaves all five fingers and the palm in contact range.
    guard_ready = [False]
    def guard_status(msg):
        guard_ready[0] = msg.data
    rospy.Subscriber("/full_robot_self_collision_guard/safe", Bool, guard_status, queue_size=1)
    command_topic = "/full_robot_self_collision_guard/requested_hand_command"
    commands = rospy.Publisher(command_topic, JointTrajectory, queue_size=1)
    cloud = rospy.Publisher(NS + "/human_wrist/landmarks", PointCloud2, queue_size=1)
    gesture = rospy.Publisher(NS + "/hand_gesture", String, queue_size=1)
    mapping = rospy.Publisher(NS + "/mapping_state", String, queue_size=1)
    packets = Queue(maxsize=1)
    def receive(message):
        try:
            packets.put_nowait(message.data)
        except Full:
            try:
                packets.get_nowait()
            except Empty:
                pass
            packets.put_nowait(message.data)
    def shared_frames():
        while not rospy.is_shutdown():
            try:
                yield json.loads(packets.get(timeout=.2))
            except (Empty, ValueError):
                yield None
    rospy.Subscriber(NS + "/camera_packet", String, receive, queue_size=1)
    frames = shared_frames()
    camera_ready_file = rospy.get_param("~camera_ready_file", "")
    ready_path = Path(camera_ready_file) if mode == "live" and camera_ready_file else None
    # Replay the free hand with the same physics CPU allocation as live.
    # Otherwise GUI rendering can slow physics without slowing the camera.
    pin_after_first_feedback = ready_path is not None or mode == "replay"
    guard_wait_start = None
    while not rospy.is_shutdown():
        homing_error = rospy.get_param(NS + "/homing_error", "")
        if homing_error:
            raise RuntimeError("Gazebo 臂手未能回到初始位，C 标定无法开始。控制器报告 " + homing_error)
        observation = state[0]
        if observation is not None and -.02 <= rospy.Time.now().to_sec() - observation[0] <= .4:
            if pin_after_first_feedback:
                pin_gazebo_physics()
                pin_after_first_feedback = False
            if rospy.get_param(NS + "/ready", False):
                if guard_ready[0] and commands.get_num_connections():
                    break
                if guard_wait_start is None:
                    guard_wait_start = time.monotonic()
                if time.monotonic() - guard_wait_start > 5.:
                    rospy.logwarn_throttle(4., "等待碰撞检查就绪，请查看整机保护和地面加载状态")
        time.sleep(.1)
    if rospy.is_shutdown():
        return
    cap = rospy.get_param("/full_robot_self_collision_guard/maximum_grasp_overlap_m")
    stream = FingerStream(model, housing, replay=mode == "replay", compression_cap=cap)
    rospy.set_param(NS + "/fingers_ready", True)
    if ready_path is not None:
        ready_path.touch(exist_ok=False)
        rospy.on_shutdown(lambda: ready_path.unlink(missing_ok=True))
    if mode == "live":
        rospy.loginfo("统一映射就绪。请在相机提示可以标定后张开左手按 C，保持两秒。")
    segment = None
    for packet in frames:
        if rospy.is_shutdown():
            return
        if packet is None or not guard_ready[0]:
            continue
        now = rospy.Time.now().to_sec()
        stamp, measured, previous_sample = state[0]
        if not -.02 <= now-stamp <= .4:
            continue
        if (follow_wrist and packet.get("control_enabled") and
                (not accepted_reference[0] or packet.get("control_reference_token") != accepted_reference[0])):
            rospy.loginfo_throttle(3., "等待整机确认本次 C 标定")
            continue
        sample = contact[0]
        # Two periods of the 50 Hz bumper. Do not reuse old contacts
        # across a pause, a delayed joint sample or a simulation reset.
        fresh = (sample is not None and 0. <= now-sample[0] <= .04
                 and abs(stamp-sample[0]) <= .04)
        began = time.monotonic()
        result = stream.accept_frame(packet, time.monotonic(), now, measured,
                                     previous_sample=previous_sample,
                                     tip_contacts=sample[1] if fresh else None)
        work_ms = (time.monotonic()-began)*1000.
        if result is None or result.hand is None:
            rospy.loginfo_throttle(3., "手指保持，%s", stream.reason)
            continue
        issued = rospy.Time.now().to_sec()
        if not guard_ready[0] or not -.02 <= issued-state[0][0] <= .08:
            stream.hand_interrupted = True
            continue
        # The controller linearly interpolates position-only
        # waypoints. A replacement can arrive before the last
        # endpoint. Account for that segment and for actual lag
        # if a safety hold or contact stopped the previous move.
        # Time the same trajectory in the coordinates that can be driven.
        # A J1/J2 difference at contact is not an independent motor error.
        _, actual, prior = state[0]
        start = model.motors(actual)
        if segment is not None:
            token, last, origin, end, period = segment
            elapsed = issued-last
            if token == stream.token and 0. <= elapsed <= period+result.dt:
                start = origin+(end-origin)*min(elapsed/period, 1.)
        solver = stream.retargeter
        try:
            duration = segment_duration(start, result.hand, actual, model, result.dt, horizon,
                                        holding=solver.landing or solver.holding_pinch, enclosure=solver.held,
                                        previous_sample=prior, compression_cap=cap)
        except ValueError as exc:
            # Never time or publish a ramp from an unresolved clearance.
            # The next valid observation must start from measured joints.
            rospy.logwarn_throttle(2., "无法确认手指轨迹，保留上一条指令。%s", exc)
            stream.hand_interrupted = True
            segment = None
            continue
        segment = stream.token, issued, start, result.hand, duration
        publish_joints(commands, names, model.joints(result.hand), duration)
        gesture.publish(solver.status)
        if mapping.get_num_connections():
            intent = solver.intent
            mapping.publish(json.dumps({
                "sequence": packet["timing"]["capture_sequence"],
                "human_gap_m": intent.gap.tolist(), "pad": intent.tip.tolist(),
                "lower_only": intent.lower_only.tolist(),
                "fold": None if intent.fold is None else [
                    None if intent.fold.inside is None else bool(intent.fold.inside),
                    intent.fold.bend is not None],
                "unsupported": solver.unsupported,
                "bend_share": None if solver.articulation is None else solver.articulation[2].tolist(),
                "holding": solver.holding_pinch, "work_ms": work_ms,
            }, separators=(",", ":"), allow_nan=False))
        if result.points is not None and cloud.get_num_connections():
            header = Header(frame_id="human_wrist_qb0", stamp=rospy.Time.from_sec(float(packet["stamp"])))
            capture = int(packet["timing"]["capture_sequence"])
            cloud.publish(create_cloud(header, FIELDS, [(*point, i, capture) for i, point in enumerate(result.points)]))


if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        pass
