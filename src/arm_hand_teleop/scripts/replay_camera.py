#!/usr/bin/python3
"""Replay original camera packets through the same UDP input as live control."""
import gzip
import os
import json
from pathlib import Path
import socket
import sys
import time

from geometry_msgs.msg import PoseStamped
import rospy
from std_msgs.msg import String

NS = os.environ.get("TELEOP_NAMESPACE", "/ur10e_shadow")


def rows(path):
    path = Path(path).expanduser()
    if path.is_dir():
        path = path / "robot.bag"
    if path.suffix == ".bag":
        import rosbag
        with rosbag.Bag(str(path), "r") as bag:
            topics = bag.get_type_and_topic_info().topics
            topic = next((t for t in ("/ur10e_shadow/camera_packet", "/fr3_allegro/camera_packet") if t in topics), None)
            if topic is None:
                raise ValueError("录制中没有相机观测包")
            for _, msg, _ in bag.read_messages(topics=[topic]):
                packet = json.loads(msg.data)
                if "capture_monotonic_s" not in packet:
                    continue
                latency = (packet.get("timing") or {}).get("capture_to_publish_s") or 0.
                yield packet["capture_monotonic_s"] + latency, packet, latency
    else:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                packet = row.get("packet", row)
                latency = (packet.get("timing") or {}).get("capture_to_publish_s") or 0.
                yield row.get("time", packet["stamp"]), packet, latency


def reference_pairs(path):
    saw_waiting = False
    for _, packet, _ in rows(path):
        ref = (packet.get("control_reference_pose") or {}).get("hand_landmarks") or {}
        if packet.get("control_enabled") is False:
            saw_waiting = True
        if packet.get("control_enabled") and ref:
            if not saw_waiting:
                raise ValueError("缺少按 C 前的等待帧，无法建立整机零位。请使用从标定前开始的录制")
            count = len(ref.get("distal_surface_gaps_m", []))
            if count in (3, 4):
                return count
            raise ValueError("C 帧缺少可对照的指端表面观测，请使用本工程录制或带有指端间隙的基线录制")
    raise ValueError("录像中找不到已按 C 标定的相机观测")


def main():
    rospy.init_node("replay_camera")
    port = int(rospy.get_param("~port"))
    counts = [0, 0]

    def count(_message, index):
        counts[index] += 1

    rospy.Subscriber("/shared_teleop/pose_target", PoseStamped, count, callback_args=0, queue_size=5)
    rospy.Subscriber(NS + "/hand_gesture", String, count, callback_args=1, queue_size=5)
    while not rospy.is_shutdown() and not rospy.get_param(NS + "/fingers_ready", False):
        time.sleep(.1)
    if rospy.is_shutdown():
        return
    start, first = None, None
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        for stamp, pkt, latency in rows(rospy.get_param("~recording")):
            if first is None:
                first, start = stamp, time.monotonic()
            deadline = start + (stamp - first)
            while time.monotonic() < deadline and not rospy.is_shutdown():
                time.sleep(max(0., min(.1, deadline-time.monotonic())))
            if rospy.is_shutdown():
                return
            source_capture = pkt.get("capture_monotonic_s", pkt["stamp"])
            # The observation window uses acquisition time. The receiver's
            # freshness and travel budgets are still on the local clocks.
            pkt["observation_time_s"] = source_capture
            pkt["capture_monotonic_s"] = time.monotonic() - max(0., latency)
            ref = pkt.get("control_reference_pose")
            if ref is not None and "capture_monotonic_s" in ref:
                ref["capture_monotonic_s"] += pkt["capture_monotonic_s"] - source_capture
            sock.sendto(json.dumps(pkt, separators=(",", ":")).encode(), ("127.0.0.1", port))
    time.sleep(.35)
    rospy.set_param(NS + "/replay_arm_frames", counts[0])
    rospy.set_param(NS + "/replay_accepted_frames", counts[1])
    rospy.set_param(NS + "/replay_complete", True)
    rospy.loginfo("观测回放结束。腕部目标 %d 帧，手指求解 %d 帧。Ctrl+C 退出。", *counts)
    rospy.spin()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--reference-pairs"]:
        try:
            print(reference_pairs(sys.argv[2]))
        except (OSError, ValueError, KeyError) as error:
            sys.exit("无法回放。"+str(error))
    else:
        main()
