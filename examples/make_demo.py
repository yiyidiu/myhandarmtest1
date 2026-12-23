#!/usr/bin/python3
"""Generate a synthetic observation stream for the normal Gazebo replay path.

No camera input, stored user frames, MANO data, robot commands or joint targets.
Timing fields emulate the packet schema. They are not latency measurements.
"""
from pathlib import Path
import gzip
import json
import math
import os
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perception_hamer.src.finger_observation import observe_mano_fingers

RATE = 20
SESSION = "synthetic-openpose-demo"
TOKEN = SESSION + ":1:p1:h1:L"


def ramp(t, start, length):
    x = min(1., max(0., (t-start)/length))
    return x*x*(3.-2.*x)


def pulse(t, start, end, width):
    return ramp(t, start, width) - ramp(t, end, width)


def unit(v):
    return v / np.linalg.norm(v)


def fingers(t):
    # Use a right-handed palm basis (normal, transverse, longitudinal).
    # Input lengths are in mm. The output uses metres and OpenPose order.
    flex = pulse(t, 5., 7.1, 1.3)
    curl = pulse(t, 9., 11.1, 1.2)
    spread = pulse(t, 13., 14.6, .95)
    points = [np.zeros(3), np.array([0., -31., 32.])]
    for open_vec, opposed in [((8,-30,18), (25,-6,26)),
                              ((4,-21,21), (21,2,21)),
                              ((4,-14,19), (3,20,11))]:
        u = np.asarray(open_vec, float)
        v = unit((1.-flex)*unit(u) + flex*unit(np.array(opposed)))
        points.append(points[-1] + np.linalg.norm(u)*v)
    for i, (y, z, lengths) in enumerate([(-22, 75, (42,25,20)),
                                         (0, 79, (45,28,22)),
                                         (21, 74, (42,26,20)),
                                         (39, 65, (33,20,17))]):
        points.append(np.array([0., y, z]))
        bend = curl + (flex if i == 0 else 0.)
        yaw = math.radians((-1.5,-.25, .55,1.8)[i]*(3.+6.*spread))
        for length, angle in zip(lengths, (32.,103.,141.)):
            a = math.radians(angle*bend)
            v = np.array([math.sin(a), math.sin(yaw)*math.cos(a),
                          math.cos(yaw)*math.cos(a)])
            points.append(points[-1]+length*v)
    points = np.array(points)*.001
    # Approximate the synthetic tips as 9 mm spheres on both sides.
    delta = points[[8,12,16,20]]-points[4]
    gap = np.maximum(0., np.linalg.norm(delta, axis=1)-.018).tolist()
    pts = points.round(8).tolist()
    obs = dict(frame="wrist_qb0_openpose21_m", points=pts,
               confidence=1., wrist_frame_measured=True, distal_surface_gaps_m=gap,
               rgbd_fingers=dict(points=pts, gaps_m=gap, traceable=[True]*4))
    return obs, observe_mano_fingers(points, 1., 1., 1.).as_packet()


def pose(t):
    travel = pulse(t, 2., 7., 2.)
    yaw = math.radians(12.) * pulse(t, 2.3, 12., 2.)
    a, b = math.cos(yaw), math.sin(yaw)
    return dict(wrist_position_m=[.025*travel, -.015*travel, .52+.018*travel],
                palm_rotation_row_major=[a,0.,b, 0.,1.,0., -b,0.,a])


def packets():
    first = 2*RATE + 1
    reference = dict(sequence=first, capture_sequence=first, stamp=1700000002.,
                     capture_monotonic_s=1002., hand_landmarks=fingers(0.)[0],
                     **pose(0.))
    for i in range(18*RATE+1):
        seq = i+1
        t = i/RATE
        enabled = seq >= first
        landmarks, flexion = fingers(t-2.)
        if not enabled:
            flexion.update(valid=False, confidence=0., invalid_reason="WAITING_FOR_C")
        timing = dict(contract_version=1, capture_sequence=seq, dropped_capture_frames=0,
                      inference_executed=True, capture_to_publish_s=.010,
                      inference_call_s=.008, model_inference_s=.006, postprocess_s=.002)
        packet = dict(schema="handarm_hamer_pose_v1", session_id=SESSION,
                      test_input="SYNTHETIC_KINEMATICS_ONLY", sequence=seq,
                      capture_monotonic_s=1000.+t, stamp=1700000000.+t, timing=timing,
                      valid=enabled, confidence=[float(enabled)]*6,
                      position_source="DIRECT_CAMERA_PALM_SKIN_DEPTH_NO_MODEL_OFFSET",
                      orientation_held=False, orientation_channel_valid=True,
                      hand_identity_present=True, hand_is_right=False,
                      presence_generation=1, active_hand_generation=1,
                      control_enabled=enabled, control_reference_epoch=int(enabled),
                      control_reference_token=TOKEN if enabled else "",
                      control_reference_pose=reference if enabled else {},
                      control_identity_present=enabled, control_hand_is_right=False,
                      control_presence_generation=1, control_active_hand_generation=1,
                      control_gate_reason="" if enabled else "WAITING_FOR_OPERATOR_C_REFERENCE",
                      finger_observation=flexion, hand_landmarks=landmarks, **pose(t-2.))
        yield dict(time=t, packet=packet)


def main():
    directory = ROOT / ".runtime"
    directory.mkdir(exist_ok=True)
    output = directory / "synthetic-demo.jsonl.gz"
    # Publish a complete file even if two terminals request the demo.
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as temp:
        with gzip.GzipFile(filename="", mode="wb", fileobj=temp, mtime=0) as stream:
            for frame in packets():
                stream.write((json.dumps(frame, separators=(",", ":"), allow_nan=False)+"\n").encode())
    os.replace(temp.name, output)
    print(output)


if __name__ == "__main__":
    main()
