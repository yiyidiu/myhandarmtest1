"""Send a dated packet stream to the unchanged September ABB control chain."""
import argparse
import gzip
import json
from pathlib import Path
import socket
import time

import rosgraph
import roslaunch
import rospy
from controller_manager_msgs.srv import ListControllers
from sensor_msgs.msg import JointState


def wait_until_ready():
    service = '/controller_manager/list_controllers'
    rospy.wait_for_service(service, timeout=90)
    controllers = rospy.ServiceProxy(service, ListControllers)
    master = rosgraph.Master(rospy.get_name())
    deadline = time.monotonic() + 90
    while not rospy.is_shutdown() and time.monotonic() < deadline:
        running = {c.name for c in controllers().controller if c.state == 'running'}
        subscribers = dict(master.getSystemState()[1])
        # The September hand is driven by a Gazebo plugin outside controller_manager.
        if ('abbarm_egm_position_controller' in running and
                '/gazebo' in subscribers.get('/controller_gazebo_hand/command', [])):
            rospy.wait_for_message('/joint_states', JointState, timeout=15)
            rospy.wait_for_service('/full_robot_self_collision_guard/check_state_validity', timeout=90)
            # MoveGroup advertises its planning services after it loads the plugins.
            # Keep the beginning of the short clip until the arm can actually follow.
            rospy.wait_for_service('/get_planning_scene', timeout=90)
            rospy.wait_for_service('/check_state_validity', timeout=90)
            return
        time.sleep(.1)
    raise RuntimeError('ABB 机械臂和三指手控制器尚未就绪')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--packets', type=Path, default=Path(__file__).with_name('abb-demo.jsonl.gz'))
    args = parser.parse_args()
    if not args.packets.is_file():
        parser.error('找不到回放输入 '+str(args.packets))
    launch = roslaunch.rlutil.resolve_launch_arguments(
        ['handarm_moveit_demo', 'live_human_ground_gazebo_egm_teleop.launch'])[0]
    options = ['gazebo_gui:='+str(not args.headless).lower(), 'empty_motion_scene:=true',
               'with_ground_object:=true', 'enable_logger:=false', 'grasp_alignment_views:=false',
               'use_simulated_environment_for_control:=false', 'input_source:=udp',
               'constrained_velocity_projection:=true', 'joint_velocity_solver:=qp',
               'position_accommodation_m:=0.0', 'mapping_profile:=whole_wrist_pose',
               'hamer_input_timeout_s:=0.40', 'hamer_maximum_pipeline_latency_s:=0.25']
    uuid = roslaunch.rlutil.get_or_generate_uuid(None, False)
    roslaunch.configure_logging(uuid)
    parent = roslaunch.parent.ROSLaunchParent(uuid, [(launch, options)], port=11432)
    try:
        parent.start()
        rospy.init_node('abb_packet_replay', disable_signals=True, anonymous=True)
        wait_until_ready()
        with gzip.open(args.packets, 'rt') as rows, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
            first = None
            for line in rows:
                if rospy.is_shutdown():
                    return
                row = json.loads(line)
                stamp = float(row['time'])
                if first is None:
                    first, start = stamp, time.monotonic()
                time.sleep(max(0., start+(stamp-first)-time.monotonic()))
                packet = row['packet']
                encoded = json.dumps(packet, separators=(',', ':')).encode()
                udp.sendto(encoded, ('127.0.0.1', 5010))
        time.sleep(.5)
        print('ABB 回放结束。', flush=True)
    finally:
        parent.shutdown()


if __name__ == '__main__':
    main()
