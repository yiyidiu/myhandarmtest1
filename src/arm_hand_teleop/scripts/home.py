#!/usr/bin/env python3
"""Check the actual arm, available wrist axes and all hand joints before enabling teleoperation."""
from math import isfinite, radians
import sys
import os
import time

import actionlib
import rospy
from actionlib_msgs.msg import GoalStatus
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryGoal, FollowJointTrajectoryResult, JointTolerance, JointTrajectoryControllerState
from controller_manager import controller_manager_interface as manager
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from trajectory_msgs.msg import JointTrajectoryPoint


NS = os.environ["TELEOP_NAMESPACE"]


def connect(name):
    base = NS + "/" + name + "_controller"
    # An action server can exist before its controller starts, while physics is still paused.
    rospy.wait_for_message(base + "/state", JointTrajectoryControllerState, timeout=40)
    client = actionlib.SimpleActionClient(base + "/follow_joint_trajectory", FollowJointTrajectoryAction)
    if not client.wait_for_server(rospy.Duration(35)):
        raise RuntimeError("控制器未就绪 " + base)
    return client, rospy.get_param(base + "/joints")


def wait_for_home(targets, end_stamp):
    """Accept a settled Gazebo arm and hand from measured joints before enabling teleop."""
    wanted, tolerance = {}, {}
    for (_client, names), angles in targets:
        wanted.update(zip(names, angles))
        tolerance.update((name, radians(.25 if name in targets[0][0][1] else .40)) for name in names)
    deadline = time.monotonic() + 36
    first, previous, anchor = None, None, {}
    worst = "等待关节反馈"
    while not rospy.is_shutdown() and time.monotonic() < deadline:
        for (client, _), _angles in targets:
            status = client.get_state()
            if status in (GoalStatus.PENDING, GoalStatus.ACTIVE, GoalStatus.SUCCEEDED):
                continue
            result = client.get_result()
            if status != GoalStatus.ABORTED or result is None or result.error_code != FollowJointTrajectoryResult.GOAL_TOLERANCE_VIOLATED:
                raise RuntimeError("回初始位的轨迹中断 " + client.get_goal_status_text())
        try:
            msg = rospy.wait_for_message(NS + "/joint_states", JointState, timeout=.5)
        except rospy.ROSInterruptException:
            raise
        except rospy.ROSException:
            first = None
            continue
        stamp = msg.header.stamp.to_sec()
        q = dict(zip(msg.name, msg.position))
        if (stamp < end_stamp or not 0 <= rospy.Time.now().to_sec() - stamp <= .15
                or any(name not in q or not isfinite(q[name]) for name in wanted)):
            first = None
            continue
        worst = max(wanted, key=lambda name: abs(q[name] - wanted[name]) / tolerance[name])
        if abs(q[worst] - wanted[worst]) > tolerance[worst]:
            first = None
            continue
        if (first is None or not 0 < stamp - previous < .15
                or any(abs(q[n] - anchor[n]) > radians(.12) for n in wanted)):
            first, anchor = stamp, q
        previous = stamp
        if stamp - first >= .40:
            return
    if rospy.is_shutdown():
        raise rospy.ROSInterruptException("ROS shutdown during homing")
    raise RuntimeError("仿真臂手未在初始位持续稳定，检查关节 " + worst)


def install_ground():
    # Gazebo's plane is at world z=0. Cover the whole reachable volume
    # beneath it. The fixed base is outside the moving collision group.
    ground = CollisionObject(id="teleop_ground", operation=CollisionObject.ADD)
    ground.header.frame_id = "world"
    ground.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[6., 6., 3.])]
    pose = Pose()
    pose.orientation.w = 1.
    pose.position.z = -1.5
    ground.primitive_poses = [pose]
    scene = PlanningScene(is_diff=True)
    scene.robot_state.is_diff = True
    scene.world.collision_objects = [ground]
    rospy.wait_for_service("/apply_planning_scene", timeout=30.)
    apply_scene = rospy.ServiceProxy("/apply_planning_scene", ApplyPlanningScene)
    if not apply_scene(scene).success:
        raise RuntimeError("无法将仿真地面写入碰撞检查场景")


def main():
    rospy.init_node("robot_home")
    # The simulator owns these controllers. Load all of them and switch
    # them on together once. A resident spawner would try to unload them
    # over ROS after Gazebo has already stopped its service thread.
    names = ["joint_state_controller", "arm_controller", "hand_controller"]
    rospy.wait_for_service("controller_manager/load_controller", timeout=40.)
    rospy.wait_for_service("controller_manager/switch_controller", timeout=40.)
    if not all(manager.load_controller(name) for name in names) or not manager.start_controllers(names):
        raise RuntimeError("整机反馈或轨迹控制器启动失败")
    arm, hand = connect("arm"), connect("hand")
    if rospy.get_param("~prepare_scene", False):
        install_ground()
    targets = [(arm, rospy.get_param(NS + "/ready_arm")), (hand, rospy.get_param(NS + "/open_hand"))]
    rospy.loginfo("等待机械臂、手腕和手指在初始位稳定")
    start = rospy.Time.now() + rospy.Duration(.12)
    for (client, names), angles in targets:
        goal = FollowJointTrajectoryGoal()
        goal.trajectory.header.stamp = start
        goal.trajectory.joint_names = names
        goal.goal_tolerance = [JointTolerance(name=n, position=radians(.12)) for n in names]
        goal.goal_time_tolerance = rospy.Duration(25.)
        goal.trajectory.points = [JointTrajectoryPoint(positions=angles, velocities=[0.] * len(names),
                                                      time_from_start=rospy.Duration(2.8))]
        client.send_goal(goal)
    wait_for_home(targets, start.to_sec() + 2.8)
    rospy.set_param(NS + "/ready", True)
    rospy.loginfo("整机张手位已稳定")


if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        pass
    except (RuntimeError, rospy.ROSException, rospy.ServiceException) as error:
        if not rospy.is_shutdown():
            rospy.set_param(NS + "/homing_error", str(error))
            rospy.logerr(str(error))
            sys.exit(1)
