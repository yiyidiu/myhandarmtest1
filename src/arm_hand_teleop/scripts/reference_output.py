#!/usr/bin/env python3
"""Adapt the guarded joint reference to the Gazebo trajectory controller."""
import os
import threading

import rospy
import tf
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float64MultiArray
from tf.transformations import quaternion_from_matrix, quaternion_matrix
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


def main():
    rospy.init_node('arm_reference_output')
    ns = os.environ['TELEOP_NAMESPACE']
    period = rospy.get_param('/arm_trajectory_period_s')
    joints = rospy.get_param(ns + '/arm_controller/joints')
    arm = rospy.Publisher(ns + '/arm_controller/command', JointTrajectory, queue_size=1)
    palm = rospy.Publisher(ns + '/palm_target', PoseStamped, queue_size=1)
    # Subscriber threads can still enter the callback while ROS closes
    # publishers. Drain a pending send in the client shutdown hook, before
    # ROS unregisters either topic. Keep normal publish errors visible.
    output_lock = threading.Lock()
    enabled = True

    def stop_output():
        nonlocal enabled
        with output_lock:
            enabled = False

    def send(publisher, message):
        with output_lock:
            if enabled:
                publisher.publish(message)

    rospy.on_shutdown(stop_output)
    listener = tf.TransformListener()
    rate = rospy.Rate(10)
    while not rospy.is_shutdown() and not rospy.get_param(ns + '/ready', False):
        rate.sleep()
    if rospy.is_shutdown():
        return

    def publish_arm(message):
        count = len(joints)
        if len(message.data) != 2 * count:
            return
        # Position and signed velocity come from the same guarded integration step.
        point = JointTrajectoryPoint(positions=message.data[:count], velocities=message.data[count:],
                                     time_from_start=rospy.Duration(period))
        send(arm, JointTrajectory(joint_names=joints, points=[point]))

    tool_to_palm = None

    def publish_palm(target):
        nonlocal tool_to_palm
        if tool_to_palm is None:
            try:
                offset, rotation = listener.lookupTransform('tool0', 'palm_tcp', rospy.Time(0))
            except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException) as exc:
                rospy.logwarn_throttle(2., '等待机械腕到掌心的固定变换 %s', exc)
                return
            tool_to_palm = quaternion_matrix(rotation)
            tool_to_palm[:3, 3] = offset
        p, q = target.pose.position, target.pose.orientation
        base_to_tool = quaternion_matrix((q.x, q.y, q.z, q.w))
        base_to_tool[:3, 3] = (p.x, p.y, p.z)
        base_to_palm = base_to_tool @ tool_to_palm
        out = PoseStamped()
        out.header.stamp = target.header.stamp
        out.header.frame_id = 'base_link'
        out.pose.position.x, out.pose.position.y, out.pose.position.z = base_to_palm[:3, 3]
        rotation = out.pose.orientation
        rotation.x, rotation.y, rotation.z, rotation.w = quaternion_from_matrix(base_to_palm)
        send(palm, out)

    rospy.Subscriber('/egm_position_reference/command_state', Float64MultiArray, publish_arm,
                     queue_size=1, tcp_nodelay=True)
    rospy.Subscriber('/shared_teleop/pose_target', PoseStamped, publish_palm, queue_size=1)
    rospy.spin()


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
