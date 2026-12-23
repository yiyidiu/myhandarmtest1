#!/usr/bin/env python3
"""Safety gate and 50 Hz MoveIt Servo TwistStamped output adapter."""

import json
import threading
import time

import numpy as np
import rospy
import tf
from geometry_msgs.msg import TwistStamped
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger, TriggerResponse

from handarm_moveit_demo.msg import HandCommand
from handarm_moveit_demo.shared_teleop_core import (
    GroundSectorWorkspace, LatestCommandShaper,
    REAL_ROBOT_AUTHORIZATION_TOKEN,
    apply_ground_sector_workspace_boundary, apply_workspace_boundary,
    robot_output_allowed,
)


def three_axis_private_parameter(name, fallback):
    value = rospy.get_param("~{}".format(name), fallback)
    if isinstance(value, (int, float)):
        return [float(value)] * 3
    return value


class MoveItServoOutputAdapter:
    def __init__(self):
        self.config = rospy.get_param("/shared_teleop", {})
        self.future_tolerance_s = 0.02 if rospy.get_param("/use_sim_time", False) else 0.0
        limits = self.config.get("limits", {})
        safety = self.config.get("safety", {})
        frames = self.config.get("frames", {})
        topics = self.config.get("topics", {})
        workspace = self.config.get("workspace", {})
        self.mapping_profile_name = str(rospy.get_param(
            "~mapping_profile", "current_linear"))
        self.base_frame = frames.get("base", "base_link")
        self.workspace_mode = "AXIS_ALIGNED_BOX"
        self.ground_sector_workspace = None
        if self.mapping_profile_name in (
                "current_linear", "palm_axes_tool_zero", "palm_axes_base_translation",
                "whole_wrist_pose"):
            selected_workspace = workspace
        else:
            profile = self.config.get("mapping_profiles", {}).get(
                self.mapping_profile_name)
            if not isinstance(profile, dict):
                raise ValueError(
                    "unknown mapping profile {}".format(
                        self.mapping_profile_name))
            selected_workspace = profile.get("robot_workspace", {})
            if selected_workspace.get(
                    "model") != "FRONT_GROUND_CLIPPED_ELLIPSOID":
                raise ValueError("unsupported robot workspace model")
            self.workspace_mode = "FRONT_GROUND_CLIPPED_ELLIPSOID"
            self.ground_sector_workspace = GroundSectorWorkspace(
                selected_workspace.get("center_base_m"),
                selected_workspace.get("radii_m"),
                selected_workspace.get("minimum_forward_x_m"),
                selected_workspace.get("minimum_tool_z_m"),
                selected_workspace.get("utilization", 1.0),
                selected_workspace.get("boundary_margin_m", 0.0),
            )
        self.workspace_frame = selected_workspace.get(
            "reference_link", frames.get("servo_control", "tool0"))
        maximum_velocity = three_axis_private_parameter(
            "maximum_linear_velocity_mps",
            limits.get("maximum_linear_velocity_mps", [0.1]*3)) + \
            three_axis_private_parameter(
                "maximum_angular_velocity_radps",
                limits.get("maximum_angular_velocity_radps", [0.6]*3))
        maximum_acceleration = three_axis_private_parameter(
            "maximum_linear_acceleration_mps2",
            limits.get("maximum_linear_acceleration_mps2", [2.0]*3)) + \
            three_axis_private_parameter(
                "maximum_angular_acceleration_radps2",
                limits.get("maximum_angular_acceleration_radps2", [12.0]*3))
        self.shaper = LatestCommandShaper(
            maximum_velocity, maximum_acceleration,
            safety.get("input_timeout_s", 0.09),
            safety.get("timeout_zero_deadline_s", 0.15),
        )
        self.workspace_lower = selected_workspace.get(
            "minimum_base_m", [0.15, -0.55, 0.05])
        self.workspace_upper = selected_workspace.get(
            "maximum_base_m", [0.75, 0.55, 0.85])
        self.workspace_margin = float(selected_workspace.get(
            "soft_margin_m", 0.05))
        self.simulation = bool(rospy.get_param("~simulation", True))
        self.enable_robot = bool(rospy.get_param("~enable_robot", False))
        self.authorization = str(rospy.get_param("~robot_authorization", ""))
        self.calibration_confirmed = bool(rospy.get_param(
            "~calibration_confirmed", safety.get("real_calibration_confirmed", False)))
        self.output_allowed = robot_output_allowed(
            self.simulation, self.enable_robot,
            self.calibration_confirmed, self.authorization)
        self.listener = tf.TransformListener()
        self.lock = threading.Lock()
        self.geometry_feedback = ({}, -float("inf"))
        self.geometric_filter = bool(rospy.get_param("~geometric_recovery_filter", False))
        self.estop_signal = False
        self.estop_latched = bool(safety.get("emergency_stop_latched", False))
        self.last_tick = None
        self.tick_lock = threading.Lock()
        self.last_command_received = -float("inf")
        self.last_logged_reasons = None
        self.shutting_down = False
        self.actual_publisher = rospy.Publisher(
            topics.get("servo_twist", "/servo_server/delta_twist_cmds"),
            TwistStamped, queue_size=1)
        self.monitor_publisher = rospy.Publisher(
            topics.get("safe_twist", "/shared_teleop/safe_twist"),
            TwistStamped, queue_size=1)
        self.diagnostics = rospy.Publisher(
            topics.get("output_diagnostics", "/shared_teleop/output_diagnostics"),
            String, queue_size=1)
        rospy.Subscriber(rospy.get_param(
                             "~command_input_topic",
                             topics.get("assisted_command", "/shared_teleop/assisted_command")),
                         HandCommand, self.command_callback, queue_size=1)
        rospy.Subscriber("/shared_teleop/geometric_filter_diagnostics", String,
                         self.geometry_callback, queue_size=1)
        if self.geometric_filter:
            self.shaped_publisher = rospy.Publisher(
                "/shared_teleop/shaped_command", HandCommand, queue_size=1)
            rospy.Subscriber("/shared_teleop/geometrically_limited_command",
                             HandCommand, self.checked_command_callback, queue_size=1)
        rospy.Subscriber(topics.get("emergency_stop", "/shared_teleop/emergency_stop"),
                         Bool, self.estop_callback, queue_size=1)
        rospy.Service("/shared_teleop/reset_emergency_stop", Trigger, self.reset_estop)
        rate = float(self.config.get("control", {}).get("rate_hz", 50.0))
        self.timer = rospy.Timer(rospy.Duration(1.0/rate), self.tick)
        rospy.on_shutdown(self.halt)
        if self.simulation:
            rospy.logwarn("Servo output enabled for simulation only; enable_robot=%s is ignored", self.enable_robot)
        elif not self.output_allowed:
            rospy.logwarn("REAL ROBOT OUTPUT HARD-DISABLED: enable_robot, measured calibration, and exact authorization token are required")
        else:
            rospy.logwarn("REAL ABB OUTPUT ENABLED BY EXPLICIT AUTHORIZATION")

    @staticmethod
    def vector(message):
        return [message.twist.linear.x, message.twist.linear.y, message.twist.linear.z,
                message.twist.angular.x, message.twist.angular.y, message.twist.angular.z]

    def command_callback(self, message):
        try:
            with self.lock:
                velocity = np.asarray(self.vector(message), dtype=float)
                feedback, received = self.geometry_feedback
                if message.valid and time.monotonic() - received <= 0.10:
                    approved = np.asarray(feedback.get("approved_velocity", []))
                    if approved.shape == (6,) and np.dot(approved, velocity) > 0.0:
                        gain = float(np.clip(feedback.get("retreat_gain", 1.0), 1.0, 5.0))
                        # This extra retreat request still passes the normal
                        # norm/acceleration limits and the final geometry gate.
                        # Compensate only components approved as an escape.
                        # Scaling the blocked rotation as well stored a large
                        # angular request that burst through at release.
                        escaping = (approved * velocity > 1e-9)
                        velocity[escaping] *= gain
                        if gain > 1.0:
                            # These conservative caps apply to boosted escape
                            # requests. Ordinary following already has its
                            # configured limits; clipping it here silently
                            # overrode the FR3 profile on every feedback tick.
                            for part, cap in ((slice(0, 3), .30), (slice(3, 6), 2.0)):
                                velocity[part] *= min(1.0, cap / max(1e-12, np.linalg.norm(velocity[part])))
                    strongly_limited = (feedback.get("singularity_limited") is True or
                                        feedback.get("joint_limit_limited") is True)
                    measured = np.asarray(feedback.get("measured_velocity", [float("inf")] * 6))
                    for component, key in ((slice(0, 3), "translation_limited"),
                                           (slice(3, 6), "rotation_limited")):
                        stopped = (measured.shape == (6,) and
                                   np.linalg.norm(measured[component]) <
                                   (0.005 if component.start == 0 else np.deg2rad(5.0)))
                        if ((strongly_limited or feedback.get(key) is True) and
                                stopped and
                                np.dot(self.shaper.output[component], velocity[component]) <= 0.0):
                            # A blocked approach was never executed at the
                            # shaper's stored speed. Do not ramp through that
                            # obsolete approach when the operator reverses.
                            # The retreat itself still accelerates from zero.
                            self.shaper.output[component] = 0.0
                self.shaper.update(velocity, message.header.stamp.to_sec(), message.valid)
                self.last_command_received = time.monotonic()
            self.tick(None)
        except Exception as exc:
            rospy.logwarn_throttle(1.0, "Servo command rejected: %s", exc)

    def geometry_callback(self, message):
        try:
            self.geometry_feedback = (json.loads(message.data), time.monotonic())
        except (TypeError, ValueError):
            pass

    def checked_command_callback(self, message):
        if self.shutting_down or rospy.is_shutdown():
            return
        age = (rospy.Time.now() - message.header.stamp).to_sec()
        # Match the geometry guard's bounded /clock delivery tolerance. Wall
        # clock operation still rejects future stamps; stale data stays stale.
        velocity = np.asarray(self.vector(message), dtype=float)
        with self.lock:
            estopped = self.estop_latched
        if (estopped or not message.valid or not -self.future_tolerance_s <= age <= 0.15 or
                not np.all(np.isfinite(velocity))):
            velocity[:] = 0.0
        final = self.make_message(velocity, message.header.stamp)
        self.monitor_publisher.publish(final)
        if self.output_allowed:
            self.actual_publisher.publish(final)

    def estop_callback(self, message):
        with self.lock:
            newly_latched = bool(message.data) and not self.estop_latched
            self.estop_signal = bool(message.data)
            if self.estop_signal:
                self.estop_latched = True
        if newly_latched:
            rospy.logerr("Emergency stop latched; Servo command forced to zero")

    def reset_estop(self, _request):
        with self.lock:
            if self.estop_signal:
                return TriggerResponse(False, "cannot reset while emergency_stop input is true")
            self.estop_latched = False
        return TriggerResponse(True, "emergency stop latch reset")

    def make_message(self, velocity, stamp=None):
        message = TwistStamped()
        message.header.stamp = rospy.Time.now() if stamp is None else stamp
        message.header.frame_id = self.base_frame
        (message.twist.linear.x, message.twist.linear.y, message.twist.linear.z,
         message.twist.angular.x, message.twist.angular.y, message.twist.angular.z) = velocity
        return message

    def tick(self, event):
        if self.shutting_down or rospy.is_shutdown():
            return
        # Fresh commands drive shaping/output immediately. The timer remains
        # a watchdog when upstream is silent, using the same source age and
        # acceleration limits; it must not race an input-triggered output.
        if event is not None and time.monotonic()-self.last_command_received < 0.03:
            return
        with self.tick_lock:
            self.publish_shaped_command()

    def publish_shaped_command(self):
        if self.shutting_down or rospy.is_shutdown():
            return
        began = time.perf_counter()
        now_stamp = rospy.Time.now()
        now = now_stamp.to_sec()
        dt = 0.0 if self.last_tick is None else max(0.0, now-self.last_tick)
        self.last_tick = now
        with self.lock:
            shaped = self.shaper.tick(now)
            estopped = self.estop_latched
        velocity = shaped.velocity.copy()
        reasons = [] if shaped.reason == "NONE" else [shaped.reason]
        try:
            position, _ = self.listener.lookupTransform(
                self.base_frame, self.workspace_frame, rospy.Time(0))
            if self.ground_sector_workspace is None:
                velocity[:3], workspace_reasons = apply_workspace_boundary(
                    position, velocity[:3], self.workspace_lower,
                    self.workspace_upper, self.workspace_margin)
            else:
                velocity[:3], workspace_reasons = (
                    apply_ground_sector_workspace_boundary(
                        position, velocity[:3],
                        self.ground_sector_workspace,
                        self.workspace_margin))
            reasons.extend(workspace_reasons)
        except Exception as exc:
            velocity[:] = 0.0
            reasons.append("WORKSPACE_TF_UNAVAILABLE")
            rospy.logwarn_throttle(1.0, "Workspace TF unavailable, fail-closed: %s", exc)
        if estopped:
            velocity[:] = 0.0
            reasons.append("EMERGENCY_STOP_LATCHED")
        message = self.make_message(velocity, now_stamp)
        if self.geometric_filter:
            candidate = HandCommand()
            candidate.header = message.header
            candidate.twist = message.twist
            candidate.valid = shaped.valid and not estopped and "WORKSPACE_TF_UNAVAILABLE" not in reasons
            self.shaped_publisher.publish(candidate)
        else:
            self.monitor_publisher.publish(message)
            if self.output_allowed:
                self.actual_publisher.publish(message)
        process_ms = (time.perf_counter()-began)*1000.0
        self.diagnostics.publish(String(data=json.dumps({
            "stamp": now, "source_input_age_s": shaped.input_age_s,
            "actual_loop_hz": 0.0 if dt <= 0.0 else 1.0/dt,
            "processing_ms": process_ms, "valid": shaped.valid and not estopped,
            "output_allowed": self.output_allowed, "simulation": self.simulation,
            "enable_robot": self.enable_robot, "reasons": reasons or ["NONE"],
            "mapping_profile": self.mapping_profile_name,
            "workspace_mode": self.workspace_mode,
            "velocity": velocity.tolist(),
            "velocity_stage": "BEFORE_FINAL_GEOMETRY_CHECK" if self.geometric_filter else "FINAL_OUTPUT",
        }, separators=(",", ":"))))
        reason_key = tuple(reasons)
        if reason_key != self.last_logged_reasons:
            if reasons:
                rospy.logwarn("Servo safety status changed: %s",
                              ",".join(reasons))
            elif self.last_logged_reasons:
                rospy.loginfo("Servo safety status recovered: NONE")
            self.last_logged_reasons = reason_key

    def halt(self):
        self.shutting_down = True
        self.timer.shutdown()
        if not self.output_allowed:
            return
        zero = self.make_message(np.zeros(6))
        for _ in range(4):
            self.actual_publisher.publish(zero)
            # The simulator clock can already be stopped during shutdown.
            time.sleep(0.01)


def main():
    rospy.init_node("moveit_servo_output_adapter")
    MoveItServoOutputAdapter()
    rospy.spin()


if __name__ == "__main__":
    main()
