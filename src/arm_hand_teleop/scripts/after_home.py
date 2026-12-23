#!/usr/bin/env python3
"""Do not preempt the simulator's homing trajectory during controller startup."""
import os
import subprocess
import sys
import time
import rospy

def pin_gazebo_physics():
    if os.environ.get("US_PHYSICS_CPUS"):
        script = os.path.join(os.environ["TELEOP_PROJECT"], "scripts", "teleop_cpu_profile.sh")
        subprocess.run(["bash", "-c", 'source "$1"; teleop_physics_cpus="$2"; teleop_pin_gazebo_physics',
                        "arm_hand", script, os.environ["US_PHYSICS_CPUS"]], check=True)


def main():
    rospy.init_node("wait_for_home", anonymous=True, argv=[sys.argv[0]], disable_signals=True)
    arguments = sys.argv[1:]
    ready = os.environ["TELEOP_NAMESPACE"] + "/ready"
    if arguments[0] == "--fingers":
        arguments = arguments[1:]
        ready = os.environ["TELEOP_NAMESPACE"] + "/fingers_ready"
    while not rospy.is_shutdown() and not rospy.get_param(ready, False):
        time.sleep(.1)
    if not rospy.is_shutdown():
        if ready.endswith("fingers_ready"):
            pin_gazebo_physics()
        os.execvp(arguments[0], arguments)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, rospy.ROSInterruptException):
        pass
