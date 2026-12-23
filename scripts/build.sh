#!/usr/bin/env bash
# Source this file after ROS Noetic. Build once in this checkout only.
set -eo pipefail
build_target() {
  local src="$project/src/$1" dir="$project/.build/$2"
  shift 2
  if [[ ! -f "$dir/CMakeCache.txt" || "$src/CMakeLists.txt" -nt "$dir/CMakeCache.txt" ]]; then
    cmake -S "$src" -B "$dir" -DCMAKE_BUILD_TYPE=Release -DCATKIN_ENABLE_TESTING=OFF -DPYTHON_EXECUTABLE=/usr/bin/python3 >/dev/null
  fi
  cmake --build "$dir" --parallel "${TELEOP_BUILD_JOBS:-1}" --target "$@" >/dev/null
}
build_target arm_hand_teleop geometry surface_distance arm_hand_teleop_hw handarm_gui_render_rate_limiter_plugin
build_target allegro_finger_teleop housing fr3_arm_clearance
build_target handarm_moveit_demo core full_robot_self_collision_guard
source "$project/.build/core/devel/setup.bash" --extend
# pluginlib resolves the ROS hardware interface via the package prefixes.
source "$project/.build/geometry/devel/setup.bash" --extend
export ROS_PACKAGE_PATH="$project/src:/opt/ros/noetic/share"
libpaths="$project/.build/geometry/devel/lib:$project/.build/housing/devel/lib"
export GAZEBO_PLUGIN_PATH="$libpaths:/opt/ros/noetic/lib"
export LD_LIBRARY_PATH="$libpaths:$LD_LIBRARY_PATH"
export PYTHONPATH="$project/retargeting:$project/src/allegro_finger_teleop/scripts:$PYTHONPATH"
