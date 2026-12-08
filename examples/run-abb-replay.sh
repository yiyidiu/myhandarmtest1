#!/usr/bin/env bash
# Build only the frozen ABB ROS workspace. Hardware-free playback uses its live UDP adapter.
set -eo pipefail
demo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$demo")"
cd "$root/abb"
case "${1:-}" in -h|--help) echo './run.sh abb --replay [--headless] [--packets FILE.jsonl.gz]'; exit 0 ;; esac
if [[ "${FR3_SKIP_SYSTEM_INSTALL:-false}" != true ]]; then
  bash "$root/franka/scripts/fr3_system.sh" replay false
fi
unset CMAKE_PREFIX_PATH ROS_PACKAGE_PATH PYTHONPATH LD_LIBRARY_PATH
source /opt/ros/noetic/setup.bash
[[ -e src/CMakeLists.txt ]] || catkin_init_workspace src
catkin_make -DCMAKE_BUILD_TYPE=Release -DPYTHON_EXECUTABLE=/usr/bin/python3 -j"${ROS_BUILD_JOBS:-3}" -l"${ROS_BUILD_JOBS:-3}"
source devel/setup.bash
export ROS_MASTER_URI=http://127.0.0.1:11432 GAZEBO_MASTER_URI=http://127.0.0.1:11446
export ROS_IP=127.0.0.1 GAZEBO_IP=127.0.0.1 GAZEBO_MODEL_DATABASE_URI=""
unset ROS_HOSTNAME
export TELEOP_HAND_BACKEND=hamer TELEOP_CONTROL_REFERENCE=mano-wrist-ring TELEOP_WRIST_DEPTH_MODE=palm-skin
export TELEOP_MAPPING_PROFILE=whole_wrist_pose TELEOP_SELF_DETOUR=true OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec /usr/bin/python3 "$demo/replay_abb.py" "$@"
