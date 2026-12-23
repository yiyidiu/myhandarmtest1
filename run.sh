#!/usr/bin/env bash
# One local Gazebo Classic instance. No hardware driver or network robot target.
set -eo pipefail
project="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
invoked_at="$PWD"
cd "$project"
usage() {
  cat <<'HELP'
./run.sh allegro|shadow                        实时遥操作并录制屏幕、相机观测和仿真反馈
./run.sh allegro|shadow --no-recording         不录制
./run.sh allegro|shadow --replay [录制目录、robot.bag 或 .jsonl.gz]
./run.sh allegro|shadow --replay --headless    无界面回放
--hand-view 放大初始手部视角   --fingers-only 固定臂腕   --prepare 构建并核对模型
现场用左手张开按 C 保持两秒，按 Q 退出。回放结束后用 Ctrl+C 退出。只连接本地 Gazebo。
HELP
}
export TELEOP_PROJECT="$project"
export ARM_MAX_DT=0.008  # at 250 Hz never replay more than two elapsed ticks
sim="$project/src/arm_hand_teleop"
case "${1:-}" in
  allegro)
    export TELEOP_NAMESPACE=/fr3_allegro TELEOP_LABEL="FR3 + Allegro" TELEOP_ACTIVE_DIGITS=4
    export TELEOP_BRINGUP="$project/src/fr3_allegro_sim/launch/bringup.launch"
    export US_WORLD="$project/src/fr3_allegro_sim/worlds/handarm_motion_only.world"
    view="0.93 -0.32 0.65 0 0.37 2.22";;
  shadow)
    export TELEOP_NAMESPACE=/ur10e_shadow TELEOP_LABEL="UR10e + Shadow" TELEOP_ACTIVE_DIGITS=5
    export TELEOP_BRINGUP="$project/src/ur10e_shadow/launch/bringup.launch"
    export US_WORLD="$project/src/ur10e_shadow/worlds/handarm_motion_only.world"
    view="1.16 -0.39 0.75 0 0.27 2.205";;
  -h|--help) usage; exit 0;;
  *) usage >&2; exit 2;;
esac
profile="$1"
shift
prepare=false
gui=true
mode=live
follow=true
close_up=false
record=auto
replay=""
export US_WRIST_OBSERVATION=baseline US_SHARED_DIGITS=false
export TELEOP_CAMERA_RESOLUTION="${TELEOP_CAMERA_RESOLUTION:-640x480}"
export US_RECORD_OBSERVATIONS="${US_RECORD_OBSERVATIONS:-true}" US_RECORD_RGBD=false
export US_RECORD_BUDGET_MINUTES="${US_RECORD_BUDGET_MINUTES:-2}"
while (( $# )); do
  case "$1" in
    --prepare) prepare=true ;;
    --replay)
      mode=replay
      if (( $# > 1 )) && [[ $2 != --* ]]; then replay="$2"; shift; fi ;;
    --record) record=true ;;
    --record-rgbd) record=true; export US_RECORD_RGBD=true ;;
    --no-recording) record=false ;;
    --headless) gui=false ;;
    --fingers-only) follow=false; close_up=true ;;
    --hand-view) close_up=true ;;
    --qb0) export US_WRIST_OBSERVATION=qb0 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "不支持参数 $1，请使用 --help 查看用法。" >&2; exit 2 ;;
  esac
  shift
done
if [[ $mode == replay && $US_RECORD_RGBD == true ]]; then
  echo '--record-rgbd 只用于实时相机。' >&2; exit 2
fi
if [[ $record == auto ]]; then
  if [[ $mode == live ]]; then record=true; else record=false; fi
fi
mkdir -p "$project/.runtime/ros/log" "$project/.runtime/cache" "$project/.runtime/gazebo-home/.gazebo"
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/unified-teleop-$UID.lock"
flock -n 9 || { echo '已有统一遥操作仿真实例，先结束原终端的运行。' >&2; exit 1; }
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$project/.runtime/cache"
export ROS_HOME="$project/.runtime/ros" ROS_LOG_DIR="$project/.runtime/ros/log"
unset ROS_HOSTNAME ROS_PACKAGE_PATH ROS_MASTER_URI GAZEBO_MASTER_URI ROS_WORKSPACE CMAKE_PREFIX_PATH ALLEGRO_TELEOP_PROJECT
unset US_RECORDING_DIRECTORY US_REPLAY_FILE TELEOP_OBSERVATION_DIRECTORY TELEOP_WRIST_DIAGNOSTICS_DIRECTORY TELEOP_RGBD_RECORDING_FILE
unset TELEOP_CONTROL_LAUNCH_PREFIX US_PHYSICS_CPUS US_RECORD_PREFIX US_VISION_CPUS
export PATH="/usr/bin:/bin:$PATH" PYTHONPATH="" LD_LIBRARY_PATH="/opt/ros/noetic/lib:/opt/ros/noetic/lib/x86_64-linux-gnu"
source /opt/ros/noetic/setup.bash --local
export ROS_MASTER_URI=http://127.0.0.1:11631 GAZEBO_MASTER_URI=http://127.0.0.1:11645
export ROS_IP=127.0.0.1 GAZEBO_IP=127.0.0.1 GAZEBO_MODEL_DATABASE_URI=""
export GAZEBO_MODEL_PATH="$project/src:/usr/share/gazebo-11/models"
unset UR_SHADOW_PROJECT US_SHARED_RECORDS US_HAND_MAPPING US_RECORDING_ROOT
if [[ $close_up == true ]]; then
  # Only the initial GUI camera changes. Keep the same robot and dynamics.
  sed '/<camera name="user_camera">/,/<\/camera>/s|<pose>.*</pose>|<pose>'"$view"'</pose>|' "$US_WORLD" > "$project/.runtime/hand_view.world"
  export US_WORLD="$project/.runtime/hand_view.world"
fi
if [[ $mode == live ]]; then
  export TELEOP_HAMER_PYTHON="${TELEOP_HAMER_PYTHON:-$HOME/anaconda3/envs/hamer_rtx2060/bin/python}"
  export TELEOP_MEDIAPIPE_PYTHON="${TELEOP_MEDIAPIPE_PYTHON:-$HOME/anaconda3/envs/mediapipe_env/bin/python}"
  export TELEOP_HAMER_ASSET_ROOT="$project/perception_hamer/_DATA"
  for src in "$TELEOP_HAMER_PYTHON" "$TELEOP_MEDIAPIPE_PYTHON" "$TELEOP_HAMER_ASSET_ROOT/hamer_ckpts/checkpoints/hamer.ckpt"; do
    [[ -r $src ]] || { echo "缺少实时依赖 $src" >&2; exit 1; }
  done
fi
source "$project/scripts/build.sh"
export TELEOP_CONTACT_LABELS
TELEOP_CONTACT_LABELS="$(/usr/bin/python3 "$project/retargeting/drive_model.py" "$profile")"
if [[ $prepare == true ]]; then
  echo "$TELEOP_LABEL 已构建，共用运动学和模型检查完成。"
  exit 0
fi
if [[ $mode == live || $gui == true || $record == true ]] && [[ -z "$DISPLAY" ]]; then
  echo '实时相机、Gazebo 界面和录屏都需要桌面。无桌面时可使用 --headless --replay。' >&2; exit 1
fi
export TELEOP_CONTROL_REFERENCE=mano-wrist-ring
source "$project/scripts/teleop_cpu_profile.sh"
echo "统一遥操作，$TELEOP_LABEL，$mode，仿真模式。"
launch=(roslaunch -p 11631 arm_hand_teleop fingers.launch gui:="$gui" source:="$mode" follow_wrist:="$follow")
if [[ $mode == replay ]]; then
  replay="${replay:-$HOME/handarm/results/unified-20261219/camera.jsonl.gz}"
  [[ $replay == /* ]] || replay="$invoked_at/$replay"
  [[ -r $replay ]] || { echo "无法读取相机录制 $replay" >&2; exit 2; }
  export US_REPLAY_FILE="$(realpath "$replay")"
  pairs=$(/usr/bin/python3 "$sim/scripts/replay_camera.py" --reference-pairs "$US_REPLAY_FILE")
  if [[ $pairs == 3 && $TELEOP_ACTIVE_DIGITS == 5 ]]; then export US_SHARED_DIGITS=true TELEOP_ACTIVE_DIGITS=4; echo '旧录制只有三对间隙，按四指共同部分回放，小指保持张开。'; fi
  launch+=(recording:="$US_REPLAY_FILE" shared_digits:="$US_SHARED_DIGITS")
fi
if [[ -n "$teleop_ros_cpus" ]]; then
  export TELEOP_CONTROL_LAUNCH_PREFIX="taskset -c $teleop_control_cpus"
  export US_VISION_CPUS="$teleop_inference_cpus" US_SIDECAR_CPUS="$teleop_sidecar_cpus" US_CAPTURE_CPUS="$teleop_capture_cpus"
  export US_PHYSICS_CPUS="$teleop_physics_cpus" US_RECORD_PREFIX="taskset -c $teleop_inference_cpus"
  launch=(taskset -c "$teleop_ros_cpus" "${launch[@]}")
fi
if [[ $record == true ]]; then
  exec /usr/bin/python3 "$project/scripts/record_session.py" "$mode" "${launch[@]}"
fi
export TELEOP_ROBOT_FEEDBACK_FILE="$(mktemp -d "$project/.runtime/session-XXXXXXXX")/robot_feedback.json"
exec "${launch[@]}"
