#!/usr/bin/env bash
set -eo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
usage() {
  cat <<'HELP'
./run.sh franka                            Franka FR3 + Allegro 四指，实时相机和录制
./run.sh abb [pouring|stacking|grasp|empty] ABB IRB120 + 三指手，实时相机和录制（默认倒水）
./run.sh franka --replay [--headless]       回放随附的四指控制输入
./run.sh abb --replay [--headless]          回放随附的三指控制示例
./run.sh franka --pinch-demo [--headless]   依次捏合食指、中指、无名指，再握拳和张开
./run.sh franka --prepare                  准备 Franka 实时依赖
./run.sh abb --prepare --mano FILE         准备 ABB 实时依赖
HELP
}
case "${1:-}" in
  franka)
    shift
    if [[ "${1:-}" == --pinch-demo ]]; then
      shift
      export FR3_REPLAY_FILE="$root/examples/franka-gestures.jsonl.gz"
      set -- --replay "$@"
    fi
    cd "$root/franka"
    exec ./run.sh "$@"
    ;;
  abb) shift ;;
  ''|-h|--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac
cd "$root/abb"
case "${1:-}" in
  --prepare) shift; exec bash scripts/setup_current_release.sh "$@" ;;
  --replay) shift; exec bash "$root/examples/run-abb-replay.sh" "$@" ;;
  -h|--help) usage; exit 0 ;;
  ''|pouring|stacking|grasp|empty)
    scene="${1:-pouring}"
    if (( $# )); then shift; fi
    if [[ ! -f devel/setup.bash || ! -f teleop_machine.env ]]; then
      echo '请先在总目录运行 ./run.sh abb --prepare --mano /路径/MANO_RIGHT.pkl' >&2
      exit 2
    fi
    exec bash "scripts/run_${scene}_observation.sh" "$@"
    ;;
  *) usage >&2; exit 2 ;;
esac
