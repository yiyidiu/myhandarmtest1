#!/usr/bin/env bash
# Exercise the same whole-arm command path using generated inputs only.
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")"
case "${1:-}" in allegro|shadow) profile="$1";; *) echo "用法  ./demo.sh allegro|shadow [--headless]" >&2;exit 2;; esac
if (( $# > 2 )) || [[ -n "${2:-}" && "$2" != --headless ]];then
  echo '只接受可选参数 --headless。' >&2
  exit 2
fi
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
input="$(env PYTHONPATH= /usr/bin/python3 -s examples/make_demo.py)"
shift
exec ./run.sh "$profile" --replay "$input" --no-recording "$@"
