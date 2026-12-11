#!/bin/zsh
set -eu
ROOT="$(cd "$(dirname "$0")" && pwd)"
if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  echo "未找到项目虚拟环境，请先按 README.md 创建 .venv 并安装依赖。"
  read -r '?按回车退出…'
  exit 1
fi
cd "$ROOT"
exec "$ROOT/.venv/bin/python" "$ROOT/scripts/calibration/calibrate_student_range.py" "$@"
