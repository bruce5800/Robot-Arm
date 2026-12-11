#!/bin/zsh
set -eu
ROOT="$(cd "$(dirname "$0")" && pwd)"
if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  echo "请先创建项目虚拟环境并安装 requirements-training.txt。"
  read -r '?按回车退出…'
  exit 1
fi
cd "$ROOT"
# Default config runs 8-sample / 200-step offline overfit, not full training.
exec "$ROOT/.venv/bin/python" "$ROOT/scripts/training/train_bc.py" "$@"
