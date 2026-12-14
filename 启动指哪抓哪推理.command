#!/bin/zsh
set -euo pipefail
cd "$(dirname "$0")"
exec "./.venv-act/bin/python" "scripts/inference/run_act_v4_multi_gui.py"
