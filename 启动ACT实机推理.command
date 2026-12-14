#!/bin/zsh
set -euo pipefail
cd "$(dirname "$0")"
exec "./.venv-act/bin/python" "scripts/inference/run_act_real_gui.py" --checkpoint "runs/teleop_act_50ep_v3_hybrid/checkpoints/latest"
