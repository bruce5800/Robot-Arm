#!/bin/zsh
cd "$(dirname "$0")"
exec .venv-act/bin/python scripts/inference/run_act_v5_wrist_only_gui.py --checkpoint runs/teleop_act_v5_wrist_delta/checkpoints/best
