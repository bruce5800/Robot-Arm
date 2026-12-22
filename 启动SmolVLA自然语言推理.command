#!/bin/zsh
cd "$(dirname "$0")"
exec .venv-act/bin/python scripts/inference/run_smolvla_gui.py --checkpoint runs/smolvla_multi_object/checkpoints/best
