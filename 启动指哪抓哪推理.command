#!/bin/zsh
cd "$(dirname "$0")"
exec .venv-act/bin/python scripts/inference/run_act_unified_gui.py --mode v5_active_search
