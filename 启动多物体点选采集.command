#!/bin/zsh
set -euo pipefail
cd "$(dirname "$0")"
exec "./.venv/bin/python" "scripts/collection/teleop_gui.py" --multi-object --target-episodes 60 --output-dir "data/teleop_multi_object"
