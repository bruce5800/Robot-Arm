#!/bin/zsh
set -euo pipefail
cd "$(dirname "$0")"
exec "./.venv/bin/python" "scripts/collection/teleop_gui.py" --target-episodes 50
