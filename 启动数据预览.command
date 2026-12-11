#!/bin/zsh
set -eu
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
echo '浏览器打开 http://127.0.0.1:8780/ 查看采集记录；Ctrl+C关闭服务。'
exec "$ROOT/.venv/bin/python" "$ROOT/scripts/preview/serve_data_preview.py" "$@"
