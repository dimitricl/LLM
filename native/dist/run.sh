#!/usr/bin/env bash
# Start the server (port 8080, localhost). Options: --port N, --host 0.0.0.0
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
if ! "$PYTHON" -c 'import ctypes; ctypes.CDLL("build/libtinyllm.dylib")' 2>/dev/null; then
  echo "Rebuilding the engine (needs the Command Line Tools: xcode-select --install) ..."
  bash build.sh
fi
exec "$PYTHON" -B server.py "$@"
