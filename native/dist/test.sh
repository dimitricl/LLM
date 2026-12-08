#!/usr/bin/env bash
# Measure memory under real requests, then speed. Paste the whole output back.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
PORT=8765
sysctl -n machdep.cpu.brand_string
sw_vers -productVersion
"$PYTHON" --version
./run.sh --port $PORT >server.log 2>&1 &
trap 'kill $! 2>/dev/null || true' EXIT
SERVER=$!
for _ in $(seq 100); do curl -sf "localhost:$PORT/health" >/dev/null && break; sleep 0.2; done
ask() {
  curl -sf "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}],\"max_tokens\":$2,\"stream\":$3}"
}
echo "--- sample answers"
for question in "Bonjour !" "Combien font 45+12 ?" "Quelle est la capitale de l'Italie ?"; do
  echo "> $question"
  ask "$question" 80 false | "$PYTHON" -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])'
done
echo "--- 100 requests"
long=$(printf 'bateau %.0s' $(seq 400))
for i in $(seq 100); do
  if [ $((i % 10)) = 0 ]; then ask "$long" 256 true >/dev/null
  else ask "Raconte-moi une histoire numero $i." 100 $([ $((i % 2)) = 0 ] && echo true || echo false) >/dev/null; fi
done
footprint "$SERVER" | grep phys_footprint
kill "$SERVER"; wait "$SERVER" 2>/dev/null || true
echo "--- speed"
"$PYTHON" -B bench.py
