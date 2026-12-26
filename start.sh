#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/.cache/node/node_modules/.bin:$PATH"
umask 077
for dep in node curl flock; do command -v "$dep" >/dev/null || { echo "Missing $dep"; exit 1; }; done
test -x backend/.venv/bin/python && test -x frontend/node_modules/.bin/vite || { echo 'Run make setup first'; exit 1; }
source backend/.venv/bin/activate
mkdir -p data
exec 9>data/start.lock
flock -n 9 || { echo 'LUMEN already running'; exit 1; }
python - <<'PY'
import socket
for port in (8000,5173):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        try: s.bind(('127.0.0.1',port))
        except OSError: raise SystemExit(f'Port {port} unavailable')
PY
rm -f data/stop
children=()
cleanup() {
  for child in "${children[@]}"; do kill "$child" 2>/dev/null || true; done
  wait || true
}
trap cleanup EXIT
trap 'exit 0' TERM INT
(cd backend && exec python -m uvicorn app.main:app --host 127.0.0.1 --no-access-log) &
children+=($!)
(cd frontend && exec node node_modules/vite/bin/vite.js --host 127.0.0.1 --strictPort --port 5173) &
children+=($!)
for i in {1..120}; do
  for child in "${children[@]}"; do kill -0 "$child" || exit 1; done
  if curl -fs http://127.0.0.1:8000/api/v1/readiness && curl -fs http://127.0.0.1:5173 >/dev/null; then
    echo
    curl -fs http://127.0.0.1:8000/api/v1/models
    echo
    echo 'LUMEN http://127.0.0.1:5173   API http://127.0.0.1:8000/docs'
    while ! test -f data/stop; do
      for child in "${children[@]}"; do kill -0 "$child" || exit 1; done
      sleep 1
    done
    exit 0
  fi
  sleep 1
done
echo 'Startup timed out'
exit 1
