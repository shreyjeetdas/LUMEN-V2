#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export UV_CACHE_DIR=$PWD/.cache/uv UV_PYTHON_INSTALL_DIR=$PWD/.python npm_config_cache=$PWD/.cache/npm
export PATH="$PWD/.cache/node/node_modules/.bin:$PATH"
for cmd in uv npm node curl; do command -v "$cmd" >/dev/null || { echo "Missing $cmd. See README."; exit 1; }; done
if ! node -e 'if (+process.versions.node.split(".")[0]<22) process.exit(1)'; then
    npm install --prefix .cache/node --no-audit --save-exact node@22.24.0
fi
(cd backend && uv sync --locked)
(cd frontend && npm ci --no-audit)
echo "Dependencies installed. Run make models then ./start.sh"
