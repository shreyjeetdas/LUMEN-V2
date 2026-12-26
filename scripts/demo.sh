#!/bin/bash
# Keep the demo separate even if a local .env points at another workspace.
set -euo pipefail
cd "$(dirname "$0")"/..
umask 077
root="$PWD/.cache/demo"
mkdir -p "$root"
export DATABASE_URL="sqlite:///$root/demo.db" DOCUMENT_DIRECTORY="$root/documents" CHROMA_DIRECTORY="$root/chroma"
export CLOUD_PROCESSING_ENABLED=false GROQ_API_KEY='' LLM_PROVIDER=retrieval
exec 8>"$root/demo.lock"
flock -n 8 || { echo "Demo already running"; exit 1; }
(
cd backend
.venv/bin/python - <<'PY'
from app.config import ROOT
from app.db import init, one, query
from app.library import process, queue

init()
for path in sorted((ROOT / "evaluation/sources").iterdir()):
    if query("select id from documents where filename=:name and active>0",name=path.name):
        continue
    jobs=query("select * from documents where filename=:name",name=path.name)
    if jobs:
        raise SystemExit(f"Check incomplete demo import of {path.name} in Knowledge Library")
    job=queue(path.name,path.read_bytes())
    process(one("select * from jobs where id=:id",id=job["id"]))
    if one("select status from jobs where id=:id",id=job["id"])["status"]!="ready":
        raise SystemExit("Demo import failed. Check make models.")
PY
)
echo 'Select Retrieval only. Try "What pressure does OR-492 tolerate?" or "Why are samples kept cold?"'
exec ./start.sh
