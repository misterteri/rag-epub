#!/usr/bin/env bash
# Public repo clone -> HF Space misterteri/rag-epub. Mirrors rag-sql-dev's
# scripts/deploy_space.sh pattern, adapted to this project's runtime: the
# Space ships a PREBUILT vector index (space/index/, built dev-time by
# space/build_index.py) rather than rebuilding at startup, and its only
# runtime import outside space/ is the root-level rag_pipeline.py -- no
# agent/guard/pipeline package closure like rag-sql.
#
# Run this from a clone of the PUBLIC repo (github.com/misterteri/rag-epub),
# never from rag-epub-dev: the hosted Space must only ever be reachable from
# the curated, scrub-gated content pushed by scripts/release_public.sh.
#
# One-time setup, in THIS clone (a fresh public-repo checkout has no venv of
# its own -- .venv is gitignored and dev-repo-only):
#   python3 -m virtualenv -p /usr/bin/python3.11 .venv   # bare `python3.11 -m venv`
#                                                          # fails on some machines
#                                                          # (missing python3.11-venv);
#                                                          # virtualenv bundles its own
#                                                          # pip/setuptools and doesn't
#                                                          # need it
#   .venv/bin/pip install "huggingface_hub[cli]" -r space/requirements.txt
#   .venv/bin/hf auth login
# The Space misterteri/rag-epub must already exist (it does, on free CPU-Basic --
# this script deliberately never calls create_repo: see the upload step below for
# why) with its GEMINI_API_KEY secret already set in the HF UI.
set -euo pipefail
cd "$(dirname "$0")/.."

SPACE_ID="${SPACE_ID:-misterteri/rag-epub}"
PYBIN="${PYBIN:-python3}"
STAGING="$(mktemp -d)"
trap 'rm -rf "$STAGING"' EXIT

echo "== assemble staging tree (space/ flattened to root + the one runtime import closure) =="
cp space/README.md space/app.py space/build_index.py space/demo_guard.py \
   space/wiring_check.py space/requirements.txt "$STAGING/"
cp rag_pipeline.py "$STAGING/"
mkdir -p "$STAGING/index"
cp space/index/*.json "$STAGING/index/"
echo 'index/default__vector_store.json filter=lfs diff=lfs merge=lfs -text' > "$STAGING/.gitattributes"
find "$STAGING" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

echo "== path-hygiene gate (absolute build-machine paths baked into the persisted index) =="
# This exact leak class was caught live 2026-07-06 (security commit, dev history) --
# belt-and-suspenders here even though the public repo's own release gate already
# scrubs it before this script ever runs.
if grep -rlE "/home/[a-zA-Z0-9_.-]+" "$STAGING/index/" 2>/dev/null; then
  echo "ABORT: absolute /home/ path leaked into the index — nothing uploaded"
  exit 1
fi

echo "== wiring check (real index load + retrieve + rerank, no LLM call) =="
( cd "$STAGING" && "$PYBIN" wiring_check.py ) || { echo "ABORT: wiring check failed — nothing uploaded"; exit 1; }

echo "== upload to $SPACE_ID =="
# Deliberately NO create_repo() call, unlike rag-sql-dev's script: this Space
# already exists on the account's single free CPU-Basic slot. Calling
# create_repo (even with exist_ok=True) risks the same implicit-hardware-default
# trap that hit rag-sql (see that project's CLAUDE.md) if the kwargs ever drift
# from what's already configured. upload_folder() alone requires the repo to
# already exist -- if it doesn't, this fails loudly, which is the correct
# behavior (recreate it via the HF UI, don't let a script silently reconfigure
# hardware/tier).
"$PYBIN" -c "
from huggingface_hub import HfApi
api = HfApi()
url = api.upload_folder(repo_id='$SPACE_ID', repo_type='space', folder_path='$STAGING',
                         commit_message='deploy: $(date +%Y-%m-%d)')
print('uploaded:', url)
"
echo "deployed — verify via HfApi().get_space_runtime('$SPACE_ID').stage == 'RUNNING' (poll, don't grep logs), then a real gradio_client question."
