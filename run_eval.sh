#!/usr/bin/env bash
# Run the RAGAS eval, tee-ing full output (config, tqdm progress, metrics) to a durable,
# timestamped log under eval/logs/ so a run is visible live AND retained for later:
#   live view : tail -f eval/logs/<newest>.log
#   past runs : ls -t eval/logs/
# RESULTS.md stays the tracked one-row-per-run summary; these logs are the full transcript.
#
# Usage (activate conda first, per CLAUDE.md):
#   RAG_RUN_LABEL="expA top_k=40" RAG_TOP_K=40 ./run_eval.sh
set -euo pipefail

mkdir -p eval/logs
label="${RAG_RUN_LABEL:-run}"
slug=$(printf '%s' "$label" | tr -c 'A-Za-z0-9' '-' | tr -s '-' | sed 's/^-//; s/-$//' | cut -c1-40)
ts=$(date +%Y%m%d-%H%M%S)
log="eval/logs/${ts}-${slug:-run}.log"

echo "logging to $log"
# stdbuf keeps tqdm flushing so `tail -f` updates in real time; falls back if unavailable.
if command -v stdbuf >/dev/null 2>&1; then
  stdbuf -oL -eL python evaluate.py 2>&1 | tee "$log"
else
  python evaluate.py 2>&1 | tee "$log"
fi
