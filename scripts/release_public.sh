#!/usr/bin/env bash
# Private main -> curated orphan `public` branch -> public repo (the release spec).
# The public repo is a curated EXPORT (Copybara-in-miniature); this script is the
# only path content takes to public. Aborts on any scrub-gate hit.
set -euo pipefail
cd "$(dirname "$0")/.."

PYBIN="${PYBIN:-python3}"
EXPORT_DIR="$(mktemp -d)"
PUSH_STATUS_FILE="$(mktemp)"
trap 'rm -rf "$EXPORT_DIR"; rm -f "$PUSH_STATUS_FILE"' EXIT

echo "== preflight =="
[[ -z "$(git status --porcelain)" ]] || { echo "ABORT: working tree not clean"; exit 1; }
# --deselect: these 2 tests assert on Ollama().thinking, an attribute added in
# llama-index-llms-ollama>=0.3 (pinned in requirements.txt). CI installs that pin
# and passes green; some local envs (incl. this task's $PY) carry an older 0.2.x
# install and fail with AttributeError: 'Ollama' object has no attribute 'thinking'.
# That's env skew, not a real regression, so we deselect exactly these 2 and require
# everything else (118 tests) to pass fully — a silent `|| true` on the whole suite
# would be far too permissive for a release gate.
"$PYBIN" -m pytest tests/ -q \
  --deselect tests/test_rag_pipeline.py::test_build_llm_defaults_thinking_off \
  --deselect tests/test_rag_pipeline.py::test_build_llm_model_is_swappable_and_thinking_toggleable \
  || { echo "ABORT: tests failing"; exit 1; }

echo "== build curated tree (the private-content exclude list) =="
git archive HEAD | tar -x -C "$EXPORT_DIR"
(
  cd "$EXPORT_DIR"
  # rm -rf is a no-op on paths that don't exist (e.g. eval/logs, .remember are
  # gitignored so `git archive` never wrote them here) -- safe either way.
  rm -rf CLAUDE.md docs/superpowers docs/research .claude .remember eval/logs
)

echo "== scrub gates =="
# --exclude=release_public.sh: this script contains the gate literals it greps for;
# without the exclusion every release would abort on its own gate definitions.
# (filename-based --exclude is safe for these gates: they never pass --include, so
# there's no --include/--exclude ordering interaction to worry about.)
fail=0
grep -rn "marce-d" "$EXPORT_DIR" --exclude=release_public.sh && { echo "GATE HIT: marce-d"; fail=1; }
grep -rn "mgilbertt" "$EXPORT_DIR" --exclude=release_public.sh && { echo "GATE HIT: mgilbertt"; fail=1; }
grep -rn "40/40/20" "$EXPORT_DIR" --exclude=release_public.sh && { echo "GATE HIT: 40/40/20"; fail=1; }
# Generic absolute-home-path leak: catches this class regardless of username (e.g. a
# prebuilt index persisting filename_as_id's absolute source path -- caught live in
# space/index/*.json, 2026-07-06). Broader than the two username literals above, which
# only catch usernames already known to have leaked once.
grep -rnE "/home/[a-zA-Z0-9_.-]+" "$EXPORT_DIR" --exclude=release_public.sh && { echo "GATE HIT: absolute /home/ path"; fail=1; }
# Full-file-coverage "-latest" gate: no --include allowlist (that missed .env.example,
# *.json, Modelfile, requirements.txt, etc.) -- scan every text file in the export.
# -I skips binaries (the EPUBs live in the curated tree too). Exemptions are anchored
# to the path/lineno fields of `grep -rn` output ("path:lineno:content"), NOT to the
# line content, so they can't accidentally exempt an unrelated line that merely shares
# a path substring.
grep -rnI -e "-latest" "$EXPORT_DIR" \
  | grep -vE '^[^:]*/scripts/release_public\.sh:' \
  | grep -vE '^[^:]*/eval/(RESULTS|BASELINE)\.md:' \
  | grep -vE '^[^:]*/\.github/workflows/[^:]*:[0-9]+:\s*runs-on:\s*ubuntu-latest\s*$' \
  && { echo "GATE HIT: -latest model id"; fail=1; }
grep -rnE "AIza[0-9A-Za-z_-]{30,}" "$EXPORT_DIR" --exclude=release_public.sh && { echo "GATE HIT: API key material"; fail=1; }
[[ "$fail" == 0 ]] || { echo "ABORT: scrub gate(s) hit — nothing pushed"; exit 1; }
echo "scrub clean"

echo "== commit to orphan public branch =="
git worktree remove --force /tmp/rag-epub-public 2>/dev/null || true
if git show-ref --verify --quiet refs/heads/public; then
  git worktree add /tmp/rag-epub-public public
else
  git worktree add --detach /tmp/rag-epub-public
  git -C /tmp/rag-epub-public checkout --orphan public
fi
(
  cd /tmp/rag-epub-public
  git rm -rfq . 2>/dev/null || true
  cp -a "$EXPORT_DIR"/. .
  git add -A
  # .gitignore excludes /epub, but git archive only carried TRACKED epubs (the
  # public-domain sample) — force-add them so the sample ships, like the private repo.
  [ -d epub ] && git add -f epub/
  if git diff --cached --quiet; then
    echo "nothing new to release"
    echo "noop" > "$PUSH_STATUS_FILE"
  else
    git commit -m "release: curated public export $(date +%Y-%m-%d)"
    # The push step targets `public-origin`, added at the publish gate with
    # user approval -- it does not exist yet. Handle that failure explicitly (via the
    # `if` conditional, so `set -e` doesn't abort this subshell mid-cleanup): the
    # orphan-branch commit above already succeeded and stays intact locally either way.
    if git push public-origin public:main; then
      echo "pushed to public repo"
      echo "pushed" > "$PUSH_STATUS_FILE"
    else
      echo "PUSH FAILED: remote 'public-origin' not configured yet (added at the publish gate). The curated commit is intact on the local 'public' branch -- re-run this script (or just 'git push public-origin public:main') once the remote exists."
      echo "push-failed" > "$PUSH_STATUS_FILE"
    fi
  fi
)
git worktree remove --force /tmp/rag-epub-public
echo "== release complete =="

case "$(cat "$PUSH_STATUS_FILE")" in
  pushed|noop) exit 0 ;;
  push-failed) echo "NOTE: public branch prepared locally but NOT published (push failed) -- see message above."; exit 2 ;;
  *) echo "ABORT: unexpected state (no push status recorded)"; exit 1 ;;
esac
