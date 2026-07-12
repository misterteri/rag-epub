#!/usr/bin/env bash
# Fetch the public-domain corpus behind eval/golden_qa.json from Project Gutenberg.
# Files save as epub/<slug>.epub — the slug MUST match golden_qa.json `book` values,
# because legacy ingestion stores only file_name metadata.
# Idempotent: existing files are kept. Verification = ebooklib parse + size floor
# (NOT checksums: Gutenberg regenerates files; a hard failure below likely means a
# regenerated edition — re-check the ebook id page).
set -euo pipefail
cd "$(dirname "$0")"

declare -A SLUGS_IDS=(
  ["frankenstein"]=84
  ["tale-of-two-cities"]=98
  ["dorian-gray"]=174
  ["dracula"]=345
  ["pride-and-prejudice"]=1342
  ["sherlock-holmes"]=1661
  ["the-yellow-wallpaper"]=1952
  ["moby-dick"]=2701
)

PYBIN="${PYBIN:-python3}"
mkdir -p epub
for slug in "${!SLUGS_IDS[@]}"; do
  id="${SLUGS_IDS[$slug]}"
  out="epub/${slug}.epub"
  if [[ -s "$out" ]]; then
    echo "keep   $out (exists)"
  else
    url="https://www.gutenberg.org/ebooks/${id}.epub.noimages"
    echo "fetch  $out  <-  $url"
    curl -fsSL --retry 3 -A "rag-epub-demo/1.0 (educational RAG demo)" -o "$out" "$url"
    sleep 1  # be polite to Gutenberg
  fi
  size=$(stat -c%s "$out")
  if (( size < 50000 )); then
    echo "ERROR: $out is ${size}B (<50KB) — download broken?" >&2; exit 1
  fi
  "$PYBIN" - "$out" <<'EOF'
import sys, warnings
warnings.filterwarnings("ignore")
from ebooklib import epub
epub.read_epub(sys.argv[1])  # raises if not a valid EPUB
EOF
  echo "ok     $out (${size} bytes, parses)"
done
echo "corpus complete: $(ls epub/*.epub | wc -l) EPUBs in ./epub"
