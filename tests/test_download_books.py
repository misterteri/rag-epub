"""The download script must cover exactly the books the golden set references,
saving each as <slug>.epub so legacy-ingest file_name metadata maps back to
golden `book` slugs."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def script_slugs():
    text = (ROOT / "download_books.sh").read_text()
    # lines like:  ["moby-dick"]=2701
    return set(re.findall(r'\["([a-z0-9-]+)"\]=\d+', text))


def golden_slugs():
    items = json.loads((ROOT / "eval" / "golden_qa.json").read_text())
    return {item["book"] for item in items}


def test_script_covers_every_golden_book():
    assert script_slugs() == golden_slugs()


def test_script_is_executable():
    assert (ROOT / "download_books.sh").stat().st_mode & 0o111
