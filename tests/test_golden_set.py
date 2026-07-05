import json
from collections import Counter

GOLDEN = "eval/golden_qa.json"
BOOKS = {
    "dorian-gray", "dracula", "frankenstein", "moby-dick",
    "pride-and-prejudice", "sherlock-holmes", "tale-of-two-cities",
    "the-yellow-wallpaper",
}

# Size-weighted floor per book (short-story Yellow Wallpaper capped low; big
# novels carry more). The set must hit 100 total with at least this many per book.
MIN_PER_BOOK = {
    "moby-dick": 16,
    "dracula": 15,
    "tale-of-two-cities": 14,
    "pride-and-prejudice": 13,
    "sherlock-holmes": 13,
    "dorian-gray": 12,
    "frankenstein": 11,
    "the-yellow-wallpaper": 6,
}

QUESTION_TYPES = {
    "factual", "character", "quote-attribution", "multi-hop", "thematic", "vocab-gap",
}
DIFFICULTIES = {"easy", "medium", "hard"}


def load():
    with open(GOLDEN) as f:
        return json.load(f)


def test_has_100_questions():
    assert len(load()) == 100


def test_every_item_has_required_keys():
    for item in load():
        assert set(item) >= {"question", "ground_truth", "book"}
        assert item["book"] in BOOKS
        assert item["question"].strip()
        assert item["ground_truth"].strip()


def test_optional_type_and_difficulty_use_known_vocab():
    # type/difficulty are optional metadata; when present they must be from the
    # controlled vocabulary so metric slicing stays clean.
    for item in load():
        if "type" in item:
            assert item["type"] in QUESTION_TYPES, item["type"]
        if "difficulty" in item:
            assert item["difficulty"] in DIFFICULTIES, item["difficulty"]


def test_each_book_meets_size_weighted_floor():
    counts = Counter(item["book"] for item in load())
    for book in BOOKS:
        assert counts[book] >= MIN_PER_BOOK[book], (
            f"{book} has {counts[book]}, need >= {MIN_PER_BOOK[book]}"
        )
