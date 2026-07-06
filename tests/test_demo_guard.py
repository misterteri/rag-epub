import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "space"))
import demo_guard
from demo_guard import DemoLimitError, check, check_generate, client_ip


@pytest.fixture(autouse=True)
def fresh():
    demo_guard._reset()


def test_empty_question_refused():
    with pytest.raises(DemoLimitError):
        check("1.2.3.4", "   ")


def test_overlong_question_refused():
    with pytest.raises(DemoLimitError):
        check("1.2.3.4", "x" * (demo_guard.MAX_QUESTION_CHARS + 1))


def test_per_ip_rate_limit():
    for _ in range(demo_guard.PER_IP_MAX):
        check("1.2.3.4", "who is ishmael?")
    with pytest.raises(DemoLimitError, match="Slow down"):
        check("1.2.3.4", "who is ishmael?")
    check("5.6.7.8", "who is ishmael?")  # other visitor unaffected


def test_global_daily_budget(monkeypatch):
    monkeypatch.setattr(demo_guard, "DAILY_QUERY_BUDGET", 3)
    for i in range(3):
        check(f"9.9.9.{i}", "q?")  # distinct IPs dodge the per-IP limit
    with pytest.raises(DemoLimitError, match="daily"):
        check("9.9.9.99", "q?")


def test_client_ip_trusts_last_forwarded_hop():
    # HF's own reverse proxy APPENDS the real connecting IP as the LAST hop; the FIRST
    # hop is client-supplied and trivially spoofable (curl -H 'X-Forwarded-For: 8.8.8.8'),
    # so we must trust the last, not the first (spec §7.2).
    class Req:
        headers = {"x-forwarded-for": "203.0.113.7, 10.0.0.1"}
        client = type("C", (), {"host": "10.0.0.1"})()
    assert client_ip(Req()) == "10.0.0.1"
    class Bare:
        headers = {}
        client = type("C", (), {"host": "10.0.0.2"})()
    assert client_ip(Bare()) == "10.0.0.2"


def test_generate_per_ip_rate_limit():
    for _ in range(demo_guard.GENERATE_PER_IP_MAX):
        check_generate("1.2.3.4")
    with pytest.raises(DemoLimitError, match="Slow down"):
        check_generate("1.2.3.4")
    check_generate("5.6.7.8")  # other visitor unaffected


def test_generate_and_answer_limiters_independent():
    # Exhaust the GENERATE limiter for one IP ...
    for _ in range(demo_guard.GENERATE_PER_IP_MAX):
        check_generate("1.2.3.4")
    with pytest.raises(DemoLimitError, match="Slow down"):
        check_generate("1.2.3.4")
    # ... the SAME IP can still ask a real question (distinct deque maps).
    check("1.2.3.4", "who is ishmael?")


def test_generate_and_answer_share_daily_budget(monkeypatch):
    monkeypatch.setattr(demo_guard, "DAILY_QUERY_BUDGET", 4)
    check("1.1.1.1", "q?")            # 1  (distinct IPs dodge per-IP + burst limits)
    check_generate("2.2.2.2")         # 2
    check("3.3.3.3", "q?")            # 3
    check_generate("4.4.4.4")         # 4  -> combined budget now full
    with pytest.raises(DemoLimitError, match="daily"):
        check_generate("5.5.5.5")     # 5th combined call refused
    with pytest.raises(DemoLimitError, match="daily"):
        check("6.6.6.6", "q?")        # answers refused too — one shared counter


def test_global_burst_window():
    # GLOBAL_BURST_MAX combined calls (distinct IPs so per-IP never binds), interleaving
    # both call types to prove the burst counter spans answers AND generates.
    for i in range(demo_guard.GLOBAL_BURST_MAX):
        if i % 2:
            check(f"10.0.0.{i}", "q?")
        else:
            check_generate(f"10.0.0.{i}")
    with pytest.raises(DemoLimitError, match="burst"):
        check("10.0.1.1", "q?")
