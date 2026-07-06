"""Cost/abuse guards for the public demo. Pure stdlib; all limits fail closed.

Two call types draw down ONE shared daily budget:
  - answer   (check):          ~5.5k in + <=400 out tokens ~= $0.00265/call
  - generate (check_generate): ~1.5k-char passage in + a one-line question out —
                               cheaper than an answer.
DAILY_QUERY_BUDGET=400 combined -> hard ceiling ~$1.06/day ~= $32/month (spec D9).

Enforcement order (broadest scope first, all fail-closed under one _lock): daily budget
-> global burst window -> per-IP window. Single Gradio CPU process, so a threading.Lock
around read-check-write is sufficient — no multi-replica race (spec §7.3: Redis/distributed
state would solve a problem this deployment doesn't have). DAILY_QUERY_BUDGET is a ceiling,
not a floor: if Gemini's own provider quota is stricter it just binds first (spec §7.7)."""
import threading
import time
from collections import defaultdict, deque

DAILY_QUERY_BUDGET = 400         # global stop per UTC day (all visitors, both call types)
PER_IP_MAX = 10                  # max answer queries per visitor ...
PER_IP_WINDOW_SEC = 60           # ... per this sliding window
GENERATE_PER_IP_MAX = 2          # max dice-clicks (question generations) per visitor ...
GENERATE_PER_IP_WINDOW_SEC = 60  # ... per this sliding window
GLOBAL_BURST_MAX = 20            # combined answer+generate cap across ALL visitors ...
GLOBAL_BURST_WINDOW_SEC = 60     # ... per this sliding window (the cost-velocity backstop)
MAX_QUESTION_CHARS = 500         # bounds per-query input cost

_lock = threading.Lock()
_day = None
_today_count = 0
_ip_hits: dict = defaultdict(deque)       # answer per-IP windows
_gen_ip_hits: dict = defaultdict(deque)   # generate per-IP windows (distinct from _ip_hits)
_global_hits: deque = deque()             # combined burst window across everyone + both types


class DemoLimitError(Exception):
    """Refusal; the message is shown to the visitor."""


def client_ip(request) -> str:
    """Visitor IP behind the HF Spaces reverse proxy. Trust the LAST X-Forwarded-For
    hop — the one HF's own proxy appends — NOT the first, which is client-supplied and
    trivially spoofable (`curl -H 'X-Forwarded-For: 8.8.8.8'` rotated per request would
    otherwise reset the per-IP counter every call). Falls back to the direct peer (which
    locally IS the visitor). Partial mitigation only: a real IP-rotation pool still gets a
    fresh bucket per rotation — GLOBAL_BURST_* is the backstop for that residual (spec §7.2)."""
    if request is None:
        return "unknown"
    fwd = (request.headers or {}).get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[-1].strip()
    client = getattr(request, "client", None)
    return getattr(client, "host", "unknown")


def _reset() -> None:  # test hook
    global _day, _today_count
    with _lock:
        _day, _today_count = None, 0
        _ip_hits.clear()
        _gen_ip_hits.clear()
        _global_hits.clear()


def _enforce(ip, ip_hits, per_ip_max, per_ip_window, per_ip_message):
    """Fail-closed enforcement, broadest scope first: daily budget -> global burst ->
    per-IP window. Caller MUST hold _lock. Raises DemoLimitError BEFORE any spend; on
    success records the hit in the per-IP + global deques and bumps the shared daily
    counter. Both call types share _today_count and _global_hits; only ip_hits differs."""
    global _day, _today_count
    now = time.time()
    day = time.strftime("%Y-%m-%d", time.gmtime(now))
    if day != _day:
        _day, _today_count = day, 0

    if _today_count >= DAILY_QUERY_BUDGET:
        raise DemoLimitError(
            "This public demo hit its daily query budget. "
            "Clone the repo to run it locally without limits 🙂")

    while _global_hits and _global_hits[0] <= now - GLOBAL_BURST_WINDOW_SEC:
        _global_hits.popleft()
    if len(_global_hits) >= GLOBAL_BURST_MAX:
        raise DemoLimitError(
            "The demo is handling a burst of traffic right now — please try again in a minute.")

    hits = ip_hits[ip]
    while hits and hits[0] <= now - per_ip_window:
        hits.popleft()
    if len(hits) >= per_ip_max:
        raise DemoLimitError(per_ip_message)

    hits.append(now)
    _global_hits.append(now)
    _today_count += 1


def check(ip: str, question: str) -> None:
    q = (question or "").strip()
    if not q:
        raise DemoLimitError("Please enter a question.")
    if len(q) > MAX_QUESTION_CHARS:
        raise DemoLimitError(f"Question too long (max {MAX_QUESTION_CHARS} characters).")
    with _lock:
        _enforce(ip, _ip_hits, PER_IP_MAX, PER_IP_WINDOW_SEC,
                 f"Slow down — max {PER_IP_MAX} questions per minute per visitor.")


def check_generate(ip: str) -> None:
    """Guard for the 🎲 generate button. No question to validate; same fail-closed order
    as check(), sharing the daily budget + global burst but its own per-IP window."""
    with _lock:
        _enforce(ip, _gen_ip_hits, GENERATE_PER_IP_MAX, GENERATE_PER_IP_WINDOW_SEC,
                 f"Slow down — max {GENERATE_PER_IP_MAX} question generations per minute per visitor.")
