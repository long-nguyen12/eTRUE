"""Shared HTTP helpers: per-thread sessions, provider rate limits and retries."""

import os
import threading
import time

USER_AGENT = "eTRUE-research-dataset/1.0"
RETRY_STATUSES = {429, 500, 502, 503, 504}


class RateLimiter:
    """Allow at most one call per ``interval`` seconds across all threads."""

    def __init__(self, interval):
        self.interval = interval
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self):
        if self.interval <= 0:
            return
        with self._lock:
            current = time.monotonic()
            start = max(current, self._next)
            self._next = start + self.interval
        if start > current:
            time.sleep(start - current)


def _interval(variable, default_per_second):
    per_second = float(os.environ.get(variable) or default_per_second)
    return 1.0 / per_second if per_second > 0 else 0.0


LIMITERS = {
    # Brave's free plan allows one query per second.
    "brave": RateLimiter(_interval("BRAVE_REQUESTS_PER_SECOND", 1)),
    # Conservative default for Serper; raise it to match the plan's limit.
    "serper": RateLimiter(_interval("SERPER_REQUESTS_PER_SECOND", 5)),
    # Nominatim's usage policy allows one request per second.
    "nominatim": RateLimiter(1.1),
    # archive.org answers 429 above ~24 requests/minute per IP (2026 limits): stay at 20/minute.
    "wayback": RateLimiter(_interval("WAYBACK_REQUESTS_PER_SECOND", 20 / 60)),
}

_local = threading.local()


def thread_session(user_agent=USER_AGENT):
    """Return a requests session reused by the current thread."""
    import requests

    sessions = getattr(_local, "sessions", None)
    if sessions is None:
        sessions = _local.sessions = {}
    if user_agent not in sessions:
        session = requests.Session()
        session.headers["User-Agent"] = user_agent
        sessions[user_agent] = session
    return sessions[user_agent]


def request(session, method, url, *, provider=None, retries=3, backoff=2.0, **kwargs):
    """Send a request, waiting for the provider limit and retrying transient failures."""
    import requests

    limiter = LIMITERS.get(provider)
    for attempt in range(retries + 1):
        if limiter:
            limiter.wait()
        try:
            response = session.request(method, url, **kwargs)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == retries:
                raise
            time.sleep(backoff * 2 ** attempt)
            continue
        if response.status_code not in RETRY_STATUSES or attempt == retries:
            return response
        retry_after = response.headers.get("Retry-After")
        delay = float(retry_after) if str(retry_after or "").isdigit() else backoff * 2 ** attempt
        response.close()
        time.sleep(min(delay, 60))
    return response
