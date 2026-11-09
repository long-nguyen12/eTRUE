"""Persistent JSON cache for network responses.

Disabled until ``configure_cache`` is called, so library callers (the
verification pipeline, the website) keep their uncached behaviour. Failed
calls raise and are never cached; ``keep`` can also reject results that
carry transient errors.
"""

import hashlib
import json
import sqlite3
import threading
from pathlib import Path

from utils.files import now

_lock = threading.Lock()
_connection = None


def configure_cache(path):
    """Open the cache at ``path``; ``None`` disables caching."""
    global _connection
    with _lock:
        if _connection is not None:
            _connection.close()
            _connection = None
        if path is None:
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(path), check_same_thread=False, timeout=30)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS cache ("
            "key TEXT PRIMARY KEY, namespace TEXT, value TEXT, created_at TEXT)"
        )
        connection.commit()
        _connection = connection


def cache_key(namespace, args):
    payload = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
    return namespace + ":" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def cached(namespace, args, compute, keep=None):
    """Return the stored result for (namespace, args) or compute and store it."""
    if _connection is None:
        return compute()
    key = cache_key(namespace, args)
    with _lock:
        row = _connection.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
    if row is not None:
        return json.loads(row[0])
    value = compute()
    if keep is None or keep(value):
        with _lock:
            _connection.execute(
                "INSERT OR REPLACE INTO cache VALUES (?, ?, ?, ?)",
                (key, namespace, json.dumps(value, ensure_ascii=False), now()),
            )
            _connection.commit()
    return value
