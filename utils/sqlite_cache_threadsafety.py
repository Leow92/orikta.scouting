# utils/sqlite_cache_threadsafety.py
#
# Thread-safety fix for requests-cache 1.2.0's SQLite backend.
#
# SQLiteDict.connection() deliberately skips its lock for READ paths
# ("Read operations can be run in parallel"), letting several threads
# execute statements on one shared sqlite3 connection.  Under Python 3.14
# that concurrent use raises sqlite3.InterfaceError ("bad parameter or
# other API misuse") and spurious KeyErrors — reproduced with 5+ parallel
# lookups, e.g. market_value over a 10-player shortlist.
#
# Fix: serialise __getitem__ with the dict's own RLock.  Cache reads are
# sub-millisecond, so this costs nothing — the slow part (network fetches
# on cache miss, already lock-free) stays parallel.
#
# Idempotent; call once before any CachedSession is created.

from __future__ import annotations

import threading

from requests_cache.backends.sqlite import SQLiteDict

_applied = False


def apply() -> None:
    global _applied
    if _applied:
        return
    _applied = True
    _orig_getitem = SQLiteDict.__getitem__

    def _getitem(self, key):
        with self._lock:
            return _orig_getitem(self, key)

    SQLiteDict.__getitem__ = _getitem
