# utils/traces.py
#
# Structured traces: one JSONL file per query, capturing the orchestrator's
# decisions, tool calls, arguments, and latencies.  Written under
# .data/traces/ (ORIKTA_TRACES_DIR to override).
#
# Observability only — every method fails silent.  A broken trace must
# never break a scouting query.

from __future__ import annotations
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


def traces_dir() -> Path:
    override = os.getenv("ORIKTA_TRACES_DIR")
    if override:
        return Path(override)
    return Path(__file__).parent.parent / ".data" / "traces"


class Trace:
    """Records structured events for one route_query run and writes them
    as JSON lines on finish().  Events are also kept in memory so tests
    and future tooling can inspect a run without touching the filesystem."""

    def __init__(self, query: str, meta: dict | None = None):
        self.query = query
        self.events: list[dict] = []
        self.t0 = time.perf_counter()
        ts = datetime.now(timezone.utc)
        self.trace_id = f"{ts.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
        self.add("trace_start", query=query, **(meta or {}))

    # ------------------------------------------------------------------ #
    def add(self, event: str, **fields) -> None:
        """Append one event.  Never raises."""
        try:
            self.events.append({"event": event, "ts": round(time.time(), 3), **fields})
        except Exception:
            pass

    def latency_ms(self) -> float:
        return round((time.perf_counter() - self.t0) * 1000, 1)

    # ------------------------------------------------------------------ #
    def write(self, exit_reason: str, **extra) -> Path | None:
        """Seal the trace with an end event and write it to disk.
        Returns the path, or None when anything failed (never raises)."""
        try:
            self.add("trace_end", exit=exit_reason,
                     total_latency_ms=self.latency_ms(), **extra)
            directory = traces_dir()
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{self.trace_id}.jsonl"
            with open(path, "w", encoding="utf-8") as f:
                for e in self.events:
                    f.write(json.dumps(e, ensure_ascii=False, default=str) + "\n")
            return path
        except Exception:
            return None
