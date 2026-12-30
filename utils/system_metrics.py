# utils/system_metrics.py
#
# Server health snapshot for the admin dashboard: memory, CPU, disk,
# uptime.  Uses psutil when available; falls back to stdlib so the
# endpoint never 500s on a box without the dependency.

from __future__ import annotations

import os
import platform
import sys
import time

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

_STARTED_AT = time.time()


def _process_metrics() -> dict:
    if psutil is not None:
        p = psutil.Process()
        with p.oneshot():
            out = {
                "rss_mb": round(p.memory_info().rss / 1024 / 1024, 1),
                "threads": p.num_threads(),
                "fds": p.num_fds() if os.name != "nt" else None,
            }
            # private memory (excludes shared libs); not supported everywhere
            try:
                full = p.memory_full_info()
                out["uss_mb"] = round(full.uss / 1024 / 1024, 1)
            except (psutil.AccessDenied, AttributeError):
                out["uss_mb"] = None
        # interval > 0 samples over a window; interval=None would read 0.0
        # on the first call after process start.
        out["cpu_percent"] = p.cpu_percent(interval=0.1)
        return out
    # stdlib fallback: peak RSS via resource (macOS reports bytes, Linux KB)
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mb = peak / 1024 / 1024 if sys.platform == "darwin" else peak / 1024
        return {"rss_mb": round(peak_mb, 1), "cpu_percent": None,
                "threads": None, "fds": None}
    except Exception:
        return {"rss_mb": None, "cpu_percent": None, "threads": None, "fds": None}


def _memory_metrics() -> dict:
    if psutil is not None:
        vm = psutil.virtual_memory()
        sw = psutil.swap_memory()
        return {"total_mb": round(vm.total / 1024 / 1024, 1),
                "used_mb": round(vm.used / 1024 / 1024, 1),
                "available_mb": round(vm.available / 1024 / 1024, 1),
                "percent": vm.percent,
                "swap_total_mb": round(sw.total / 1024 / 1024, 1),
                "swap_used_mb": round(sw.used / 1024 / 1024, 1),
                "swap_percent": sw.percent}
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        total = os.sysconf("SC_PHYS_PAGES") * page
        avail = os.sysconf("SC_AVPHYS_PAGES") * page
        used = total - avail
        return {"total_mb": round(total / 1024 / 1024, 1),
                "used_mb": round(used / 1024 / 1024, 1),
                "percent": round(used / total * 100, 1)}
    except Exception:
        return {"total_mb": None, "used_mb": None, "percent": None}


def _disk_metrics() -> dict:
    if psutil is not None:
        du = psutil.disk_usage("/")
        return {"total_gb": round(du.total / 1024**3, 1),
                "used_gb": round(du.used / 1024**3, 1),
                "percent": du.percent}
    return {"total_gb": None, "used_gb": None, "percent": None}


def snapshot() -> dict:
    """One-shot server health snapshot for the admin dashboard."""
    proc = _process_metrics()
    load1, load5, load15 = (None, None, None)
    try:
        load1, load5, load15 = os.getloadavg()
    except (AttributeError, OSError):
        pass
    import gc
    return {
        "uptime_s": int(time.time() - _STARTED_AT),
        "process": proc,
        "memory": _memory_metrics(),
        "gc": {"objects": len(gc.get_objects()),
               "garbage": len(gc.garbage)},
        "disk": _disk_metrics(),
        "load": {"load1": round(load1, 2) if load1 is not None else None,
                 "load5": round(load5, 2) if load5 is not None else None,
                 "load15": round(load15, 2) if load15 is not None else None},
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.release()} "
                    f"({platform.machine()})",
    }
