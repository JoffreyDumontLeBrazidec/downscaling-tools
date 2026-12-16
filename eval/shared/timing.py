"""Wall time and peak memory of the stages of one ``eval.cli`` process.

Why: speed work needs a measurement, and no command logged how long its parts took. Every ``eval.cli`` run now
logs one table at exit (stage, seconds, peak RSS so far) when it ran for 2 s or more. Set ``EVAL_TIMINGS=/path/file.jsonl`` to also append
one JSON line per process (command, argv, host, git commit, stages), so that many jobs can share one file.

Use ``with stage("name"):`` around a block, or ``lap("name")`` in a loop whose body has early ``continue``s
(``lap`` closes the previous lap and opens the next; ``lap(None)`` closes the last one). Nothing here changes a
result: a failure of the record itself is logged and swallowed.
"""
from __future__ import annotations

import json
import logging
import os
import socket
import sys
import time
from contextlib import contextmanager
from pathlib import Path

LOG = logging.getLogger(__name__)
_RECORDS: list[dict] = []
_OPEN_LAP: list = []   # [name, t0] of the lap in progress, if any
_DEPTH = 0
QUIET_BELOW_SECONDS = 2.0


def peak_rss_gb() -> float:
    """Peak resident memory of this process in GB (0.0 where ``resource`` is missing)."""
    try:
        import resource

        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return kb / (1024.0 ** 3 if sys.platform == "darwin" else 1024.0 ** 2)
    except Exception:  # noqa: BLE001 - a missing module must not stop an evaluation
        return 0.0


def peak_child_rss_gb() -> float:
    """Peak resident memory of the LARGEST finished child process in GB (0.0 with no child)."""
    try:
        import resource

        kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        return kb / (1024.0 ** 3 if sys.platform == "darwin" else 1024.0 ** 2)
    except Exception:  # noqa: BLE001
        return 0.0


def _add(name: str, seconds: float, depth: int, ok: bool = True) -> dict:
    rec = {"stage": name, "seconds": round(seconds, 3), "peak_rss_gb": round(peak_rss_gb(), 3), "depth": depth,
           "ok": ok}
    _RECORDS.append(rec)
    return rec


@contextmanager
def stage(name: str):
    """Time one block; the record is kept even when the block raises (``ok`` false)."""
    global _DEPTH
    t0, depth = time.perf_counter(), _DEPTH
    _DEPTH += 1
    ok = False
    try:
        yield
        ok = True
    finally:
        _DEPTH = depth
        try:
            _add(name, time.perf_counter() - t0, depth, ok)
        except Exception:  # noqa: BLE001 - the record must never replace the block's own outcome
            pass


def lap(name: str | None) -> None:
    """Close the lap in progress and open ``name`` (``None`` only closes)."""
    try:
        if _OPEN_LAP:
            prev, t0 = _OPEN_LAP
            _OPEN_LAP.clear()
            _add(prev, time.perf_counter() - t0, _DEPTH)
        if name is not None:
            _OPEN_LAP.extend([name, time.perf_counter()])
    except Exception:  # noqa: BLE001
        _OPEN_LAP.clear()


def records() -> list[dict]:
    return list(_RECORDS)


def reset() -> None:
    global _DEPTH
    _RECORDS.clear()
    _OPEN_LAP.clear()
    _DEPTH = 0


def seconds_of(name: str) -> float | None:
    """Seconds of the last record called ``name`` (None when there is none)."""
    for rec in reversed(_RECORDS):
        if rec["stage"] == name:
            return rec["seconds"]
    return None


def _commit() -> str:
    try:
        import subprocess

        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent, text=True,
                              capture_output=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def table() -> str:
    rows = [f"{'stage':<48} {'seconds':>10} {'peak RSS GB':>12}"]
    for rec in _RECORDS:
        name = "  " * rec["depth"] + rec["stage"] + ("" if rec["ok"] else " (FAILED)")
        rows.append(f"{name:<48.48} {rec['seconds']:>10.1f} {rec['peak_rss_gb']:>12.2f}")
    child = peak_child_rss_gb()
    if child >= 0.05:
        rows.append(f"peak RSS above is this process alone; its largest child process reached {child:.2f} GB "
                    "(obs score --workers N: budget N times that, plus the parent)")
    return "\n".join(rows)


def finish(command: str, argv: list[str]) -> None:
    """Log the table; append one JSON line to ``$EVAL_TIMINGS`` when it is set. Never raises."""
    try:
        lap(None)
        if not _RECORDS:
            return
        if max(rec["seconds"] for rec in _RECORDS) >= QUIET_BELOW_SECONDS:   # no table after --dry-run or a typo
            LOG.info("timings of eval.cli %s\n%s", command, table())
        target = os.environ.get("EVAL_TIMINGS")
        if target:
            line = {"command": command, "argv": list(argv), "host": socket.gethostname(), "commit": _commit(),
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pid": os.getpid(),
                    "job": os.environ.get("SLURM_JOB_ID", ""), "cpus": os.environ.get("SLURM_CPUS_PER_TASK", ""),
                    "peak_child_rss_gb": round(peak_child_rss_gb(), 3), "stages": records()}
            path = Path(target)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as fh:
                fh.write(json.dumps(line) + "\n")
    except Exception as exc:  # noqa: BLE001 - the record must never fail a run
        try:
            LOG.warning("timings not written: %s", exc)
        except Exception:  # noqa: BLE001
            pass
