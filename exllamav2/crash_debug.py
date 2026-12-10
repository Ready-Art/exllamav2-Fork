"""
Crash-localization breadcrumbs for the fork TP / prefill paths.

CUDA kernel faults (cudaErrorLaunchFailure / illegal memory access) are ASYNC and
STICKY: the Python traceback only shows where the error was *observed* (the next
sync), not which kernel actually faulted. The 2026-12-10 rank1 crash surfaced at a
`torch.cuda.synchronize` inside `_lazy_stage_layer`, but the faulting kernel was
dispatched earlier (somewhere in the preceding SWA/full layers of the prefill tail).

This module records a cheap host-side breadcrumb trail of the stages dispatched
just before the fault, and dumps it when a worker raises. Two levels:

- ALWAYS ON (no flag): a bounded ring buffer of recent stage marks. Recording is a
  deque append + small string format (microseconds); it is gated to PREFILL-sized
  forwards (q_len > 32) at the hot attention/module sites so decode/verify throughput
  is untouched. The trail is printed ONLY when an exception is caught (worker error
  handler), so normal serving sees no extra output.

- EXL2_CRASH_DEBUG=1 (opt-in): every mark ALSO does a device synchronize and prints
  to stdout. The syncs pin the fault to the exact stage (the last mark that synced
  cleanly vs. the one that raises), at the cost of serializing the forward. Use for a
  focused repro run, not normal serving. EXL2_CRASH_DEBUG=2 additionally marks decode/
  verify-sized forwards (q_len <= 32) too.

The trail is per-process; each TP worker dumps its own. `dump()` never raises (it must
survive a poisoned CUDA context -- it prints stored host data, no CUDA queries).
"""

import os
import sys
import time
import threading
from collections import deque

# Read once at import (launch-time env). EXL2_CRASH_DEBUG is env-only (no tabby config
# field), so the config->env mapping cannot clobber it.
_LEVEL = int(os.environ.get("EXL2_CRASH_DEBUG", "0") or "0")
VERBOSE = _LEVEL >= 1          # per-stage syncs + stdout marks
MARK_SMALL = _LEVEL >= 2       # also mark decode/verify-sized forwards

_RANK = "?"
_TRAIL = deque(maxlen=int(os.environ.get("EXL2_CRASH_TRAIL", "768") or "768"))
_LOCK = threading.Lock()
_T0 = time.perf_counter()


def set_rank(rank):
    global _RANK
    _RANK = rank


def level():
    return _LEVEL


def prefill_mark_ok(q_len):
    """Gate for the hot attention/module sites: record prefill-sized forwards always,
    decode/verify only at EXL2_CRASH_DEBUG=2. Keeps default decode throughput intact."""
    return q_len > 32 or MARK_SMALL


def crumb(tag, detail=""):
    """Record a stage mark (always). Cheap: deque append under GIL. In verbose mode
    also print it. Never queries CUDA, so it is safe even mid-fault."""
    t = time.perf_counter()
    entry = (t, _RANK, tag, detail)
    _TRAIL.append(entry)
    if VERBOSE:
        try:
            sys.stderr.write("[crash-dbg][r%s] %s %s\n" % (_RANK, tag, detail))
            sys.stderr.flush()
        except Exception:
            pass


def mark(tag, device=None, detail=""):
    """Stage boundary: record a crumb, and in verbose mode synchronize `device` so a
    fault is pinned to this stage. The sync is wrapped so the raised error carries the
    stage tag (the traceback line + this tag identify the faulting kernel family)."""
    crumb(tag, detail)
    if VERBOSE and device is not None:
        import torch
        try:
            torch.cuda.synchronize(device)
        except Exception as e:
            crumb(tag + "|SYNC-FAILED", "%s: %s" % (type(e).__name__, e))
            raise
        crumb(tag + "|synced", detail)


def dump(exc=None, header="crash context"):
    """Print the recent breadcrumb trail + exception. NEVER raises: a poisoned CUDA
    context must not stop the dump. Called from the worker error handler."""
    try:
        with _LOCK:
            entries = list(_TRAIL)
        out = []
        out.append("\n===== [crash-dbg][r%s] %s =====" % (_RANK, header))
        out.append("[crash-dbg] EXL2_CRASH_DEBUG=%d, %d recent stage marks (oldest->newest):"
                   % (_LEVEL, len(entries)))
        if entries:
            t_last = entries[-1][0]
            for t, rank, tag, detail in entries:
                # dt = ms before the LAST mark (negative = older). Shows recency at a glance.
                dt = (t - t_last) * 1000.0
                out.append("[crash-dbg] %+9.2f ms  r%s  %-28s %s" % (dt, rank, tag, detail))
        if exc is not None:
            out.append("[crash-dbg] exception: %s: %s" % (type(exc).__name__, exc))
        out.append("===== [crash-dbg] end crash context =====\n")
        sys.stderr.write("\n".join(out))
        sys.stderr.flush()
    except Exception:
        # Last-ditch: even if formatting fails, emit the raw tags.
        try:
            sys.stderr.write("[crash-dbg] dump failed; raw trail: %s\n"
                             % [(e[2], e[3]) for e in list(_TRAIL)[-40:]])
            sys.stderr.flush()
        except Exception:
            pass


def clear():
    _TRAIL.clear()
