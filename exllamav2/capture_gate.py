"""
Process-wide gate serializing CUDA-graph capture against concurrent GPU work
from OTHER threads in the same process (ReadyArt fork).

Why: torch's graph capture (both torch.cuda.graph() and raw
CUDAGraph.capture_begin) defaults to capture_error_mode="global". While a
capture is active, CUDA forbids "potentially unsafe" API calls from ANY thread
in the process -- cudaMalloc/cudaFree (torch caching-allocator misses),
legacy-default-stream launches, synchronizes. The tabbyAPI embedding backend
runs GPU forwards on a dedicated executor thread in the MASTER process (which
is also TP rank 0); an embedding request overlapping a runtime graph capture
(TP kv-envelope recapture, lazy drafter batch-geometry capture) invalidates
the capture or errors the allocator -> corrupted graph replay -> sticky
cudaErrorLaunchFailure cascading through the TP step to the workers
(2026-12-09 server crash: rank1 719 mid-prefill while embeddings streamed).

Contract: every capture site in the master process holds capture_gate() for
the whole warmup+capture; any other thread doing GPU work in this process
(embedding forwards) holds the same gate around its GPU pass. Decode REPLAYS
need no gate (a replay is an ordinary launch; concurrent kernels are safe).
The lock is per-process: worker processes have their own (uncontended) copy.
"""

import threading
from contextlib import contextmanager

CAPTURE_LOCK = threading.RLock()


@contextmanager
def capture_gate():
    with CAPTURE_LOCK:
        yield
