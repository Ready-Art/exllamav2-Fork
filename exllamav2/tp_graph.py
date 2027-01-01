"""
CUDA graph capture/replay for the tensor-parallel decode step.

Why this exists
---------------
TP decode is launch-latency bound, not bandwidth bound: the per-token payloads are 10-43 KB
and the step issues ~240 modules' worth of small kernels plus host-staged collectives. The
measured symptom is GPUs sitting at 10-15% while one CPU core runs at 101%. Capturing the
whole step into one graph removes essentially all of that per-kernel host submission cost.

Why the capture uses torch's raw CUDAGraph API rather than ``torch.cuda.graph()``
--------------------------------------------------------------------------------
The ``torch.cuda.graph()`` context manager refuses multi-device capture: it asserts that
capture begins and ends on the same stream, and work issued to a non-capture stream
invalidates it. ``torch.cuda.CUDAGraph.capture_begin()/capture_end()`` do not have that
restriction, and they still install torch's private graph memory pool, so allocations made
inside the capture region are owned by the graph and are not recycled by the caching allocator.
That last part matters: with a bare ``cudaStreamBeginCapture`` the allocator knows nothing about
the capture, recycles the graph's buffers, and the replayed graph silently reads stale memory
(which presents as fluent-looking garbage -- the bug-39 signature).

What had to change to make capture legal
---------------------------------------
Three things in the existing TP path were illegal inside a capture region, and each has a
device-side replacement (BUG 43):

1. ``TPContext.gather()`` called ``_sync_all_devices()`` -- a host drain. In graph mode it
   returns a device tensor instead and skips the drain (``gather_dev``).
2. ``gather()`` returned a *host* view of ``pinned_temp``, so the next module re-broadcast it
   to the devices: a host round trip per module. Graph mode keeps the residual stream on the
   primary device.
3. ``past_len`` was a Python int baked into the RoPE kernel args and the KV-cache write slice.
   Graph mode reads it from a device int32 tensor (``TPContext.pos``) instead, so one captured
   graph replays correctly at every step.

Design
------
* The *decode* step (q_len == 1) is captured, plus two MTP shapes (Change98): the bonus
  commit (q_len == 1, also returns the pre-final-norm state via a static buffer) and the
  fixed-window verify forward (q_len == W, marked explicitly by the caller). Prefill keeps
  the eager path: its shapes vary with the prompt, and it is not the bottleneck.
* The graph is keyed on (batch, q_len, state, last_id_only). A shape change invalidates it.
* Inputs are written into static buffers before replay; the graph is position-agnostic because
  every position-dependent value comes from ``TPContext.pos``.
* ``EXL2_TP_GRAPHS=0`` disables the whole thing and restores the eager path exactly.
"""

from __future__ import annotations

import faulthandler
import gc
import os
import torch

from exllamav2.ext import exllamav2_ext as ext_c
from exllamav2.capture_gate import capture_gate

# EXL2_TP_GRAPH_LOG=1: opt-in [TP graph] capture / first-replay telemetry. Default OFF --
# with KV-envelope recaptures + per-(B,q_len) shapes these lines spam steady serving.
_GRAPH_LOG = None


def _graph_log_on():
    global _GRAPH_LOG
    if _GRAPH_LOG is None:
        _GRAPH_LOG = os.environ.get("EXL2_TP_GRAPH_LOG", "0") == "1"
    return _GRAPH_LOG

# BUG 110: dump the Python stack of every thread on SIGSEGV so a graph-replay crash
# pinpoint the offending runner/key instead of only the native cuGraphLaunch frame.
faulthandler.enable()


def graphs_enabled() -> bool:
    """Whether TP decode should be captured. On by default; EXL2_TP_GRAPHS=0 disables."""
    return os.environ.get("EXL2_TP_GRAPHS", "1") != "0"


class TPGraphRunner:
    """
    Captures the TP decode step once and replays it per token.

    The caller supplies a zero-argument ``step_fn`` that runs the whole decode step eagerly
    (writing its result into buffers it owns). ``step_fn`` is called a few times for warmup, once
    inside the capture region, and then never again -- replay is used from then on.
    """

    def __init__(self, step_fn, device: int, key: tuple, tp_context):
        self.step_fn = step_fn
        self.device = device
        self.key = key
        self.tp_context = tp_context
        # Owning TPGraphManager, set by the caller (model.py). capture() uses it to reuse
        # the stable per-shape graph pool; None falls back to a fresh pool. Must exist as
        # an attribute so the `is not None` guard in capture() cannot itself AttributeError.
        self.tp_graph = None
        self.graph: torch.cuda.CUDAGraph | None = None
        self.capture_stream: torch.cuda.Stream | None = None
        self.num_replays = 0
        # BUG 117: kv length (past_len + seq_len) at capture; the caller recaptures when a
        # step falls outside this envelope (the graph-mode attention launch is capture-baked).
        self.capture_kv = 0
        # Set by the caller so capture() can restore the KV cache position after its warmup
        # iterations. The warmup runs the real step, which advances cache.current_seq_len and
        # writes KV rows; without restoring it the cache is left several tokens ahead and every
        # subsequent replay writes KV at the wrong row.
        self.cache = None
        # Change98: per-runner static buffers. The graph holds their addresses, so they are
        # allocated once at capture and never reallocated. input_buf is the staged embedding;
        # logits is the capture-time output tensor the graph rewrites on every replay;
        # state_buf (MTP bonus graph only) receives the pre-final-norm hidden state;
        # aux_buf (DFlash verify graph only) receives the per-row target-layer aux states.
        self.input_buf = None
        self.logits = None
        self.state_buf = None
        self.aux_buf = None

    def _gdn_caches(self):
        c = self.cache
        if c is None:
            return []
        cs = c.caches if hasattr(c, "caches") else [c]
        return [x for x in cs if x is not None and hasattr(x, "gdn_conv_states")]

    def _snapshot_gdn(self):
        """Clone the hybrid recurrent state (conv/ssm + one-deep backups + backup_pos)
        so capture warmup can advance it without corrupting the caller's live state."""
        snap = []
        for c in self._gdn_caches():
            snap.append((c, {
                "conv": [t.clone() if t is not None else None for t in c.gdn_conv_states],
                "ssm": [t.clone() if t is not None else None for t in c.gdn_ssm_states],
                "bconv": [t.clone() if t is not None else None for t in c.gdn_conv_backup],
                "bssm": [t.clone() if t is not None else None for t in c.gdn_ssm_backup],
                "bp": dict(c.gdn_backup_pos),
            }))
        return snap

    def _restore_gdn(self, snap):
        for c, s in snap:
            for lst, key in ((c.gdn_conv_states, "conv"), (c.gdn_ssm_states, "ssm"),
                             (c.gdn_conv_backup, "bconv"), (c.gdn_ssm_backup, "bssm")):
                for t, st in zip(lst, s[key]):
                    if t is not None and st is not None:
                        t.copy_(st)
            c.gdn_backup_pos.clear()
            c.gdn_backup_pos.update(s["bp"])

    def capture(self):
        # Global-mode capture forbids other-thread GPU work in this process
        # (embedding executor); hold the gate for the whole warmup+capture.
        with capture_gate():
            self._capture_impl()

    def _capture_impl(self):
        """
        Warm up, then capture. Raises on failure.

        Warmup matters: cuBLAS workspaces, the GEMM autotuner and the torch allocator's pools
        must all be settled before capture, because a first-touch allocation inside the capture
        region is an error, and the GEMM autotuner host-synchronises (which is illegal there).

        Capture happens on dev0's *persistent* TP stream (``ctx.streams_dev[dev0]``), not on a
        freshly created one. That is the whole trick: the TP modules already do
        ``torch.cuda.set_stream(context.stream)`` before every kernel, and ``context.stream`` for
        dev0 is exactly this stream. Capturing here therefore records dev0's torch work and
        dev0's C++ kernel launches without remapping anything.

        Capturing on a *different* stream was the original bug. dev0's kernels still went to
        ``streams_dev[dev0]``, so ``tp_cross_device_barrier`` recorded ``sync_events[dev0]`` on a
        stream outside the capture, and every captured device stream that waited on that event
        aborted with "dependency created on uncaptured work in another stream".
        """
        dev0 = self.tp_context.device
        ctx = self.tp_context

        # Capture on dev0's real TP stream. It is a non-default stream (created with
        # priority -100 in device.py), which is what torch's capture API requires.
        self.capture_stream = ctx.streams_dev[dev0]

        # Deferred-ack P2P protocol: graphed allgathers skip the per-op ack spin, so
        # every execution of the step (warmup iterations AND the captured body) must
        # start with the barrier that waits for all peers' acks of the previous round.
        _p2p = getattr(ctx, "p2p", None)
        if _p2p is not None and _p2p.enabled:
            _inner = self.step_fn
            def _barried_step():
                _p2p.barrier()
                _inner()
            self.step_fn = _barried_step

        # The warmup below runs the real step, which advances the KV cache position and writes
        # KV rows. Save the position so it can be restored afterwards: the caller expects the
        # cache to be exactly where it was, and a stale position makes every replay write KV at
        # the wrong row (the graph-first divergence at step 2).
        _saved_seq_len = self.cache.current_seq_len if self.cache is not None else None

        # Hybrid GDN recurrent state is CUMULATIVE, unlike the idempotent full-attn KV
        # writes: the 3 warmup iterations + the capture body each advance the conv/ssm
        # state in place. Restoring current_seq_len alone leaves the state advanced by 4
        # phantom tokens -> the first replay corrupts the backbone (graph-first divergence).
        # Snapshot the recurrent state and restore it after capture so replays start from
        # the caller's real state.
        _gdn_snap = self._snapshot_gdn()
        # The clones run on the current (pre-capture) stream; the warmup below advances
        # the originals on the capture stream. Sync so the snapshot reads the pre-warmup
        # state, not a partially-advanced one (stream race -> corrupt restore).
        torch.cuda.synchronize(dev0)

        # Warm up on the real per-device streams, with dev0's stream current so the
        # torch-current-stream kernels warm up where they will run during capture.
        prev = torch.cuda.current_stream(dev0)
        torch.cuda.set_stream(self.capture_stream)
        try:
            for _ in range(3):
                self.step_fn()
        finally:
            torch.cuda.set_stream(prev)
        torch.cuda.synchronize(dev0)

        # Undo the warmup's cache advance before capturing, so the captured step runs at the
        # caller's real position and the graph's KV writes land where the caller expects.
        if _saved_seq_len is not None:
            self.cache.current_seq_len = _saved_seq_len

        # Capture. dev0's work is already on the capture stream. The other devices' streams are
        # forked from it with an event and joined back afterwards, which is what brings their
        # work into the graph.
        self.graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize(dev0)
        # BUG 100: drop stale Python temporaries BEFORE capture. With the cudaMallocAsync
        # backend, a pre-capture tensor freed inside the capture region triggers
        # "freeAsync() was called on an uncaptured allocation" and can invalidate the
        # capture or corrupt replay; GC timing made this fire non-deterministically.
        gc.collect()
        torch.cuda.synchronize(dev0)
        torch.cuda.set_stream(self.capture_stream)

        # BUG 110: force the graph-mode collective destination buffers to be allocated
        # INSIDE the capture region (graph-pool-owned). The warmup above populated the
        # row-keyed graph caches with REGULAR (pre-capture) allocations; reusing them during
        # capture bakes pre-capture addresses into the graph nodes, and a later reallocation
        # frees that memory -> cuGraphLaunch segfault on replay (seen on SP's multi-device
        # capture). Emptying the caches here makes capture allocate fresh pool-owned buffers
        # that live as long as the graph. Previously captured graphs keep their OWN pool
        # memory alive independently, so dropping their cache entries does not free them.
        for _gc in (getattr(ctx, "_bc_cache_graph", None),
                    getattr(ctx, "_gather_cache_graph", None)):
            if _gc is not None:
                _gc.clear()
        # BUG 121: same treatment for the per-module GEMM/norm output graph caches
        # (linear/rmsnorm _tp_out_cache_graph): clear so each capture allocates fresh
        # pool-owned buffers. Previously captured graphs keep their own pool memory
        # alive independently, so dropping their cache entries does not free them.
        for _m in ctx.model.modules:
            _gc = getattr(_m, "_tp_out_cache_graph", None)
            if _gc is not None:
                _gc.clear()

        # BUG 110 (SP multi-device): capture_begin pools allocations on the CURRENT device
        # (dev0) only. In the single-process TP path the step also allocates on dev1-3; without
        # routing those to the graph pool they are REGULAR allocations that get freed/recycled
        # after capture, so a later replay dereferences freed memory -> cuGraphLaunch segfault
        # (the bonus graph crashed on its second replay, after the verify capture recycled its
        # dev1-3 buffers). Explicitly begin allocation-to-pool on every other device for the
        # duration of the capture so ALL graph buffers are pool-owned (live as long as the graph).
        # Reuse the shape's stable pool across recaptures (the old graph was released
        # before this capture) so KV-envelope churn does not ratchet reserved VRAM.
        _pool = (self.tp_graph.graph_pool(self.key)
                 if self.tp_graph is not None else torch.cuda.graph_pool_handle())
        _pooled_devs = [d for d in ctx.all_devices() if d != dev0]
        for _d in _pooled_devs:
            torch._C._cuda_beginAllocateToPool(_d, _pool)

        try:
            self.graph.capture_begin(pool = _pool)

            # Tell the C++ context which stream the capture is on, so the host-staged D2H in
            # tp_broadcast is issued on a stream that belongs to the capture rather than on the
            # torch current stream (which would invalidate it).
            for _c in (ctx.ext_tp_contexts.values() if ctx.ext_tp_contexts
                       else [ctx.ext_tp_context]):
                if _c:
                    ext_c.tp_set_capture_stream(_c, self.capture_stream.cuda_stream)

            # Fork the per-device TP streams from the capture stream.
            fork_ev = torch.cuda.Event()
            fork_ev.record(self.capture_stream)
            for dev in ctx.all_devices():
                if dev == dev0:
                    continue
                ctx.streams_dev[dev].wait_event(fork_ev)

            try:
                self.step_fn()
            finally:
                # Join every forked stream back before ending the capture.
                for dev in ctx.all_devices():
                    if dev == dev0:
                        continue
                    join_ev = torch.cuda.Event()
                    join_ev.record(ctx.streams_dev[dev])
                    self.capture_stream.wait_event(join_ev)

            # The modules call set_stream() per device and do not restore it, so the current
            # stream after step_fn() is whichever device ran last. torch's capture_end()
            # requires the capture to end on the stream it began on, so make the capture
            # stream current again before ending it.
            torch.cuda.set_stream(self.capture_stream)
            self.graph.capture_end()
        except Exception:
            # BUG 100: an invalidated capture can leave the stream in capture mode
            # (capture_end throws before cudaStreamEndCapture runs), so every later
            # eager kernel would be recorded instead of executed and the host would
            # hang. Force the stream out of capture mode and reset the cross-device
            # counter protocol so the eager fallback is always usable.
            try:
                self.graph.capture_end()
            except Exception:
                pass
            ext_c.tp_force_end_capture(self.capture_stream.cuda_stream)
            for _c in (ctx.ext_tp_contexts.values() if ctx.ext_tp_contexts
                       else [ctx.ext_tp_context]):
                if _c:
                    ext_c.tp_reset_counters(_c)
            self.graph = None
            raise
        finally:
            # BUG 110: stop routing dev1-3 allocations to the pool (capture_begin/end handles
            # dev0 internally). Always run, even if capture failed, so the allocators recover.
            # releasePool balances THIS capture's beginAllocateToPool incref; the manager's
            # standing reference (graph_pool) keeps use_count >= 1 for the next recapture.
            # Without the balance the count would ratchet up by 1 per recapture; without
            # the standing reference it would hit 0 and the next recapture would assert.
            for _d in _pooled_devs:
                try:
                    torch._C._cuda_endAllocateToPool(_d, _pool)
                except Exception:
                    pass
                try:
                    torch._C._cuda_releasePool(_d, _pool)
                except Exception:
                    pass
            for _c in (ctx.ext_tp_contexts.values() if ctx.ext_tp_contexts
                       else [ctx.ext_tp_context]):
                if _c:
                    ext_c.tp_set_capture_stream(_c, 0)
            torch.cuda.set_stream(prev)

        # The capture region ran the step once more, so restore the position again.
        if _saved_seq_len is not None:
            self.cache.current_seq_len = _saved_seq_len
        # Undo the warmup + capture advance of the hybrid recurrent state (see above).
        # Sync first so the restore copies order after the capture body's writes, and
        # sync after so the first replay (capture stream) sees the restored state.
        torch.cuda.synchronize(dev0)
        self._restore_gdn(_gdn_snap)
        torch.cuda.synchronize(dev0)

        torch.cuda.synchronize(dev0)
        if _graph_log_on():
            print(f"[TP graph] captured key={self.key} dev={dev0}", flush=True)

    def release(self):
        """
        Drop the captured graph and the KV-cache reference.

        BUG 47: a runner holds a hard reference to the cache it was captured against, and
        the graph's nodes point into that cache's buffers. When the caller switches to a new
        cache the runner must be released, or replay dereferences freed memory (illegal
        memory access on 2 GPUs; segfault in cuGraphLaunch when the old cache is collected).
        """
        self.graph = None
        self.cache = None
        self.step_fn = None
        self.num_replays = 0
        self.input_buf = None
        self.logits = None
        self.state_buf = None
        self.aux_buf = None

    def replay(self):
        if self.num_replays == 0 and _graph_log_on():
            print(f"[TP graph] first replay key={self.key}", flush=True)
        self.graph.replay()
        self.num_replays += 1


class TPGraphManager:
    """
    Owns the per-shape TP decode graphs for one model.

    Kept deliberately small: one graph per static decode shape, created lazily on the first
    decode step of that shape, and dropped if the shape changes.
    """

    def __init__(self, model):
        self.model = model
        self.runners: dict[tuple, TPGraphRunner] = {}
        self.enabled = graphs_enabled()
        self.disabled_reason: str | None = None
        # Set once a capture has failed, so we do not retry (and re-fail) every token.
        self.failed = False
        # Stable P2P arena epoch per graph shape (see p2p_epoch). Survives runner
        # drops/clears: a recaptured shape reuses its region instead of leaking one.
        self._p2p_epochs: dict[tuple, int] = {}
        # Stable private graph memory pool per shape, reused across recaptures of the
        # same shape (KV-envelope churn). A fresh graph_pool_handle() per recapture
        # carves a new pool and frees the old each time, ratcheting allocator reserved
        # memory until the device pegs and a recapture OOM-desyncs the ranks (NCCL
        # timeout, dd.txt). The old graph of a shape is released before its recapture,
        # so reusing its pool keeps the reserved footprint flat.
        self._graph_pools: dict[tuple, object] = {}
        # Standing references that keep each pool's allocator use_count >= 1 across
        # recaptures (see graph_pool). _pool_devs: devices with a manual standing
        # begin+end reference; _pool_dummies: dev0/host standing reference graphs.
        self._pool_devs: dict[tuple, list] = {}
        self._pool_dummies: dict[tuple, tuple] = {}

    def graph_pool(self, key: tuple):
        """Stable private graph pool for a shape, created once and reused on recapture.

        torch's allocator ASSERTs use_count > 0 when a capture reuses an existing
        pool id (create_or_incref_pool, CUDACachingAllocator.cpp:3473), and
        releasePool -- run by the CUDAGraph destructor -- decrements use_count to 0
        when the shape's old graph is released before recapture. A bare stable pool
        therefore dies on its FIRST recapture ("it->second->use_count > 0 INTERNAL
        ASSERT FAILED", verify-capture fallback / rank desync). Keep a standing
        reference per pool so the count never reaches 0 while the shape lives:

        * dev1-N: a manual beginAllocateToPool + endAllocateToPool pair. begin
          increfs; end only closes the allocation scope (no decref), so the +1
          stands without routing any later eager allocation into the pool. Each
          capture's own begin is balanced by a releasePool in capture()'s finally.
        * dev0 + the HOST (pinned) allocator: capture_begin/end incref both, and
          the graph destructor releases both -- but only dev0 has a Python binding
          (_cuda_releasePool is device-only). A tiny dummy CUDAGraph captured into
          the pool and kept alive provides the standing +1 on both.
        """
        pool = self._graph_pools.get(key)
        if pool is None:
            pool = torch.cuda.graph_pool_handle()
            self._graph_pools[key] = pool
            ctx = self.model.tp_context
            dev0 = ctx.device
            devs = [d for d in ctx.all_devices() if d != dev0]
            for d in devs:
                torch._C._cuda_beginAllocateToPool(d, pool)
                torch._C._cuda_endAllocateToPool(d, pool)
            self._pool_devs[key] = devs
            # Dummy standing-reference graph (dev0 + host allocator). Captured on
            # dev0's TP stream; the caller (capture) has already synced dev0.
            g = torch.cuda.CUDAGraph()
            keep = None
            with torch.cuda.device(dev0):
                prev = torch.cuda.current_stream(dev0)
                torch.cuda.set_stream(ctx.streams_dev[dev0])
                try:
                    g.capture_begin(pool=pool)
                    keep = torch.zeros(1, device=dev0)
                    g.capture_end()
                except Exception:
                    # Roll back the standing references so a retry starts clean.
                    try:
                        g.capture_end()
                    except Exception:
                        pass
                    for d in devs:
                        try:
                            torch._C._cuda_releasePool(d, pool)
                        except Exception:
                            pass
                    self._graph_pools.pop(key, None)
                    self._pool_devs.pop(key, None)
                    raise
                finally:
                    torch.cuda.set_stream(prev)
            self._pool_dummies[key] = (g, keep)
        return pool

    def release_pools(self):
        """Drop every standing pool reference (permanent graph disable / teardown):
        use_count -> 0 makes the pools freeable so the allocator can reclaim them."""
        for key, pool in self._graph_pools.items():
            for d in self._pool_devs.get(key, []):
                try:
                    torch._C._cuda_releasePool(d, pool)
                except Exception:
                    pass
        self._pool_dummies.clear()
        self._graph_pools.clear()
        self._pool_devs.clear()

    def p2p_epoch(self, key: tuple, p2p) -> int:
        """Enter the shape's permanent P2P slot region for warmup + capture.

        First capture of a shape allocates a fresh epoch; every recapture of the
        same shape reuses it (the old graph was released, so no live graph holds
        the region's baked addresses). Bounds arena consumption by the number of
        distinct graph shapes, not the number of captures -- the multi-batch
        envelope recaptures at job boundaries would otherwise exhaust the arena.
        """
        e = self._p2p_epochs.get(key)
        if e is None:
            e = p2p.begin_graph()
            self._p2p_epochs[key] = e
        else:
            p2p.begin_graph(e)
        return e

    def key_for(self, batch_size: int, q_len: int, state: int = 0,
                last_id_only: bool = True) -> tuple:
        # The state mode separates the plain decode graph (0) from the MTP bonus-commit
        # graph (1: same (1, 1) shape, but also copies the pre-final-norm hidden state
        # into a static buffer) and the bonus-eliminated verify graph (2: copies the
        # pre-final-norm state of EVERY row, so the driver can seed the next round's
        # drafter from the last accepted draft's state without a bonus forward).
        # last_id_only is part of the key because it changes whether step_fn narrows
        # the residual before the head.
        return (batch_size, q_len, int(state), bool(last_id_only))

    def can_capture(self, batch_size: int, q_len: int, loras,
                    allow_multi: bool = False) -> bool:
        """Capture is valid for the single-token decode step, and for the fixed-shape
        MTP verify window when ``allow_multi`` is set (the caller marks that forward
        explicitly; arbitrary prefill chunks are never captured).

        LoRA IS capturable. This used to bail on any adapter, which forced the WHOLE
        model eager whenever a LoRA was loaded -- hundreds of extra kernel launches
        plus ~180 tiny collectives per token left un-graphed. That, not the adapter
        math, was the LoRA slowdown. The adapter path was built for capture:
          * combine mode applies ONE matmul+addmm (linear._lora_fused_mm) on A/B
            built by _build_lora_fused at update_loras, OUTSIDE capture, and kept
            persistent so the graph can bake their addresses;
          * per-row masks live in persistent ctx.lora_masks buffers, refreshed by
            _stage_tp_lora_masks host-side before every replay;
          * model.update_loras() calls tp_graph.clear(), so any adapter load/unload
            (which rebuilds A/B) recaptures instead of replaying freed addresses.
        Require the masks to be prepared for every active adapter; otherwise fall
        back to eager rather than capture an unprepared adapter path."""
        if not self.enabled or self.failed:
            return False
        if q_len != 1 and not allow_multi:
            return False
        if loras:
            # EXL2_LORA_GRAPH=0 restores the old eager-with-LoRA behaviour (A/B lever).
            if os.environ.get("EXL2_LORA_GRAPH", "1") == "0":
                return False
            ctx = getattr(self.model, "tp_context", None)
            masks = getattr(ctx, "lora_masks", None) if ctx is not None else None
            if not masks or any(l not in masks for l in loras):
                return False
        # BUG 45: the fused TP attention kernel (``tp_attn_forward_``, used by models WITHOUT
        # per-layer attention geometry -- Llama2 and friends) is not capturable: it invalidates the
        # capture on the very first layer, so every attempt aborted with
        # cudaErrorStreamCaptureInvalidated and fell back to eager anyway. Failing up front is
        # cheaper and quieter than a failed capture per process.
        #
        # Gemma-4 sets ``tp_per_layer_geometry`` (it mixes head_dim 256/16-kv-head and
        # head_dim 512/4-kv-head layers), which routes attention through ``forward_tp_old`` -- the
        # pure-torch path this graph was built and verified against. That is the supported case.
        cfg = self.model.config
        # Mirror attn.py's dispatch exactly: the fused TP kernel (not capturable,
        # BUG 45) runs only when there is no per-layer geometry AND no qk/v norm
        # AND head_dim in (256, 512). Everything else -- Gemma-4 (per-layer
        # geometry), Qwen3.5/Qwen3.8 (qk_norm) -- takes forward_tp_old, the
        # capturable path. Checking the modules instead of the arch proxy lets
        # the hybrid GDN models capture too.
        from exllamav2.attn import ExLlamaV2Attention
        _per_layer_geo = bool(getattr(cfg.arch.lm, "tp_per_layer_geometry", False))
        _fused = any(
            (not _per_layer_geo) and m.q_norm is None and m.v_norm is None
            and m.head_dim in (256, 512)
            for m in self.model.modules if isinstance(m, ExLlamaV2Attention)
        )
        if _fused:
            self.disabled_reason = (
                "fused TP attention path is not graph-capturable"
            )
            self.failed = True
            return False
        return True

    def get(self, batch_size: int, q_len: int, cache = None, state: int = 0,
            last_id_only: bool = True) -> TPGraphRunner | None:
        """
        Return the runner for this shape, but ONLY if it was captured against ``cache``.

        BUG 47: the key used to be ``(batch_size, q_len)`` alone, so a runner survived a
        change of KV cache. A captured graph has the cache's buffer addresses baked into its
        nodes, so replaying it against a *different* cache writes KV into the old (possibly
        freed) tensors and reads attention state from them. That is what produced

          * ``CUDA error: an illegal memory access`` in ``tp_context.wait_streams()`` on
            2 GPUs, and
          * a hard segfault inside ``cuGraphLaunch`` when a second sequence reused the
            process (the old cache had been freed, so the graph pointed at unmapped memory).

        It also silently corrupted output: the second sequence attended to the first
        sequence's KV rows, which is why short prompts produced repetition loops while the
        first sequence in a process was always fine.

        The cache identity is therefore part of the validity check, and a runner captured
        against a different cache is dropped (and its graph released) so it gets recaptured.
        """
        runner = self.runners.get(self.key_for(batch_size, q_len, state, last_id_only))
        if runner is None:
            return None
        if cache is not None and runner.cache is not cache:
            # Stale: captured against a cache that is no longer the one in use.
            self.drop(batch_size, q_len, state, last_id_only)
            return None
        return runner

    def add(self, batch_size: int, q_len: int, runner: TPGraphRunner,
            state: int = 0, last_id_only: bool = True):
        self.runners[self.key_for(batch_size, q_len, state, last_id_only)] = runner

    def drop(self, batch_size: int, q_len: int, state: int = 0,
             last_id_only: bool = True):
        """Discard a runner and release its captured graph and memory pool."""
        runner = self.runners.pop(self.key_for(batch_size, q_len, state, last_id_only), None)
        if runner is not None:
            runner.release()

    def clear(self):
        """BUG 117: release every runner (graphs stay ENABLED) on a context-regime change,
        so all shapes recapture at the new kv length instead of replaying short-capture
        graphs far outside their valid envelope."""
        for k in list(self.runners.keys()):
            self.runners.pop(k).release()
        self.runners.clear()

    def disable(self, reason: str):
        self.failed = True
        self.disabled_reason = reason
        for k in list(self.runners.keys()):
            self.runners.pop(k).release()
        self.runners.clear()
        self.release_pools()
