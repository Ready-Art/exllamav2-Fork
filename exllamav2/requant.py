"""Per-layer on-demand weight requantization (ReadyArt fork, EXL2.5).

Two options, both opt-in (default OFF -- no existing path changes):

  * SIMPLE  -- ``model.requant_weights`` / ``EXL2_REQUANT_WEIGHTS`` =
               off|int4|q6|int8|fp16, applied at LOAD to every eligible linear.
  * COMPLEX -- ``model.requant_map`` / ``EXL2_REQUANT_MAP`` (JSON: module-key
               pattern or layer index -> target) for per-layer targets, plus a
               runtime hot swap (``ExLlamaV2.requantize_layers`` / tabby admin
               endpoint) that re-quantizes in place and recaptures CUDA graphs.

HARD GUARD -- never requantize ABOVE the layer's source precision. Lost bits
cannot be recovered, so upcasting is fake quality and wasted VRAM. The guard
compares the target's NOMINAL bits against the layer's source effective bpw
(EXL2.5 uniform ``q_uniform_bits``; fp16 = 16). Scale overhead is ignored by
design (INT8 grp128 ~8.06 bpw, Q6 ~6.5 bpw): an 8.0-bpw layer may go INT8 but a
4.0-bpw layer may NOT go Q6/INT8. Illegal targets are skipped + counted in the
simple option and rejected with a clear error in the per-layer / runtime option.

Mechanic (user-chosen "keep rotated space"): EXL2.5 stores Hadamard/AWQ-rotated
weights and ``reconstruct()`` does NOT invert the transform. So we dequantize to
the ROTATED-space fp16 weight, weight-only quantize it as-is, and KEEP applying
the EXL2.5 activation transform (``exl25_transform``) at forward. No transform
inversion is needed; the requantized GEMM is transform + weight-only matmul.

Storage: the EXL2.5 q_handle/q_tensors are freed and replaced by the weight-only
packed weight + fp16 scales (the same scheme/kernels as mtp_weights/head_weights:
mtp_int8_gemm / mtp_q6_gemm / mtp_int4_gemm, m <= 16; larger m dequantizes to fp16
and runs cuBLAS). Only SCALAR-shard linears are requantized (MP rank-local and
single-device); in-process-TP list-shard modules are skipped + logged.
"""

from __future__ import annotations

import fnmatch
import json
import os

import torch

from exllamav2.ext import exllamav2_ext as ext_c, none_tensor
from exllamav2.weight_quant import (
    quantize_int4, int4_group_for, dequant_int4,
    quantize_q6, q6_group_for, dequant_q6,
    quantize_int8, int8_group_for, dequant_int8,
)

# Nominal bits per target format (the guard compares these, not scale-inclusive bpw).
TARGET_BITS = {"int4": 4, "q6": 6, "int8": 8, "fp16": 16}
_TARGET_ALIASES = {
    "f16": "fp16", "float16": "fp16", "half": "fp16", "fp16": "fp16",
    "int6": "q6", "6bit": "q6", "q6": "q6",
    "int8": "int8", "int4": "int4", "off": "off", "none": "off", "": "off",
}


def normalize_target(v) -> str:
    """Canonical target name; raises ValueError on an unknown format."""
    s = str(v).strip().lower()
    if s not in _TARGET_ALIASES:
        raise ValueError(f"requant: unknown target {v!r} (use off/int4/q6/int8/fp16)")
    return _TARGET_ALIASES[s]


def guard_allows(source_bpw: float, target: str) -> bool:
    """Never-upcast guard: target nominal bits must not exceed the source bpw.
    fp16 is legal only for an already-fp16 (>=16 bpw) source."""
    if target == "off":
        return False
    tb = TARGET_BITS[target]
    if target == "fp16":
        return source_bpw >= 16.0
    return tb <= source_bpw


def resolve_requant_mode() -> str:
    """Simple load-time knob: EXL2_REQUANT_WEIGHTS (default off)."""
    v = os.environ.get("EXL2_REQUANT_WEIGHTS", "").strip().lower()
    if not v:
        return "off"
    try:
        return normalize_target(v)
    except ValueError:
        print(f"[requant] unrecognized EXL2_REQUANT_WEIGHTS={v!r}; staying off", flush=True)
        return "off"


def parse_requant_map(raw: str | dict | None) -> dict:
    """Complex per-layer map: {module-key pattern | layer index : target}.
    Accepts a dict or a JSON string (EXL2_REQUANT_MAP). Values normalized;
    illegal target names raise. Patterns use fnmatch against the module key."""
    if raw is None:
        return {}
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return {}
        raw = json.loads(raw)
    if not isinstance(raw, dict):
        raise ValueError("requant_map must be a mapping of module-key/layer-index -> target")
    out = {}
    for k, v in raw.items():
        out[str(k)] = normalize_target(v)
    return out


def resolve_requant_map() -> dict:
    try:
        return parse_requant_map(os.environ.get("EXL2_REQUANT_MAP", ""))
    except (ValueError, json.JSONDecodeError) as e:
        print(f"[requant] bad EXL2_REQUANT_MAP ({e}); ignoring map", flush=True)
        return {}


def source_bpw(module) -> float | None:
    """Effective source precision of a linear, for the never-upcast guard.
    None = unknown (mixed-bit EXL2 without a uniform tag) -> requant skipped."""
    if getattr(module, "_requant", False):
        return float(module._rq_bits)
    if getattr(module, "_head_int8", False):
        return float(getattr(module, "_head_bits", 8))
    qt = module.q_tensors
    if isinstance(qt, dict):
        ub = qt.get("q_uniform_bits", None)
        if ub is not None:
            b = int(ub.item() if torch.is_tensor(ub) else ub)
            if b > 0:
                return float(b)
        return None  # mixed-bit EXL2: no single nominal bpw -> do not guess
    if module.linear is not None:
        return 16.0  # dense fp16
    return None


def _iter_linears(model):
    """Yield every ExLlamaV2Linear in the model (top-level + attention/MLP/MoE
    sub-modules), deduped. Walks one level of list/tuple/dict containers so MoE
    expert linears are included."""
    from exllamav2.linear import ExLlamaV2Linear
    seen = set()

    def _emit(obj):
        if isinstance(obj, ExLlamaV2Linear) and id(obj) not in seen:
            seen.add(id(obj))
            yield obj

    for m in model.modules:
        yield from _emit(m)
        for v in vars(m).values():
            if isinstance(v, ExLlamaV2Linear):
                yield from _emit(v)
            elif isinstance(v, (list, tuple)):
                for it in v:
                    yield from _emit(it)
            elif isinstance(v, dict):
                for it in v.values():
                    yield from _emit(it)


def _local_dims(module):
    """(K, N) of the rank-local shard the q_handle actually holds."""
    K = getattr(module, "_tp_local_in_features", None) or module.in_features
    N = getattr(module, "_tp_local_out_features", None) or module.out_features
    return int(K), int(N)


def _exl25_transform_x(module, x: torch.Tensor) -> torch.Tensor:
    """Apply the EXL2.5 activation transform (awq inverse-scale + Hadamard) to
    x (m, K) fp16, matching the EXL2.5 GEMM's input rotation. Returns x unchanged
    when the layer carries no transform. Requires K % 128 == 0 (kernel geometry)."""
    had = getattr(module, "_exl25_had", 0)
    awq = getattr(module, "_exl25_awq", None)
    if not had and awq is None:
        return x
    K = x.shape[-1]
    if K % 128 != 0:
        raise ValueError(f"requant: EXL2.5 transform needs K%128==0, got K={K}")
    x = x.contiguous()
    awq_ref = awq if awq is not None else torch.empty(0, device=x.device, dtype=torch.half)
    m = x.shape[0]
    # Capture-safe scratch (BUG 121): a persistent per-(device, K) buffer sized for
    # graph rows (<=256) is allocated once and NEVER freed/realloc'd while graphs
    # live. Larger eager prefill rows use a fresh transient allocation instead.
    ctx = getattr(module.model, "tp_context", None)
    if m <= 256 and ctx is not None:
        cache = ctx.__dict__.setdefault("_rq_x25_scratch", {})
        key = (x.device, K)
        sc = cache.get(key)
        if sc is None:
            sc = torch.empty(256, K, dtype=torch.half, device=x.device)
            cache[key] = sc
        out = sc[:m]
    else:
        out = torch.empty_like(x)
    ext_c.exl25_transform(x, out, awq_ref, had)
    return out


def weight_only_matmul(module, x: torch.Tensor) -> torch.Tensor:
    """Weight-only GEMM in the (already-transformed) activation space:
    x (m, K) fp16 -> (m, N) fp16. m <= 16 uses the GEMV kernel (graph-safe);
    larger m dequantizes the weight to fp16 transiently and runs cuBLAS."""
    x = x.contiguous()
    q = module._rq_weight
    s = module._rq_scale
    g = module._rq_group
    bits = module._rq_bits
    m = x.shape[0]
    if bits == 6:
        if m <= 16:
            return ext_c.mtp_q6_gemm(x, q, s, g)
        w = dequant_q6(q, s, g)
    elif bits == 4:
        if m <= 16:
            return ext_c.mtp_int4_gemm(x, q, s, g)
        w = dequant_int4(q, s, g)
    else:
        if m <= 16:
            return ext_c.mtp_int8_gemm(x, q, s, g)
        w = dequant_int8(q, s, g)
    return torch.matmul(x, w.t())


def requant_gemm(module, x: torch.Tensor, pre_transformed: bool = False) -> torch.Tensor:
    """Full requantized projection: EXL2.5 activation transform (unless the caller
    already applied it) + weight-only matmul. x (m, K) original-space fp16."""
    if not pre_transformed:
        x = _exl25_transform_x(module, x)
    return weight_only_matmul(module, x)


def requantize_linear(module, target: str) -> bool:
    """Convert a loaded scalar-shard linear to weight-only ``target`` in place.
    Caller enforces the guard. Returns True on success, False if the module is
    not eligible (list shard / unsupported geometry). Frees the EXL2.5 storage.
    Keeps _exl25_had/_exl25_awq so the activation transform still applies."""
    from exllamav2.linear import ExLlamaV2Linear
    if not isinstance(module, ExLlamaV2Linear):
        return False
    # v1 boundary: row-parallel shards (o_proj/down_proj) need the AWQ scale sliced
    # to the local input range for the activation transform; skip them (stay EXL2.5).
    if getattr(module, "_tp_local_in_features", None):
        return False
    if getattr(module, "_requant", False):
        # Already requantized: re-quantize from the current weight-only weight.
        w_dq = _dequant_requant(module)
    elif module.q_handle is not None:
        if isinstance(module.q_handle, (list, tuple)):
            return False  # in-process TP list shard: not supported in v1
        K, N = _local_dims(module)
        w_dq = torch.empty((K, N), dtype=torch.half, device=module.device())
        ext_c.reconstruct(module.q_handle, w_dq)
        w_dq = w_dq.t().contiguous()  # (N, K)
    elif module.linear is not None and not getattr(module, "_head_int8", False):
        w_dq = module.linear.weight.data
        if getattr(module, "_exl25_had", 0) or getattr(module, "_exl25_awq", None) is not None:
            # Dense fp16 source carrying a transform tag is unexpected; refuse.
            return False
    else:
        return False

    N, K = w_dq.shape
    if target == "fp16":
        # Legal only for an fp16 source (guard). Keep dense; just drop EXL2 storage.
        with torch.inference_mode(False):
            module.linear = torch.nn.Linear(K, N, bias=False, device="meta", dtype=torch.half)
            module.linear.weight = torch.nn.Parameter(w_dq.contiguous(), requires_grad=False)
        _free_exl2(module)
        module._requant = False
        return True

    if target == "q6":
        g = q6_group_for(K)
        if g == 0:
            return False
        pack = quantize_q6
    elif target == "int4":
        g = int4_group_for(K)
        if g == 0:
            return False
        pack = quantize_int4
    else:  # int8
        g = int8_group_for(K)
        if g == 0:
            return False
        pack = quantize_int8

    # EXL2.5 had/awq transform needs K%128==0 at forward; refuse if not legal.
    if (getattr(module, "_exl25_had", 0) or getattr(module, "_exl25_awq", None) is not None) \
            and K % 128 != 0:
        return False

    with torch.inference_mode(False):
        q, s = pack(w_dq, g)
    _free_exl2(module)
    module._rq_weight = q
    module._rq_scale = s
    module._rq_group = g
    module._rq_bits = TARGET_BITS[target]
    module._requant = True
    return True


def _dequant_requant(module) -> torch.Tensor:
    """fp16 (N, K) reconstruction of an already-requantized weight (for re-swap)."""
    q, s, g, bits = module._rq_weight, module._rq_scale, module._rq_group, module._rq_bits
    if bits == 6:
        return dequant_q6(q, s, g)
    if bits == 4:
        return dequant_int4(q, s, g)
    return dequant_int8(q, s, g)


def _free_exl2(module):
    """Release the EXL2/EXL2.5 q_handle + q_tensors (the VRAM win). Keeps the
    transform tags (_exl25_had/_exl25_awq) and temp_dq scratch bookkeeping."""
    if module.q_handle is not None:
        for h in (module.q_handle if isinstance(module.q_handle, (list, tuple)) else [module.q_handle]):
            ext_c.free_q_matrix(h)
        module.q_handle = None
    if module.q_tensors is not None:
        module.q_tensors = None
    module.q_tensors_cpu = None
    module._offload_shared = None


def _match_map(module, rmap: dict):
    """Return the target for a module from the per-layer map, or None. Keys match
    the module key via fnmatch, or a decimal layer index against module.layer_idx."""
    if not rmap:
        return None
    key = module.key
    for pat, tgt in rmap.items():
        if pat.isdigit():
            if getattr(module, "layer_idx", None) == int(pat):
                return tgt
        elif fnmatch.fnmatch(key, pat):
            return tgt
    return None


def apply_requant(model) -> dict:
    """Load-time pass: simple mode + per-layer map, with the never-upcast guard.
    Returns a summary {requanted, skipped_guard, skipped_geom, by_target}. Called
    once after the modules load (single-device, MP rank-local, autosplit)."""
    mode = resolve_requant_mode()
    rmap = resolve_requant_map()
    summary = {"requanted": 0, "skipped_guard": 0, "skipped_geom": 0, "by_target": {}}
    if mode == "off" and not rmap:
        return summary
    from exllamav2.linear import ExLlamaV2Linear
    for lin in _iter_linears(model):
        if lin.key.endswith("lm_head"):
            continue  # lm_head precision is owned by model.head_weights
        target = _match_map(lin, rmap)
        if target is None:
            target = mode
        if target == "off":
            continue
        src = source_bpw(lin)
        if src is None:
            summary["skipped_geom"] += 1
            continue
        if not guard_allows(src, target):
            summary["skipped_guard"] += 1
            if rmap and _match_map(lin, rmap) is not None:
                # Explicit per-layer upcast attempt: reject loudly (complex option).
                raise ValueError(
                    f"requant_map: layer {lin.key} source {src:g} bpw cannot go "
                    f"{target} (never-upcast guard)")
            continue
        if requantize_linear(lin, target):
            summary["requanted"] += 1
            summary["by_target"][target] = summary["by_target"].get(target, 0) + 1
        else:
            summary["skipped_geom"] += 1
    if summary["requanted"] or summary["skipped_guard"] or summary["skipped_geom"]:
        print(f"[requant] load-time: {summary['requanted']} layers requantized "
              f"{summary['by_target']}; {summary['skipped_guard']} skipped (guard), "
              f"{summary['skipped_geom']} skipped (geometry)", flush=True)
    return summary


def requantize_layers(model, spec: dict) -> dict:
    """Runtime hot swap: spec = {"target": <fmt>} (all eligible) and/or
    {"map": {pattern: target}}. Enforces the guard (rejects upcast), requantizes
    in place, and returns a report. The CALLER clears/recaptures CUDA graphs under
    capture_gate (weight addresses are graph-baked -- BUG 121)."""
    rmap = parse_requant_map(spec.get("map"))
    default = normalize_target(spec.get("target", "off")) if spec.get("target") else None
    report = {"requanted": 0, "rejected": [], "skipped_geom": 0, "by_target": {}}
    for lin in _iter_linears(model):
        if lin.key.endswith("lm_head"):
            continue
        target = _match_map(lin, rmap)
        if target is None:
            target = default
        if not target or target == "off":
            continue
        src = source_bpw(lin)
        if src is None:
            report["skipped_geom"] += 1
            continue
        if not guard_allows(src, target):
            report["rejected"].append(
                f"{lin.key}: {src:g} bpw -> {target} blocked (never-upcast)")
            continue
        if requantize_linear(lin, target):
            report["requanted"] += 1
            report["by_target"][target] = report["by_target"].get(target, 0) + 1
        else:
            report["skipped_geom"] += 1
    return report
