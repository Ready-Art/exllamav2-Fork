"""Shared load-time weight-only quantization for the fork's INT8/INT4 options
(drafter GEMV weights + lm_head + sparse-head subset).

Mode resolution: the string env gates (EXL2_MTP_WEIGHTS / EXL2_HEAD_WEIGHTS,
values fp16/int8/int4) take precedence; when unset, the legacy bool gates
(EXL2_MTP_INT8_W / EXL2_HEAD_INT8) map to int8. TabbyAPI sets both in sync from
model.head_weights / draft_model.mtp_weights (legacy head_int8 /
mtp_int8_weights bools remain aliases). The sparse-head subset has its OWN
gate, EXL2_SPARSE_WEIGHTS (draft_model.sparse_weights): unset follows the
drafter's mode, set overrides it (fp16/int8/int4/q6).

INT4 scheme: symmetric per-group along the INPUT dim, range -7..7, fp16 scales
(N, K/group). Two signed 4-bit weights pack per byte, LOW nibble = even k
(packed matrix (N, K/2) uint8). The default group is 32 -- finer than INT8's
128 because the 4-bit range is 16x coarser per step; per-row/per-128 INT4
repeats the outlier-row collapse that per-row INT8 caused on the EAGLE drafter
(acc~0 at serving activation magnitudes). The mtp_int4_gemm kernel requires
group % 8 == 0 and K % group == 0.
"""

from __future__ import annotations

import os

import torch

INT4_GROUP = 32


def resolve_weight_mode(new_env: str, legacy_env: str) -> str:
    """Resolve 'fp16' / 'int8' / 'int4' / 'q6' from the string gate + legacy bool gate."""
    v = os.environ.get(new_env, "").strip().lower()
    if v:
        if v in ("fp16", "f16", "float16", "half"):
            return "fp16"
        if v in ("int8", "int4", "q6", "int6", "6bit"):
            return "q6" if v in ("q6", "int6", "6bit") else v
        print(f"[weight-quant] unrecognized {new_env}={v!r}; staying fp16", flush=True)
        return "fp16"
    return "int8" if os.environ.get(legacy_env, "0") != "0" else "fp16"


def resolve_sparse_weight_mode(fallback: str) -> str:
    """Sparse-head subset precision: EXL2_SPARSE_WEIGHTS (fp16/int8/int4/q6)
    overrides the drafter's weight mode; unset/empty follows the drafter
    (fallback = the resolved EXL2_MTP_WEIGHTS mode). TabbyAPI sets it from
    draft_model.sparse_weights only when that key is present. The subset is
    re-quantized from fp16 head rows on every rebuild, so any combination with
    the drafter's layer precision is legal."""
    v = os.environ.get("EXL2_SPARSE_WEIGHTS", "").strip().lower()
    if not v:
        return fallback
    if v in ("fp16", "f16", "float16", "half"):
        return "fp16"
    if v in ("int8", "int4", "q6", "int6", "6bit"):
        return "q6" if v in ("q6", "int6", "6bit") else v
    print(f"[weight-quant] unrecognized EXL2_SPARSE_WEIGHTS={v!r}; "
          f"following drafter ({fallback})", flush=True)
    return fallback


def int4_group_for(K: int) -> int:
    """Group size for a K-wide weight: 32 when it divides K, else per-row (K).
    Returns 0 when neither is kernel-legal (K % 8 != 0) -> caller stays fp16."""
    if K % INT4_GROUP == 0:
        return INT4_GROUP
    if K % 8 == 0:
        return K
    return 0


def quantize_int4(w: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-group INT4. w (N, K) fp16/fp32 -> (packed uint8 (N, K/2),
    fp16 scales (N, K/group)). Requires K % group == 0 and group % 8 == 0."""
    N, K = w.shape
    assert K % group == 0 and group % 8 == 0, \
        f"quantize_int4: group {group} must divide K {K} and be a multiple of 8"
    ng = K // group
    q = torch.empty((N, K // 2), dtype=torch.uint8, device=w.device)
    s = torch.empty((N, ng), dtype=torch.half, device=w.device)
    for i in range(0, N, 4096):
        blk = w[i:i + 4096].float().view(-1, ng, group)
        sc = blk.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
        v = torch.round(blk / sc).clamp_(-7, 7).to(torch.int8).view(-1, K)
        lo = (v[:, 0::2] & 0xF).to(torch.uint8)
        hi = (v[:, 1::2] & 0xF).to(torch.uint8)
        q[i:i + blk.shape[0]] = lo | (hi << 4)
        s[i:i + blk.shape[0]] = sc.squeeze(-1).half()
    return q.contiguous(), s.contiguous()


Q6_GROUP = 32


def q6_group_for(K: int) -> int:
    """Group size for a K-wide Q6 weight: 32 when it divides K, else per-row (K).
    Returns 0 when K % 4 != 0 (4-weights-per-3-bytes packing needs K divisible by 4).
    The mtp_q6_gemm kernel requires group % 4 == 0 and K % group == 0."""
    if K % 4 != 0:
        return 0
    if K % Q6_GROUP == 0:
        return Q6_GROUP
    return K


def quantize_q6(w: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-group Q6 (range -31..31). w (N, K) fp16/fp32 -> (packed uint8
    (N, K*3/4), fp16 scales (N, K/group)). Four 6-bit weights pack into 3 bytes:
      b0 = v0[5:0] | v1[1:0]<<6
      b1 = v1[5:2] | v2[3:0]<<4
      b2 = v2[5:4] | v3[5:0]<<2
    Requires K % group == 0, group % 4 == 0, K % 4 == 0."""
    N, K = w.shape
    assert K % group == 0 and group % 4 == 0 and K % 4 == 0, \
        f"quantize_q6: group {group} must divide K {K} and be a multiple of 4"
    ng = K // group
    q = torch.empty((N, K * 3 // 4), dtype=torch.uint8, device=w.device)
    s = torch.empty((N, ng), dtype=torch.half, device=w.device)
    for i in range(0, N, 4096):
        blk = w[i:i + 4096].float().view(-1, ng, group)
        sc = blk.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 31.0
        v = torch.round(blk / sc).clamp_(-31, 31).to(torch.int32).view(-1, K // 4, 4)
        v0, v1, v2, v3 = v[:, :, 0], v[:, :, 1], v[:, :, 2], v[:, :, 3]
        b0 = (v0 & 63) | ((v1 & 3) << 6)
        b1 = ((v1 >> 2) & 15) | ((v2 & 15) << 4)
        b2 = ((v2 >> 4) & 3) | ((v3 & 63) << 2)
        packed = torch.stack((b0, b1, b2), dim=-1).to(torch.uint8).view(-1, K * 3 // 4)
        q[i:i + blk.shape[0]] = packed
        s[i:i + blk.shape[0]] = sc.squeeze(-1).half()
    return q.contiguous(), s.contiguous()


def dequant_q6(q: torch.Tensor, s: torch.Tensor, group: int) -> torch.Tensor:
    """fp16 reconstruction of packed Q6 rows (cold paths only). q (n, K*3/4) uint8,
    s (n, K/group) fp16 -> (n, K) fp16."""
    n, K34 = q.shape
    K = K34 * 4 // 3
    out = torch.empty((n, K), dtype=torch.half, device=q.device)
    for i in range(0, n, 32768):
        qb = q[i:i + 32768].view(-1, K // 4, 3).to(torch.int32)
        b0, b1, b2 = qb[:, :, 0], qb[:, :, 1], qb[:, :, 2]
        v0 = b0 & 63
        v1 = (b0 >> 6) | ((b1 & 15) << 2)
        v2 = (b1 >> 4) | ((b2 & 3) << 4)
        v3 = (b2 >> 2) & 63
        v = torch.stack((v0, v1, v2, v3), dim=-1).view(-1, K)
        v = torch.where(v >= 32, v - 64, v)  # sign-extend 6-bit
        out[i:i + qb.shape[0]] = v.half() * s[i:i + qb.shape[0]].repeat_interleave(group, dim=1)
    return out


def dequant_int4(q: torch.Tensor, s: torch.Tensor, group: int) -> torch.Tensor:
    """fp16 reconstruction of packed INT4 rows (cold paths only: sparse-head
    rebuild row fetch, DFlash full-head assembly, W8A16 prefill blocks).
    q (n, K/2) uint8, s (n, K/group) fp16 -> (n, K) fp16."""
    n, K2 = q.shape
    K = K2 * 2
    out = torch.empty((n, K), dtype=torch.half, device=q.device)
    for i in range(0, n, 32768):
        qb = q[i:i + 32768]
        lo = (qb & 0xF).to(torch.int8)
        hi = (qb >> 4).to(torch.int8)
        lo = torch.where(lo >= 8, lo - 16, lo)
        hi = torch.where(hi >= 8, hi - 16, hi)
        v = torch.stack((lo, hi), dim=-1).view(qb.shape[0], K)
        out[i:i + qb.shape[0]] = v.half() * s[i:i + qb.shape[0]].repeat_interleave(group, dim=1)
    return out
