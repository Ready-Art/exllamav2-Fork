"""Shared load-time weight-only quantization for the fork's INT8/INT4 options
(drafter GEMV weights + lm_head + sparse-head subset).

Mode resolution: the string env gates (EXL2_MTP_WEIGHTS / EXL2_HEAD_WEIGHTS,
values fp16/int8/int4) take precedence; when unset, the legacy bool gates
(EXL2_MTP_INT8_W / EXL2_HEAD_INT8) map to int8. TabbyAPI sets both in sync from
model.head_weights / draft_model.mtp_weights (legacy head_int8 /
mtp_int8_weights bools remain aliases).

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
    """Resolve 'fp16' / 'int8' / 'int4' from the string gate + legacy bool gate."""
    v = os.environ.get(new_env, "").strip().lower()
    if v:
        if v in ("fp16", "f16", "float16", "half"):
            return "fp16"
        if v in ("int8", "int4"):
            return v
        print(f"[weight-quant] unrecognized {new_env}={v!r}; staying fp16", flush=True)
        return "fp16"
    return "int8" if os.environ.get(legacy_env, "0") != "0" else "fp16"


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
