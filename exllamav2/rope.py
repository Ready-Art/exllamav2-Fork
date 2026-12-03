from __future__ import annotations

import torch
import math

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from exllamav2 import ExLlamaV2Config

# "su"

def get_rope_params_su(
    device: torch.Device,
    cfg: ExLlamaV2Config,
    base: float
):
    head_dim = int(cfg.head_dim * cfg.partial_rotary_factor)
    if cfg.scale_alpha_value and cfg.scale_alpha_value != 1.0:
        base *= cfg.scale_alpha_value ** (cfg.head_dim / (cfg.head_dim - 2))

    a = cfg.max_seq_len
    b = cfg.original_max_seq_len
    if a > b:
        ext_factors = torch.tensor(cfg.scale_long_factor, dtype = torch.float32, device = device)
        scaling_factor = math.sqrt(1 + math.log(a / b) / math.log(b))
    else:
        ext_factors = torch.tensor(cfg.scale_short_factor, dtype = torch.float32, device = device)
        scaling_factor = 1.0

    inv_freq = 1.0 / (ext_factors * base ** (torch.arange(0, head_dim, 2, device = device).float() / head_dim))
    return inv_freq, scaling_factor

# Llama 3.1

def get_rope_params_llama3(
    device: torch.Device,
    cfg: ExLlamaV2Config,
    base: float
):
    head_dim = int(cfg.head_dim * cfg.partial_rotary_factor)
    if cfg.scale_alpha_value and cfg.scale_alpha_value != 1.0:
        base *= cfg.scale_alpha_value ** (cfg.head_dim / (cfg.head_dim - 2))

    def apply_scaling(
        freqs: torch.Tensor,
        scale_factor: float = 8,
        low_freq_factor: float = 1,
        high_freq_factor: float = 4,
        old_context_len: int = 8192,  # original llama3 length
    ):
        low_freq_wavelen = old_context_len / low_freq_factor
        high_freq_wavelen = old_context_len / high_freq_factor
        new_freqs = []

        for freq in freqs:
            wavelen = 2 * math.pi / freq
            if wavelen < high_freq_wavelen:
                new_freqs.append(freq)
            elif wavelen > low_freq_wavelen:
                new_freqs.append(freq / scale_factor)
            else:
                assert low_freq_wavelen != high_freq_wavelen
                smooth = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
                new_freqs.append((1 - smooth) * freq / scale_factor + smooth * freq)
        return torch.tensor(new_freqs, dtype = freqs.dtype, device = freqs.device)

    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    inv_freq = apply_scaling(
        inv_freq,
        cfg.l3_rope_factor,
        cfg.l3_rope_low_freq_factor,
        cfg.l3_rope_high_freq_factor,
        cfg.l3_rope_original_max_position_embeddings,
    )
    return inv_freq, 1.0

# YaRN
# Bit-matched to transformers 5.x modeling_rope_utils._compute_yarn_parameters
# (verified against the installed reference on the dev rig). Key semantics:
#   * the correction range uses ORIGINAL_max_position_embeddings (the pretraining
#     context), NOT the runtime max_seq_len;
#   * beta_fast/beta_slow come from the config (Mistral Medium 3.5: 4/1, not the
#     paper-default 32/1);
#   * the attention factor is attention_factor, else the mscale/mscale_all_dim
#     ratio when BOTH are nonzero, else 0.1*ln(factor)+1;
#   * yarn applies unconditionally -- a model trained with yarn uses it at every
#     sequence length (the old max_seq_len>original gate silently disabled it).

def get_rope_params_yarn(
    device: torch.Device,
    cfg: ExLlamaV2Config,
    base: float,
):
    head_dim = int(cfg.head_dim * cfg.partial_rotary_factor)

    if cfg.scale_alpha_value and cfg.scale_alpha_value != 1.0:
        base *= cfg.scale_alpha_value ** (cfg.head_dim / (cfg.head_dim - 2))

    factor = cfg.yarn_rope_factor
    original_max_position_embeddings = \
        cfg.yarn_rope_original_max_position_embeddings or cfg.max_seq_len

    def _get_mscale(scale, mscale=1.0):
        if scale <= 1:
            return 1.0
        return 0.1 * mscale * math.log(scale) + 1.0

    attention_factor = cfg.yarn_rope_attention_factor
    if attention_factor is None:
        mscale = cfg.yarn_rope_mscale
        mscale_all_dim = cfg.yarn_rope_mscale_all_dim
        if mscale and mscale_all_dim:
            attention_factor = float(_get_mscale(factor, mscale) / _get_mscale(factor, mscale_all_dim))
        else:
            attention_factor = _get_mscale(factor)
    scaling_factor = attention_factor

    beta_fast = cfg.yarn_rope_beta_fast or 32
    beta_slow = cfg.yarn_rope_beta_slow or 1

    # Compute the inverse frequencies
    def find_correction_dim(num_rotations, dim, base, max_position_embeddings):
        """Inverse dimension formula to find the dimension based on the number of rotations"""
        return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot, dim, base, max_position_embeddings):
        """Find dimension range bounds based on rotations"""
        low = math.floor(find_correction_dim(low_rot, dim, base, max_position_embeddings))
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_position_embeddings))
        return max(low, 0), min(high, dim - 1)

    def linear_ramp_factor(min, max, dim):
        if min == max:
            max += 0.001  # Prevent singularity

        linear_func = (torch.arange(dim, dtype = torch.float32) - min) / (max - min)
        ramp_func = torch.clamp(linear_func, 0, 1)
        return ramp_func

    # Note on variable naming: "interpolation" comes from the original technique, where we interpolate the position IDs
    # to expand the possible context length. In other words, interpolation = apply scaling factor.
    pos_freqs = base ** (torch.arange(0, head_dim, 2).float().to(device) / head_dim)
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (factor * pos_freqs)

    low, high = find_correction_range(beta_fast, beta_slow, head_dim, base, original_max_position_embeddings)

    # Get n-dimensional rotational scaling corrected for extrapolation
    inv_freq_extrapolation_factor = 1 - linear_ramp_factor(low, high, head_dim // 2).float().to(device)
    inv_freq = (
            inv_freq_interpolation * (1 - inv_freq_extrapolation_factor)
            + inv_freq_extrapolation * inv_freq_extrapolation_factor
    )

    return inv_freq, scaling_factor

# Default

def get_rope_params_default(
    device: torch.Device,
    cfg: ExLlamaV2Config,
    base: float,
    head_dim: int | None = None,
):
    """
    Standard RoPE over the first ``head_dim * partial_rotary_factor`` dimensions.

    :param head_dim:
        Override for the per-layer head dim. Gemma-4's global layers are 512 while the sliding
        layers are 256, so the caller must pass the layer's own head_dim rather than letting this
        read ``cfg.head_dim``.
    """
    if head_dim is None:
        head_dim = int(cfg.head_dim * cfg.partial_rotary_factor)

    if cfg.scale_alpha_value and cfg.scale_alpha_value != 1.0:
        base *= cfg.scale_alpha_value ** (head_dim / (head_dim - 2))

    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device = device).float() / head_dim))
    return inv_freq, 1.0


# Proportional (Gemma-4 global attention layers)

def get_rope_params_proportional(
    device: torch.Device,
    cfg: ExLlamaV2Config,
    base: float,
    head_dim: int,
    rope_proportion: float,
):
    """
    Proportional RoPE: only the first ``rope_proportion`` fraction of the head is rotated; the
    remaining dimensions pass through untouched.

    Ported from ``exllamav3/util/rope.py:252`` ``_rope_params_proportional``.

    The critical detail is that the divisor is the **full head_dim**, not ``rope_angles * 2``. That
    is what makes the rotation "proportional": the rotated frequencies are computed as if they
    spanned the whole head, then the non-rotated tail is zero-filled. Zero frequencies produce
    ``sin = 0`` and ``cos = 1``, i.e. the identity, for the tail.

    :param head_dim:
        The layer's full head dim (512 for Gemma-4 global layers).

    :param rope_proportion:
        ``partial_rotary_factor`` from the config (0.25 for Gemma-4).
    """

    rope_angles = int(rope_proportion * head_dim // 2)

    inv_freq_rotated = 1.0 / (
        base ** (
            torch.arange(0, 2 * rope_angles, 2, dtype = torch.int64, device = device).float() / head_dim
        )
    )

    nope_angles = head_dim // 2 - rope_angles
    if nope_angles > 0:
        inv_freq = torch.cat(
            (
                inv_freq_rotated,
                torch.zeros(nope_angles, dtype = torch.float32, device = device),
            ),
            dim = 0,
        )
    else:
        inv_freq = inv_freq_rotated

    return inv_freq, 1.0


def get_rope_params(
    device: torch.Device,
    cfg: ExLlamaV2Config,
    base: float,
    head_dim: int | None = None,
    rope_type: str | None = None,
    rope_proportion: float | None = None,
):
    """
    Dispatch to the appropriate RoPE frequency computation.

    :param head_dim:
        Per-layer head dim. Defaults to ``cfg.head_dim``.

    :param rope_type:
        Explicit rope type (``"proportional"``, ``"default"``). When None, falls back to the
        ``cfg.alt_rope_method`` dispatch used by every non-Gemma-4 architecture.

    :param rope_proportion:
        ``partial_rotary_factor`` for proportional rope.
    """

    if rope_type == "proportional":
        assert head_dim is not None, "proportional rope requires an explicit head_dim"
        assert rope_proportion is not None, "proportional rope requires rope_proportion"
        inv_freq, scaling_factor = get_rope_params_proportional(
            device, cfg, base, head_dim, rope_proportion
        )
        if cfg.arch.lm.rope_freq_half:
            inv_freq = inv_freq.half()
        return inv_freq, scaling_factor

    if cfg.alt_rope_method == "su":
        inv_freq, scaling_factor = get_rope_params_su(device, cfg, base)
    elif cfg.alt_rope_method == "llama3":
        inv_freq, scaling_factor = get_rope_params_llama3(device, cfg, base)
    elif cfg.alt_rope_method == "yarn":
        inv_freq, scaling_factor = get_rope_params_yarn(device, cfg, base)
    else:
        inv_freq, scaling_factor = get_rope_params_default(device, cfg, base, head_dim)

    if cfg.arch.lm.rope_freq_half:
        inv_freq = inv_freq.half()
    return inv_freq, scaling_factor
