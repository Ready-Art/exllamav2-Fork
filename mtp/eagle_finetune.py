"""Phase 2 of EAGLE-on-Behemoth fine-tuning: train the EAGLE module on cached states.

Loads the fp8 EAGLE checkpoint into a trainable fp16 module (fc_in + 2 Mistral layers +
norm), freezes the target embed/lm_head (from the original BF16 Behemoth), and fine-tunes
with EAGLE's teacher-forced objective: feature-regression MSE on the next post-norm hidden
+ token cross-entropy through the frozen lm_head. FSDP full-shard across all GPUs keeps the
~3B trainable module + AdamW states within 24 GB/GPU; activation checkpointing bounds
activations. Data is memmapped from the Phase-1 cache (never loaded fully into RAM).

Launch (4 GPUs):
  torchrun --nproc_per_node=4 mtp/eagle_finetune.py \
      --eagle /home/westfox35/exl2work/models/Mistral-Medium-3.5-128B-EAGLE \
      --target /home/westfox35/exl2work/models/Behemoth-128B-v3 \
      --states /cache/eagle_states --out /cache/eagle_behemoth_ft \
      --seq-len 1024 --epochs 2 --lr 1e-5 --token-loss-weight 0.1

Saves a consolidated.safetensors (fp16, original key layout) + params.json that the fork's
EAGLE loader reads directly (fp16 weights need no qscale). Re-quantize to INT8 for serving.
"""
import argparse, json, math, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy, MixedPrecision
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------- yarn rope
def yarn_inv_freq(hd, base, factor, orig, beta_fast=4.0, beta_slow=1.0, device="cuda"):
    def cd(rot):
        return hd * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(base))
    low = max(math.floor(cd(beta_fast)), 0)
    high = min(math.ceil(cd(beta_slow)), hd - 1)
    if low == high:
        high += 0.001
    pos_freqs = base ** (torch.arange(0, hd, 2, device=device).float() / hd)
    extrap = 1.0 / pos_freqs
    interp = 1.0 / (factor * pos_freqs)
    ramp = torch.clamp((torch.arange(hd // 2, device=device).float() - low) / (high - low), 0, 1)
    return interp * ramp + extrap * (1 - ramp)


def yarn_sincos(positions, inv_freq, attn_factor, device):
    freqs = torch.einsum("i,j->ij", positions.float().to(device), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return (emb.sin() * attn_factor), (emb.cos() * attn_factor)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q, k, sin, cos):
    # q (L, nq, hd), k (L, nkv, hd); sin/cos (L, hd)
    s = sin[:, None, :]; c = cos[:, None, :]
    q = q * c + rotate_half(q) * s
    k = k * c + rotate_half(k) * s
    return q, k


# ---------------------------------------------------------------- module
class RMSNorm(nn.Module):
    def __init__(self, h, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(h))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dt)


class EagleLayer(nn.Module):
    def __init__(self, H, nq, nkv, hd, I, eps):
        super().__init__()
        self.nq, self.nkv, self.hd = nq, nkv, hd
        self.attention_norm = RMSNorm(H, eps)
        self.wq = nn.Linear(H, nq * hd, bias=False)
        self.wk = nn.Linear(H, nkv * hd, bias=False)
        self.wv = nn.Linear(H, nkv * hd, bias=False)
        self.wo = nn.Linear(nq * hd, H, bias=False)
        self.ffn_norm = RMSNorm(H, eps)
        self.w1 = nn.Linear(H, I, bias=False)
        self.w3 = nn.Linear(H, I, bias=False)
        self.w2 = nn.Linear(I, H, bias=False)

    def forward(self, x, sin, cos):
        L = x.shape[0]
        xn = self.attention_norm(x)
        q = self.wq(xn).view(L, self.nq, self.hd)
        k = self.wk(xn).view(L, self.nkv, self.hd)
        v = self.wv(xn).view(L, self.nkv, self.hd)
        q, k = apply_rope(q, k, sin, cos)
        q = q.transpose(0, 1).unsqueeze(0)  # (1, nq, L, hd)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        ao = ao.squeeze(0).transpose(0, 1).reshape(L, self.nq * self.hd)
        x = x + self.wo(ao)
        xn = self.ffn_norm(x)
        x = x + self.w2(F.silu(self.w1(xn)) * self.w3(xn))
        return x


class EagleModule(nn.Module):
    def __init__(self, H, nq, nkv, hd, I, nl, eps):
        super().__init__()
        self.fc = nn.Linear(2 * H, H, bias=False)
        self.layers = nn.ModuleList([EagleLayer(H, nq, nkv, hd, I, eps) for _ in range(nl)])
        self.norm = RMSNorm(H, eps)

    def forward(self, emb, hin, sin, cos):
        x = self.fc(torch.cat([emb, hin], dim=-1))
        for layer in self.layers:
            x = layer(x, sin, cos)   # activation checkpointing applied via FSDP wrapper
        return self.norm(x)


# ---------------------------------------------------------------- loading
def deq(f, key):
    w = f.get_tensor(key + ".weight")
    if w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        s = f.get_tensor(key + ".qscale_weight").float()
        w = (w.to(torch.float32) * s).half()
    else:
        w = w.half()
    return w.contiguous()


def build_eagle(eagle_dir):
    p = json.load(open(os.path.join(eagle_dir, "params.json")))
    H, nq, nkv, hd = p["dim"], p["n_heads"], p["n_kv_heads"], p["head_dim"]
    I, nl, eps = p["hidden_dim"], p["n_layers"], p["norm_eps"]
    m = EagleModule(H, nq, nkv, hd, I, nl, eps)
    f = safe_open(os.path.join(eagle_dir, "consolidated.safetensors"), framework="pt")
    m.fc.weight.data.copy_(deq(f, "eagle_linear"))
    for l in range(nl):
        pre = f"layers.{l}"
        L = m.layers[l]
        L.attention_norm.weight.data.copy_(f.get_tensor(f"{pre}.attention_norm.weight").half())
        L.ffn_norm.weight.data.copy_(f.get_tensor(f"{pre}.ffn_norm.weight").half())
        for dst, key in (("wq", "attention.wq"), ("wk", "attention.wk"),
                         ("wv", "attention.wv"), ("wo", "attention.wo"),
                         ("w1", "feed_forward.w1"), ("w2", "feed_forward.w2"),
                         ("w3", "feed_forward.w3")):
            getattr(L, dst).weight.data.copy_(deq(f, f"{pre}.{key}"))
    m.norm.weight.data.copy_(f.get_tensor("norm.weight").half())
    return m, p


def load_target_tensor(target_dir, key, device):
    idx_path = os.path.join(target_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        idx = json.load(open(idx_path))
        shard = idx["weight_map"][key]
        fp = os.path.join(target_dir, shard)
    else:
        fp = os.path.join(target_dir, "model.safetensors")
    with safe_open(fp, framework="pt") as f:
        return f.get_tensor(key).to(device).half()


# ---------------------------------------------------------------- data
class StateWindowDataset(torch.utils.data.IterableDataset):
    def __init__(self, states_dir, seq_len, rank, world):
        meta = json.load(open(os.path.join(states_dir, "meta.json")))
        self.N, self.H = meta["total_tokens"], meta["hidden_size"]
        self.seq = seq_len
        self.hidden = np.memmap(os.path.join(states_dir, "hidden.bin"), dtype=np.float16,
                                mode="r", shape=(self.N, self.H))
        self.tokens = np.memmap(os.path.join(states_dir, "tokens.bin"), dtype=np.int32,
                                mode="r", shape=(self.N,))
        self.rank, self.world = rank, world

    def __iter__(self):
        g = torch.Generator().manual_seed(1234 + self.rank)
        L = self.seq
        while True:
            start = int(torch.randint(0, self.N - L - 1, (1,), generator=g).item())
            tok = torch.from_numpy(self.tokens[start:start + L].astype(np.int64))
            hid = torch.from_numpy(np.ascontiguousarray(self.hidden[start:start + L]))
            yield tok, hid


# ---------------------------------------------------------------- save
def save_checkpoint(eagle_fsdp, p, out_dir):
    from torch.distributed.fsdp import FullStateDictConfig, StateDictType
    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(eagle_fsdp, StateDictType.FULL_STATE_DICT, cfg):
        sd = eagle_fsdp.state_dict()
    if dist.get_rank() != 0:
        return
    os.makedirs(out_dir, exist_ok=True)
    H = p["dim"]
    out = {}
    out["eagle_linear.weight"] = sd["fc.weight"].half()
    for l in range(p["n_layers"]):
        pre = f"layers.{l}"
        out[f"{pre}.attention_norm.weight"] = sd[f"layers.{l}.attention_norm.weight"].half()
        out[f"{pre}.ffn_norm.weight"] = sd[f"layers.{l}.ffn_norm.weight"].half()
        for dst, key in (("wq", "attention.wq"), ("wk", "attention.wk"),
                         ("wv", "attention.wv"), ("wo", "attention.wo"),
                         ("w1", "feed_forward.w1"), ("w2", "feed_forward.w2"),
                         ("w3", "feed_forward.w3")):
            out[f"{pre}.{key}.weight"] = sd[f"layers.{l}.{dst}.weight"].half()
    out["norm.weight"] = sd["norm.weight"].half()
    save_file(out, os.path.join(out_dir, "consolidated.safetensors"))
    json.dump(p, open(os.path.join(out_dir, "params.json"), "w"), indent=1)
    print(f"[ft] saved fine-tuned EAGLE -> {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eagle", required=True)
    ap.add_argument("--target", required=True, help="original BF16 Behemoth (embed/lm_head)")
    ap.add_argument("--states", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--token-loss-weight", type=float, default=0.1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=500)
    args = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)

    eagle, p = build_eagle(args.eagle)
    eagle = eagle.to(dev).half()
    H, nq, nkv, hd = p["dim"], p["n_heads"], p["n_kv_heads"], p["head_dim"]
    yarn = p["yarn"]
    inv_freq = yarn_inv_freq(hd, p["rope_theta"], yarn["factor"],
                             yarn["original_max_position_embeddings"], device=dev)
    attn_factor = 0.1 * math.log(yarn["factor"]) + 1.0 if yarn["factor"] > 1 else 1.0

    # frozen target embed + lm_head (replicated; no grad)
    # Embed stays on CPU: it is only a lookup yielding a small (seq, H) result, so
    # keeping the 3.2GB table off-GPU frees decisive VRAM. lm_head stays on GPU (GEMM).
    embed_w = load_target_tensor(args.target, "model.embed_tokens.weight", torch.device("cpu"))
    head_w = load_target_tensor(args.target, "lm_head.weight", dev)
    embed_w.requires_grad_(False); head_w.requires_grad_(False)

    # Per-layer FSDP units + FSDP activation checkpointing: only one layer's params
    # (~1.4GB) are all-gathered at a time, vs ~5.7GB for a single whole-module unit
    # (which OOMs the 24GB card in backward alongside embed/head + optimizer).
    import functools
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        apply_activation_checkpointing, checkpoint_wrapper, CheckpointImpl)
    auto_policy = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={EagleLayer})
    mp = MixedPrecision(param_dtype=torch.float16, reduce_dtype=torch.float32, buffer_dtype=torch.float16)
    eagle = FSDP(eagle, sharding_strategy=ShardingStrategy.FULL_SHARD,
                 auto_wrap_policy=auto_policy, mixed_precision=mp,
                 device_id=local_rank, use_orig_params=True)
    apply_activation_checkpointing(
        eagle, checkpoint_wrapper_fn=functools.partial(
            checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
        auto_wrap_policy=auto_policy)
    try:
        from bitsandbytes.optim import AdamW8bit
        opt = AdamW8bit(eagle.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
        if rank == 0:
            print("[ft] using AdamW8bit (8-bit optimizer states)", flush=True)
    except ImportError:
        opt = torch.optim.AdamW(eagle.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    ds = StateWindowDataset(args.states, args.seq_len, rank, world)
    it = iter(ds)
    meta = json.load(open(os.path.join(args.states, "meta.json")))
    steps_per_epoch = max(1, meta["total_tokens"] // (args.seq_len * world * args.grad_accum))
    total_steps = int(steps_per_epoch * args.epochs)
    if rank == 0:
        print(f"[ft] {meta['total_tokens']} tokens, {total_steps} steps "
              f"({steps_per_epoch}/epoch), world={world}, seq={args.seq_len}", flush=True)

    positions = torch.arange(args.seq_len - 2, device=dev)
    sin, cos = yarn_sincos(positions, inv_freq, attn_factor, dev)
    L = args.seq_len
    eagle.train()
    step = 0
    while step < total_steps:
        opt.zero_grad(set_to_none=True)
        acc_loss = 0.0
        for _ in range(args.grad_accum):
            tok, hid = next(it)
            tok = tok.to(dev); hid = hid.to(dev).half()
            with torch.no_grad():
                emb = F.embedding(tok[1:L - 1].cpu(), embed_w).to(dev)
            out = eagle(emb, hid[0:L - 2], sin, cos)
            loss_feat = F.mse_loss(out.float(), hid[1:L - 1].float())
            # Chunked token loss: avoids materializing the full (seq x 131072) logits
            # + fp32 softmax at once (the dominant transient VRAM cost).
            tt = tok[2:L]
            loss_tok = out.new_zeros((), dtype=torch.float32)
            for i in range(0, out.shape[0], 256):
                lg = F.linear(out[i:i + 256], head_w).float()
                loss_tok = loss_tok + F.cross_entropy(lg, tt[i:i + 256], reduction="sum")
            loss_tok = loss_tok / out.shape[0]
            loss = loss_feat + args.token_loss_weight * loss_tok
            (loss / args.grad_accum).backward()
            acc_loss += loss.item() / args.grad_accum
        torch.nn.utils.clip_grad_norm_(eagle.parameters(), 1.0)
        opt.step()
        step += 1
        if rank == 0 and step % 20 == 0:
            print(f"[ft] step {step}/{total_steps} loss={acc_loss:.4f} "
                  f"(feat={loss_feat.item():.4f} tok={loss_tok.item():.4f})", flush=True)
        if step % args.save_every == 0:
            save_checkpoint(eagle, p, args.out + f"-step{step}")
            dist.barrier()
            torch.cuda.empty_cache()
    save_checkpoint(eagle, p, args.out)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
