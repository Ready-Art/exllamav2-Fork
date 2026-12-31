# Multi-GPU inference

Two tensor-parallel backends: **single-process TP (SP)** for simplicity, and the
**multiprocess backend (MP)** — one worker process per GPU — for higher decode throughput
(the primary, optimized path).

## Single-process tensor parallelism

```python
from exllamav2 import ExLlamaV2, ExLlamaV2Config, ExLlamaV2Tokenizer
from exllamav2.cache import ExLlamaV2Cache_TP, ExLlamaV2Cache_SWA

config = ExLlamaV2Config(); config.model_dir = "<model>"; config.prepare()
model = ExLlamaV2(config)
model.load_tp([20, 20, 20, 20],                       # VRAM (GiB) per GPU
              expect_cache_tokens=config.max_seq_len,
              expect_cache_base=ExLlamaV2Cache_SWA)    # SWA ring cache for Gemma-4
cache = ExLlamaV2Cache_TP(model, base=ExLlamaV2Cache_SWA, max_seq_len=config.max_seq_len)
```

## Multiprocess backend (MP)

One worker per GPU for higher decode throughput:

```python
from exllamav2.tp_mp import TPProcessGroup
pg = TPProcessGroup("<model>", [20.0]*4, max_seq_len, max_seq_len, "ExLlamaV2Cache_SWA")
pg.start()
logits = pg.forward(input_ids, 0, n_prompt, 1, True)   # prefill
# ... decode with pg.forward(...) / pg.forward_state(...)
pg.close()
```

> **MP requires an fp16 lm_head (HB16).** The multiprocess head is vocab-parallel:
> each rank shards contiguous fp16 head rows and the logits shards are allgathered
> in `forward`. A quantized head (`-hb 8`/`-hb 6`, an `...-HB8` checkpoint) cannot be
> vocab-sharded (EXL2's `q_perm` output-channel ordering means contiguous row slices
> are not vocab slices), and the replicated fallback `EXL2_TP_VOCAB_HEAD=0` fails to
> load (dequantization scratch undersized). **Quantize with `-hb 16` for the MP
> backend.** HB16 is also required for EXL2.5 Hadamard — see [EXL2.5 format](exl25-format.md).
> (Weight-only head quantization at *load time* — `head_weights: int8|q6|int4` on an HB16
> checkpoint — is supported and keeps the vocab-parallel layout.)

## MTP speculative decoding

Through the streaming generator (SP) or the MP driver:

```python
from exllamav2.generator import ExLlamaV2StreamingGenerator
from exllamav2.mtp_drafter import Gemma4AssistantDrafter

drafter = Gemma4AssistantDrafter(model, "<gemma-4-assistant-drafter-dir>",
                                 device=0, num_draft_tokens=6)
gen = ExLlamaV2StreamingGenerator(model, cache, tokenizer,
                                  mtp_drafter=drafter, num_speculative_tokens=6)
gen.begin_stream(input_ids, settings, token_healing=True)
```

For MP use `MTPMPDriver` / `MTPMPBatchDriver` (`exllamav2/mtp_mp.py`); usage examples are in
[examples/](../examples/). Greedy MTP matches plain autoregressive output except for rare fp16
near-tie flips between the verify-window and single-token decode attention kernels on long
prose. Protocol details: [Drafting](drafting.md).

## GPU count (2 / 3 / 4; 5+ head-count limit)

TP shards the KV heads with a largest-remainder integer split, so **uneven GPU counts work**.
On Gemma-4-31B the two attention geometries split independently (e.g. on **3 GPUs**: sliding
kv 16 → 6/5/5, full-attention kv 4 → 2/1/1). The MP path supports **2, 3 and 4 GPUs**.

**5+ GPUs are limited by the model's KV-head count:** every rank must hold at least one KV head
on every layer. Gemma-4's full-attention layers have only **4** KV heads, so a fifth rank would
hold zero full-layer heads — there is no KV-head replication, so **5 GPUs is not supported for
Gemma-4**. A model with ≥ `world_size` KV heads on every layer can use 5+.

When nkv < world on some layers, `EXL2_TP_KV_GROUP=1` (default) gives each rank ONE KV head +
its Q shard (head-group sharding) instead of replicating the whole attention block.

## VRAM notes

- Per-slot KV scales with `cache_size` and batch size; quantized KV cuts it ~50–75% — see
  [KV & weight quantization](kv-and-quantization.md). Idle conversations can tier to host
  RAM/disk instead of holding VRAM — see [Prompt cache](prompt-cache.md).
- Large eager prefill shapes use fresh allocator-recycled buffers; graph-mode and
  decode/verify-sized shapes use stable-address cached buffers (CUDA graphs bake addresses).
- If VRAM climbs on a long session, `EXL2_VRAM_WATCH=1` + `EXL2_VRAM_CENSUS=1` print a
  live-tensor census with per-category deltas, and `EXL2_VRAM_REFS=1` names the object holding
  each growing category.

## Related

[Server](server.md) · [Architecture](architecture.md) ·
[KV & weight quantization](kv-and-quantization.md) · [Prompt cache](prompt-cache.md)
