# EXL2.5 quantization format

**EXL2.5** is this fork's next-generation quant format: the same EXL2 file container, plus
per-tensor opt-in upgrades for **speed** (a branchless fast-path GEMM built for Ampere / RTX 3090,
with a 16-row cap so batch-4 MTP verify reads the weights once) and **quality** (Hadamard
incoherence rotation + AWQ channel protection + Hessian-guided rounding at the same
bits-per-weight). Plain EXL2 models keep loading and running exactly as before.

## The one rule to understand (please read)

> **EXL2.5's new features require the EXL2.5 fast path. Mixed-bpw tensors revert to EXL2.**

Spelled out:

- A tensor converted **with** `--exl25_uniform_bits N` is an **EXL2.5 tensor**: one bit-width for
  the whole tensor, uniform groups, served by the new fast-path kernel. Hadamard
  (`--exl25_hadamard`) and AWQ (`--exl25_awq`) **only work on such tensors** — the fast path is
  what applies their activation transforms, and the loader refuses (loudly) to run them anywhere
  else.
- A tensor converted **without** `--exl25_uniform_bits` is a **classic mixed-bpw EXL2 tensor** and
  runs on the **original EXL2 kernel**, byte-for-byte unchanged. Nothing about EXL2.5 slows it
  down or changes its output.
- You can **mix both kinds in one model**. You still choose any model-wide BPW you like: either
  classic per-tensor mixed-bit allocation (EXL2 path), or different uniform bit-widths per
  tensor/type (EXL2.5 path), e.g. attention 6-bit + MLP 4-bit + fp16 head. What you cannot do is
  put Hadamard/AWQ on a mixed-bpw tensor — those require the uniform fast path by design.
- `EXL2_EXL25=0` is an A/B kill switch: it serves **plain uniform** tensors with the legacy kernel
  (same weights, slower) so you can measure the speedup. Hadamard/AWQ tensors are exempt — they
  always use the fast path, because the legacy kernel cannot produce correct results for them.
- **Tensor-core dot (default ON).** For 16-row batches (`m ≥ 16` — B=4 MTP verify windows,
  batched decode, 16-row prefill tails) the fast path dequantizes weights into fp16
  shared-memory tiles and runs the matmul on tensor-core MMA (`mma.m16n8k16`, fp32
  accumulation) instead of CUDA-core `hfma2` partials. Same format, same Hadamard/AWQ
  transforms, same output contract — only the dot changes. Smaller batches keep the original
  `hfma2` lane: the MMA's fixed 16-row tile costs more than an exact-`m` `hfma2` dot below 16
  rows, and single-row decode is bandwidth-bound anyway. `EXL2_EXL25_TC=0` is the A/B kill
  switch back to the `hfma2` dot at every `m`.

## Hadamard requires an fp16 head (HB16)

> **With `--exl25_hadamard`, use `-hb 16`.** If you quantize the head (`-hb 6` etc.), the converter
> **skips Hadamard on the lm_head tensor** (prints a warning; the head is quantized unrotated).
> The output head is the most quality-sensitive tensor in the model; keep it fp16 when using
> Hadamard. HB16 is also required by the MP backend — see [Multi-GPU inference](multi-gpu.md).

## Converting to EXL2.5

```sh
# Uniform 6-bit fast path + Hadamard + AWQ, fp16 head (recommended quality preset)
python convert.py -i <hf_fp16_model> -o <work_dir> -cf <out_dir> \
    -b 6.0 -hb 16 -x25u 6 -x25h -x25a -d 0,1,2,3 -crs on

# Uniform 4-bit fast path (speed/size preset), no rotation
python convert.py -i <hf_fp16_model> -o <work_dir> -cf <out_dir> \
    -b 4.0 -hb 16 -x25u 4
```

| Flag | Meaning |
|---|---|
| `-x25u / --exl25_uniform_bits N` | EXL2.5 uniform fast path at N bits (2/3/4/5/6/8). 0/absent = classic EXL2. |
| `-x25g / --exl25_group_size G` | Uniform group size along K (32/64/128/256; K must divide). Default 128. Hadamard/AWQ tensors use ≤128. |
| `-x25h / --exl25_hadamard` | K-side Hadamard incoherence: weights pre-rotated at conversion, activations rotated inside the GEMM (free at inference). Lower quant error at the same bpw. Requires `-x25u` and `-hb 16`. |
| `-x25a / --exl25_awq` | AWQ-style per-channel protection from calibration data. Requires `-x25u`. |
| `-x25rtn` | RTN fast lane: per-group round-to-nearest instead of the GPTQ recursion — near-identical quality at high bpw, much faster conversion. Keeps HAD/AWQ/identity perms. |

The converted model runs on the normal load path — tags are self-describing in the safetensors,
no config switch needed (TabbyAPI picks it up automatically; the fork's CUDA extension must be
built from this branch). MoE expert tensors get the same treatment automatically (the fused MoE
kernel serves EXL2.5 experts with routing weights). Engram (hashed n-gram) tables have their own
scalar row format + converter (`python -m exllamav2.conversion.convert_ngram`) and module
(`exllamav2.ngram_embedding`), RAM-resident or disk-streaming — no trellis, Ampere-friendly.

**Conversion notes:**

- Use a **fresh work directory** for each job (`-o`, or `-nr` to clear an existing one). Do not
  resume a job across converter code changes — the calibration trajectory in the work dir must
  match the code that produced it. A compile pass pointed at a finished measurement dir exits
  rc=0 with "Job is already finished" and quantizes **nothing** — always verify the output dir
  actually contains config.json + safetensors.
- Several conversions can run **in parallel on separate GPUs from one venv** — see
  [Conversion](conversion.md) and [doc/convert.md](../doc/convert.md#running-several-conversions-in-parallel).
- After conversion, check the final `calibration perplexity (quant)` line: single/low-double
  digits is healthy; thousands or more means the conversion failed.
- **Validate coherence after any conversion** (a greedy decode sample) before shipping a
  checkpoint — a clean compile exit code is not proof of a good model.

## Related

[Conversion](conversion.md) · [KV & weight quantization](kv-and-quantization.md) ·
[Model support](model-support.md) · [doc/convert.md](../doc/convert.md)
