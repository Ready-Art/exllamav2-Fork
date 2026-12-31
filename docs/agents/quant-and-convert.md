# Quantization and conversion (EXL2 / EXL2.5)

## Contents
- [Entry points](#entry-points)
- [Conversion package](#conversion-package)
- [EXL2.5 format notes](#exl25-format-notes)
- [Two-pass workflow + pitfalls](#two-pass-workflow--pitfalls)

## Entry points

| File | Responsibility |
|------|----------------|
| `convert.py` | CLI: measurement (`-om`) and compile (`-m`) passes, EXL2 (`-x`) / EXL2.5 (`-x25`) lanes, RTN fast lane (`-x25rtn`), uniform mode (`-x25u`, skips the variant grid), HB16 head (`-hb 16`), multi-GPU (`-d`/`-dr`/`-crs`). |
| `convert_nemochonk.py`, `convert_nemochonk_vision.py`, `convert_tekken_tokenizer.py` | Model-specific converters. |
| `exllamav2/conversion/` | The quantization engine (below). |
| `exllamav2/hadamard/` | Hadamard matrices (HAD transform tables) + primes. |
| `exllamav2/qshuffle.py` | HAD/AWQ permutation shuffles applied at load/quant. |
| `exllamav2/requant.py` | Requantization between formats. |
| `util/` | Helper converters (safetensors, shard/unshard, KLD estimate). |
| `scripts/` | Multi-GPU conversion launchers. |
| `doc/convert.md` | End-user conversion docs. |

## Conversion package

| File | Responsibility |
|------|----------------|
| `adaptivegptq.py` | GPTQ recursion (per-tensor O(out·in²) + Hessian inversion O(in³)); `quantize_exl25_rtn()` RTN fast lane (per-group, no error propagation; keeps HAD/AWQ/identity-perm via `prepare_hessian(no_h_inv)`). |
| `measure.py` | Measurement pass: per-layer variant grid + calibration perplexity; writes `measurement.json`. |
| `compile.py` | Compile pass: quantizes tensors using measurement; writes safetensors + config + index. |
| `quantize.py` / `qparams.py` | Quantization math / parameter resolution. |
| `optimize.py` / `schedule.py` | Variant optimization / job scheduling. |
| `calib.py` / `standard_cal_data/` / `tokenize.py` | Calibration data. |
| `convert_exl2.py` / `convert_ngram.py` | Format writers. |
| `devices.py` / `stager.py` | Multi-GPU placement / staging. |
| `bot_status.py` | Progress reporting. |

## EXL2.5 format notes

- Uniform bpw modes (e.g. 6U/8U) with HAD + AWQ; HB16 = fp16 head block (or
  int8/q6/int4 head via `head_weights`).
- RTN lane (`-x25rtn`): near-identical quality at high bpw, much faster;
  GPTQ stays the default. Python-only (uses existing `quantize_range_inplace`).
- Tensor-core dot kernel for m≥16; row cap m8 for verify windows.
- Compile must write a FRESH safetensors index (a stale copied index is a
  known bug class — verify tensor counts/shards after compile).

## Two-pass workflow + pitfalls

```sh
python convert.py -i <hf_or_gguf_dir> -o <work> -om <measure_dir>   # measure
python convert.py -i <src> -o <work> -m <measure_dir> -x25 ...      # compile
```

- **Compile MUST use a FRESH work dir**, never the measurement dir: the
  measurement leaves `job_new.json` progress="finished"; resuming it prints
  "Job is already finished" and exits **rc=0 with nothing quantized** (false
  success). Verify the output dir actually has config.json + safetensors.
- During measurement the live checkpoint is `job_new.json` (job.json appears
  at completion). Resume: copy `job_new.json` → `job.json`, rerun.
- Completion monitors must key on OUTPUT artifacts (measurement.json /
  safetensors), not log markers (stale logs false-fire).
- GGUF sources: dequant to HF fp16 first (transformers 5.x `gguf_file=`), with
  tripwire checks; name outputs with provenance (`fromGGUF`).
- **Always validate coherence after a GGUF→EXL2.5 conversion** (greedy decode
  sample) before shipping — quant compile rc=0 is not proof of a good model.

## Tasks touching these files

| Task | Start at |
|------|----------|
| Conversion speed | adaptivegptq.py (RTN lane, hessian skip), schedule.py |
| New model quant support | conversion block_map + architecture.py + convert driver |
| Quality regression | measure.py grid, calib data, HAD/AWQ perms (qshuffle) |
| Compile crash / bogus output | compile.py index write, fresh-workdir rule |
