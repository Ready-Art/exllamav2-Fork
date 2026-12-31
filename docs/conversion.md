# Conversion & quantization

Quantize to EXL2 or EXL2.5 with `convert.py`. Format rules and the EXL2.5 flags:
[EXL2.5 format](exl25-format.md). All converter arguments, hardware requirements and the
multi-GPU process: [doc/convert.md](../doc/convert.md).

## Basic conversion

```sh
python convert.py -i <hf_fp16_model> -o <work_dir> -cf <out_dir> \
    -b 6.0 -hb 16 -d 0,1,2,3 -crs on
```

- `-b` target bits-per-weight, `-hb 16` fp16 head (**required for the MP backend** and for
  EXL2.5 Hadamard — see [Multi-GPU inference](multi-gpu.md)).
- `-o` work directory (calibration trajectory), `-cf` final output directory.
- EXL2.5 presets: `-x25u 6 -x25h -x25a` (quality) or `-x25u 4` (speed/size); `-x25rtn` for the
  fast RTN lane.

## Multi-GPU quantization

`-d 0,1,2,3` distributes *independent tensors* across devices — tensors are never split. The
first entry is the primary. Quantization workers release the GIL so the devices actually run
concurrently, and Hessian inversion is sharded by group across the `-d` devices instead of
running entirely on the primary. `-crs on` additionally shards *calibration rows* across
devices (one module replica each); it is **off by default** because it needs VRAM for a replica
per device, and a device that cannot hold one is dropped.

Several conversions can run **in parallel on separate GPUs from one venv** — see
[doc/convert.md](../doc/convert.md#running-several-conversions-in-parallel).

## Very large models (e.g. 128B): two-pass

Split measurement from quantization so the measurement pass does not have to co-reside with
the quant working set:

```sh
python convert.py -i <hf_model> -o <work> -om measurement.json ...   # pass 1: measure only
python convert.py -i <hf_model> -o <work> -cf <out> -m measurement.json ...  # pass 2: quantize
```

Use the same format flags on both passes. During measurement the live checkpoint is
`job_new.json`; to resume an interrupted measurement, copy it to `job.json` and rerun.

## Rules that prevent bad checkpoints

- **Fresh work directory for the compile pass.** Never point `-m` at the measurement work dir:
  it exits rc=0 with "Job is already finished" and quantizes nothing. Verify the output dir
  actually contains config.json + safetensors.
- **Don't resume across converter code changes** — the calibration trajectory must match the
  code that produced it (`-nr` clears a work dir).
- **Check the final `calibration perplexity (quant)` line:** single/low-double digits is
  healthy; thousands or more means the conversion failed.
- **Validate coherence after conversion** — a greedy decode sample of the compiled checkpoint
  before shipping it. A clean exit code is not proof of a good model.
- GGUF sources: dequantize to HF fp16 first (transformers 5.x supports `gguf_file=`), and name
  the output with its provenance.

## Related

[EXL2.5 format](exl25-format.md) · [Model support](model-support.md) ·
[doc/convert.md](../doc/convert.md)
