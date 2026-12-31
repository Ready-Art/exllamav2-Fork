# License & credits

## License

MIT, as upstream ExLlamaV2 — see [LICENSE](../LICENSE). This fork is not affiliated with the
original ExLlamaV2 authors.

## Credits

- **[turboderp](https://github.com/turboderp) and ExLlamaV2 contributors** — the original
  engine, EXL2 format, dynamic generator and kernels this fork builds on. All original credit
  belongs to them.
- **[TabbyAPI](https://github.com/theroyallab/tabbyAPI)** (kingbri, Splice86 and contributors) —
  the serving layer the [tabbyAPI-Fork](https://github.com/Ready-Art/tabbyAPI-Fork) extends
  (AGPLv3 on that side).
- **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)** — attention kernels
  (head_dim 512 on sm86, paged decode/prefill).
- **[Flash-Attention 2](https://github.com/Dao-AILab/flash-attention)** — attention kernels;
  prebuilt wheels via [mjun0812's releases](https://github.com/mjun0812/flash-attention-prebuild-wheels/releases).
- **[z-lab](https://huggingface.co/z-lab)** — DFlash block-diffusion drafting
  ([paper](https://arxiv.org/abs/2602.06036)).
- **EAGLE** — feature-recurrence speculative drafting (the Mistral-native EAGLE checkpoint
  ships with its own license).
- **[LACT](https://github.com/ilya-zlobintsev/LACT)** — GPU power limiting used on the test rig.

Model weights remain under their original licenses (Gemma terms, Qwen license, Mistral license,
community finetune licenses as published by their authors).
