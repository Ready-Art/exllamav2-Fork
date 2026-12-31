# Installation

Tested combination: **Ubuntu 26.10, Python 3.12.15, torch 2.15.0+cu132, CUDA toolkit 13.5
(`nvcc` on `PATH`), FlashInfer 0.7.4, flash-attn 2.8.3**, 4× RTX 3090 (sm86).

Requirements:

- **Python 3.12** and a CUDA build of [PyTorch](https://pytorch.org/get-started/locally/).
  Install torch **before** building the fork — `setup.py` compiles the CUDA extension against it.
- **FlashInfer ≥ 0.7.4** — a hard dependency **on Linux** (the import gate raises if it is
  missing or older). It serves head_dim 512 on sm86, which Flash-Attention's paged kernel
  refuses. On Windows it is skipped (Linux-only wheels) and attention falls back to
  flash-attn / pure-torch paths — see [Windows](#windows-single-gpu) below.
- **Flash-Attention 2 — still required alongside FlashInfer** (the TP and dynamic-generator paths
  call flash-attn kernels directly; phasing it out is in progress).

## Linux

```sh
# uv + Python 3.12 environment (uv installs Python itself)
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.12
uv venv venv --python 3.12
source venv/bin/activate

# CUDA 13.2 torch — install BEFORE building the fork
uv pip install torch==2.15.0+cu132 --index-url https://download.pytorch.org/whl/cu132

# Fork + CUDA extension ("8.6" = RTX 3090; use your arch, e.g. "8.9" for RTX 4090)
git clone https://github.com/Ready-Art/exllamav2-Fork
cd exllamav2-Fork
uv pip install -r requirements.txt
TORCH_CUDA_ARCH_LIST="8.6" uv pip install . --no-build-isolation

# FlashInfer kernels (hard requirement; re-run after every FlashInfer upgrade)
uv pip install "flashinfer-python>=0.7.4"
flashinfer download-kernels

# Flash-Attention 2 — wheel must match your Python/torch/CUDA combination.
# This one is Python 3.12 / torch 2.15 / CUDA 13.2; others:
# https://github.com/mjun0812/flash-attention-prebuild-wheels/releases
uv pip install "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v1.5.0/flash_attn-2.8.3+cu132torch2.15-cp312-cp312-linux_x86_64.whl"

# single-GPU sanity check
python test_inference.py -m <path_to_model> -p "Once upon a time,"

# multi-GPU inference (tensor parallel)
python test_inference.py -m <path_to_model> -p "Once upon a time," --gpu_split auto
```

For other torch/CUDA versions, install the matching torch build from the
[PyTorch wheel index](https://download.pytorch.org/whl/) and a matching flash-attn wheel; the
extension compiles against whatever torch is installed.

**Model:** pre-quantized Gemma-4-31B-IT EXL2 weights (6.0 bpw, fp16 head):
[ReadyArt/Gemma-4-31B-IT-EXL2-6.0BPW-HB16](https://huggingface.co/ReadyArt/Gemma-4-31B-IT-EXL2-6.0BPW-HB16).
MTP drafter (939 MB): [google/gemma-4-31B-it-assistant](https://huggingface.co/google/gemma-4-31B-it-assistant).
Other supported models and their drafters: [Model support](model-support.md).

## Windows (single-GPU)

The fork installs and runs on Windows for **single-GPU inference** (including MTP drafting
and INT8 KV). FlashInfer ships Linux-only wheels — its `nccl-extensions` dependency has no
Windows distribution — so on Windows it is skipped automatically and attention uses the
flash-attn / pure-torch fallbacks. **Multi-GPU tensor parallelism (MP/TP), PCIe P2P, DFlash
and the MTP draft CUDA graphs are Linux-only** (NCCL and CUDA IPC do not exist on Windows).

Prerequisites: Python 3.12, Visual Studio 2022 Build Tools (C++ workload), a CUDA toolkit
matching your torch build (`nvcc` on `PATH`).
For native Windows JIT builds, the C++ toolchain must support C++17 (the thread pool uses
`std::invoke_result_t`). Install the MSVC x64 C++ build tools and Windows SDK, and initialize
an x64 Developer Command Prompt before building. The following combination was tested for
single-GPU EXL2.5 quantization on Blackwell (RTX PRO 6000, SM 12.0): Visual Studio 2022
17.11.4 / MSVC v143 14.41.34120, Python 3.11, PyTorch 2.13.0+cu130, CUDA Toolkit 13.0,
and `TORCH_CUDA_ARCH_LIST=12.0`. This is a known-working combination, not a minimum version
requirement. VS 2026's newer toolset produced an NVCC host compiler crash in this test;
use a CUDA-supported host compiler instead. Do not reuse an Ampere-only architecture list
for Blackwell.

```powershell
# CUDA torch for Windows — pinned to match the flash-attn wheel below
pip install torch==2.9.0+cu128 --index-url https://download.pytorch.org/whl/cu128

git clone https://github.com/Ready-Art/exllamav2-Fork
cd exllamav2-Fork
pip install -r requirements.txt
set TORCH_CUDA_ARCH_LIST=8.6
pip install . --no-build-isolation

# Flash-Attention 2 (Windows wheel; must match Python/torch/CUDA). Without it,
# attention falls back to slower pure-torch kernels. Other combinations:
# https://github.com/mjun0812/flash-attention-prebuild-wheels/releases
pip install "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.6/flash_attn-2.8.3+cu128torch2.9-cp312-cp312-win_amd64.whl"

python test_inference.py -m <path_to_model> -p "Once upon a time,"
```

Notes: head_dim-512 layers (Gemma-4 global attention) use the pure-torch fallback on
Windows (flash-attn caps at head_dim 256); expect slower prefill/decode there than the
Linux FlashInfer path. MTP drafting runs eagerly (no draft CUDA graph). The tabbyAPI
fork's Windows install is documented in its
[installation page](https://github.com/Ready-Art/tabbyAPI-Fork/blob/ReadyArt/docs/installation.md).

## Serving

For an OpenAI-compatible server (scheduler, prompt cache, reasoning/tool handling, web
frontend), install [tabbyAPI-Fork](https://github.com/Ready-Art/tabbyAPI-Fork) alongside this
fork — see [Server](server.md).

Related: [Server](server.md) · [Multi-GPU inference](multi-gpu.md) ·
[Conversion](conversion.md)
