#!/bin/bash
# Stage 0: environment sanity. Refuses to run the GPU stages if the GPUs are
# already occupied (e.g. vLLM holding them) -- Muse benches need all 4.
set -u
cd ~/exl2work || { echo "FAIL: ~/exl2work missing"; exit 1; }
echo "== host =="; hostname; date -Is
echo "== GPUs =="; nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv
echo "== compute apps =="; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv || true
busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1024{c++} END{print c+0}')
if [ "$busy" -gt 0 ]; then
  echo "WARN: $busy GPU(s) already busy (>1 GiB) -- GPU stages will likely OOM; stop the other server first."
  echo "BUSY_GPUS=$busy" > bench_results/.busy
else
  echo "OK: GPUs free"
fi
echo "== venv =="; venv/bin/python -V; venv/bin/python -c "import torch, flashinfer; print('torch', torch.__version__, 'cuda', torch.version.cuda)" 2>&1 | head -3
echo "== models =="; ls -d models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16 models/Amuse-Glummer-30B-v1-EXL25-8U-HAD-AWQ-HB16 weights/Muse-Glimmer-1.5-30B-assistant 2>&1
echo "== configs =="; ls -l tabbyAPI-Fork/config.yml tabbyAPI-Fork/amuse.yml 2>&1
echo "== git =="; git -C exllamav2-Fork log --oneline -1 2>/dev/null; git -C tabbyAPI-Fork log --oneline -1 2>/dev/null
echo "== cache paths =="; ls -ld /cache /fast-cache 2>&1 | head -4
mkdir -p bench_results
echo "ENV_CHECK_DONE"
