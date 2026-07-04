# TileLang capability matrix

This directory contains reproducible probes for the BitBLAS TileLang migration.

The current probe records four levels: `MatmulConfig` construction, TileLang
scheduler selection, CUDA code generation, and comparison with a PyTorch
reference, and CUDA-event kernel latency. Reports include maximum/mean absolute
error, mismatch ratio, and mean/median/P95/min/max latency. Latency uses 10
warm-up launches and 100 measured launches with preallocated output storage.

Run inside the BitBLAS container:

```bash
cd /workspace/BitBLAS
export TVM_HOME=/workspace/BitBLAS/3rdparty/tvm
export PYTHONPATH="$TVM_HOME/python:/workspace/BitBLAS:$PYTHONPATH"
export LD_LIBRARY_PATH="$TVM_HOME/build:/usr/local/cuda/lib64:$LD_LIBRARY_PATH"

python -m research.run_matrix --list
python -m research.run_matrix --match fp16_int4
python -m research.run_matrix
```

Every case runs in an isolated subprocess with a default 300-second timeout.
JSONL and CSV reports are written to `research/results/`.
