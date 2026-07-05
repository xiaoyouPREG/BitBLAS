# Modern TileLang compatibility experiment

This experiment validates modern TileLang independently from BitBLAS's bundled
legacy `tvm.tl` stack. The experiment container deliberately clears the legacy
TVM `PYTHONPATH` and `LD_LIBRARY_PATH` entries.

Target environment:

- NVIDIA RTX A2000 Laptop GPU (`sm_86`)
- CUDA Toolkit 12.1
- Python 3.10
- PyTorch 2.4.1+cu121 inherited read-only from the base image
- TileLang 0.1.11 installed into an isolated virtual environment

The experiment first runs a standalone FP16 GEMM. A second probe checks which
parts of the existing BitBLAS TileLang kernel can be imported or reused without
loading the legacy TVM runtime.
