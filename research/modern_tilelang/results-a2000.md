# Modern TileLang experiment on RTX A2000

Date: 2026-07-04

## Environment

- GPU: NVIDIA RTX A2000 Laptop GPU (`sm_86`)
- CUDA Toolkit: 12.1
- Python: 3.10.12
- PyTorch: 2.4.1+cu121
- TileLang: 0.1.11
- apache-tvm-ffi: 0.1.10
- torch-c-dlpack-ext: 0.1.5
- z3-solver: 4.15.4.0

The legacy BitBLAS TVM environment variables were removed from the experiment.
Modern TVM was loaded from the TileLang wheel.

## Results

The standalone modern TileLang FP16 GEMM passed for M=128, N=256, K=256 with
zero maximum absolute error. The generated kernel source had 7582 characters.

The minimal port of the existing BitBLAS block kernel also passed with zero
maximum absolute error. It retained `@T.prim_func`, `T.Buffer`, `T.Kernel`,
`T.Pipelined`, `T.copy`, `T.gemm(..., False, True)`, and `T.use_swizzle`.

## Compatibility finding

`tilelang==0.1.11` crashed during import with `apache-tvm-ffi==0.1.12` because
`__ffi_repr__` was registered twice. Pinning `apache-tvm-ffi==0.1.10` resolved
the failure. The complete compiler/runtime dependency set must remain pinned.

## Conclusion

The existing BitBLAS FP16 TileLang kernel body is substantially source-compatible
with TileLang 0.1.11. Preserve the scheduler and PrimFunc form initially, while
replacing `tvm.tl.lower`, runtime, PyTorch adapter, FFI, and cache integration.
