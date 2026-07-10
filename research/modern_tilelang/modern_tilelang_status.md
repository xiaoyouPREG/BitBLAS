# Modern TileLang Migration Status

This document summarizes the current functional status of the BitBLAS modern TileLang migration branch.

## Summary

The branch has migrated the main CUDA execution paths to the standalone TileLang package and the `tl_modern` backend. The old bundled TVM runtime path and legacy TileLang build path have been removed or disabled. The core functionality is now usable and covered by smoke, correctness, and argument-validation tests.

## Implemented Functionality

### Matmul fp16

Supported and tested:

- `layout="nt"` correctness
- `layout="nn"` fp16 correctness
- `with_bias=True` correctness
- `output=` preallocated output path
- higher-rank batched A compatibility path:
  - `A: (..., M, K)`
  - shared `W: (N, K)`
  - output `(..., M, N)`

### Weight-only / dequant Matmul

Supported and tested:

- int4 without scaling
- int4 with scaling
- uint4 with scaling and zeros
- uint4 group quantization
- fast decoding smoke/correctness
- weight transform + fast decoding smoke/correctness
- LOP3 decode/probe path

Current explicit blocker:

- dequant `layout="nn"`

### Quantization / packing

Added and tested:

- shared packing helpers
- uint1 / uint2 / uint4 / uint8 roundtrip
- int4 `[-8, 7]` roundtrip
- invalid range rejection

### QuantCompress

Supported and tested:

- modern TileLang QuantCompress GPU kernel
- uint4 compression correctness
- int4 entry using uint4 storage semantics
- QuantCompress + Matmul integration

### LadderPermutate / weight transform

Supported and tested:

- modern TileLang LadderPermutate B path
- fp16 / int8 / uint8 storage transform smoke/correctness
- weight transform fast decoding

Current explicit blocker:

- `propagate_a`

### FlashAtten

Supported and tested:

- `layout="nnn"` smoke/correctness
- `layout="ntn"` smoke/correctness
- causal and non-causal correctness
- Q/K/V/output shape and dtype validation
- unsupported layout validation

### SplitK

Supported as a compatibility path:

- `MatmulWithSplitK` smoke/correctness passes
- current modern path reuses the regular Matmul scheduler

### API / argument validation

Modern Matmul now validates:

- `W` shape/dtype
- `scale` shape/dtype
- `zeros` shape/dtype
- `output` shape
- missing `scale` when `with_scaling=True`
- missing `zeros` when `with_zeros=True`
- missing `bias` when `with_bias=True`

Modern FlashAtten now validates:

- Q/K/V shape
- Q/K/V dtype
- output shape/dtype
- unsupported layout

Explicit modern blockers:

- `enable_tuning=True`
- true public BatchMatmul API
- `propagate_a`
- dequant `layout="nn"`

## Legacy Path Cleanup

The branch removes or disables the following legacy dependencies and paths:

- bundled `3rdparty/tvm`
- old TVM runtime build path
- legacy wrapper/tuner/ApplyFastTuning APIs
- install scripts depending on bundled TVM

The supported runtime path is now the standalone TileLang package through `backend="tl_modern"`.

## Test Coverage

The main validation suite is:

```text
research/modern_tilelang/check_modern_matmul_suite.py
```

It covers:

- quant packing
- fp16 matmul
- int4 / uint4 dequant matmul
- bias
- `layout="nn"`
- batched A
- `output=` parameter
- argument validation
- required quant parameters
- batch matmul blocker
- quant compress
- transform weight
- LOP3 probe
- fast decoding
- GEMV dequant fast decoding
- SplitK
- FlashAtten
- unsupported options / blocker behavior

## Known Limitations

### True BatchMatmul

There is no public modern `BatchMatmul` operator yet.

Current behavior:

- `Matmul` supports batched A with shared W.
- `Matmul` does not support per-batch W:

```text
A: (B, M, K)
W: (B, N, K)
```

This is intentionally covered as a blocker.

### propagate_a

Only `propagate_a=TransformKind.NonTransform` is supported in the modern path.

`propagate_b=TransformKind.LDMatrixTransform` is supported for the main weight-transform use cases.

### dequant layout="nn"

Dense fp16 `layout="nn"` is supported.

Dequant int4/uint4 `layout="nn"` is currently blocked explicitly.

### Tuning

`enable_tuning=True` is not migrated yet. Use `enable_tuning=False` with `backend="tl_modern"`.

## Current Conclusion

The branch is functionally usable for the main modern TileLang BitBLAS paths:

- fp16 dense Matmul
- int4/uint4 weight-only Matmul
- QuantCompress
- weight transform / fast decoding
- FlashAtten
- SplitK compatibility

The remaining work is mostly around extended feature parity, performance benchmarking, and optional advanced optimizations.

Recommended next steps:

1. Add lightweight performance sanity benchmarks.
2. Implement a minimal fp16 true BatchMatmul path.
3. Extend LadderPermutate / transform coverage.
4. Revisit `propagate_a`.
5. Revisit full tuning support and more aggressive LOP3 optimization.
