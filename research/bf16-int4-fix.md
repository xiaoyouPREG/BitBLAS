# BF16 × INT4 TileLang codegen fix

## Problem

The baseline `BF16 × INT4`, `M=1`, `N=K=256` case selected
`MatmulDequantizeScheduler` and produced scheduled IR, but NVCC rejected the generated CUDA.

The packed signed decoder generated a direct conversion from an unsigned integer expression to
`cutlass::bfloat16_t`:

```cpp
(bfloat16_t)(unpacked_unsigned_int)
```

CUTLASS exposes integer constructors for `bfloat16_t` for which this expression is ambiguous.

## Fix

For BF16 output only, packed signed and unsigned integer decoders now cast through FP32:

```text
packed integer → unpacked integer → FP32 → BF16
```

Other output dtypes retain the original direct cast, minimizing the scope of the change.

Files changed:

- `bitblas/quantization/quantization.py`
- `bitblas/ops/general_matmul/tilelang/dequantize/matmul_dequantize_simt.py`
- `bitblas/ops/general_matmul/tilelang/dequantize/matmul_dequantize_tensorcore.py`

The two scheduler files also align the direct INT8 decoder with the common decoder callable
contract `(num_bits, value, index, dtype, zero)`. This is a separate compatibility fix for
FP16×INT8 and other uncompressed 8-bit dequantization paths.

## Validation

Environment: RTX A2000 (SM86), CUDA 12.1, PyTorch 2.4.1, BitBLAS 0.1.0.

| Case | Codegen | Correctness | Max abs. error | Median latency |
|---|---:|---:|---:|---:|
| BF16×INT4, M=1 | PASS | PASS | 0.109375 | 0.053840 ms |
| BF16×INT4, M=128 | PASS | PASS | 0 | 0.053248 ms |
| BF16×UINT4, M=1 | PASS | PASS | 0.191406 | 0.060880 ms |
| FP16×INT8, M=1 | PASS | PASS | 0.017578 | 0.054272 ms |
| FP16×INT8, M=128 | PASS | PASS | 0.062500 | 0.069632 ms |

Regression checks after changing the common signed decoder:

- FP16×INT4, M=1: PASS
- FP16×INT4, M=128: PASS
- FP16×INT2, M=1: PASS
- FP16×INT2, M=128: PASS

All correctness checks had a mismatch ratio of zero under the smoke-test tolerances.

## Remaining validation

- BF16×INT2 and BF16×UINT2.
- Larger model-representative shapes.
- At least one additional SM80+ GPU.
