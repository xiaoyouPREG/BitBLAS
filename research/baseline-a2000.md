# BitBLAS TileLang migration baseline: RTX A2000

> Primary objective: preserve functional correctness while migrating BitBLAS paths to modern
> TileLang. Performance evaluation and optimization are deferred until migration coverage is
> stable.

## Environment

- Date: 2026-07-04
- Git commit: `430417c95`
- Branch: `research/tilelang-backend`
- BitBLAS: 0.1.0
- GPU: NVIDIA RTX A2000 Laptop GPU
- Compute capability: SM86
- PyTorch: 2.4.1+cu121
- CUDA runtime/toolkit used by PyTorch: 12.1
- Smoke shape: `N=256, K=256`
- Tuning: disabled
- Backend: `tl`

Source report:

- `research/results/tilelang-capability-20260704T144319Z.csv`
- `research/results/tilelang-capability-20260704T144319Z.jsonl`

## Summary

- Configuration construction: 16/16
- TileLang scheduler selection: 16/16
- CUDA code generation: 16/16
- End-to-end correctness: 16/16

## Results

| Case | Dtype | Shape | Scheduler | Codegen | Correctness | Max abs. error |
|---|---|---:|---|---:|---:|---:|
| `fp16_fp16_m1` | FP16×FP16 | M=1 | MatmulScheduler | PASS | PASS | 0.003418 |
| `fp16_fp16_m128` | FP16×FP16 | M=128 | MatmulScheduler | PASS | PASS | 0.011719 |
| `int8_int8_m1` | INT8×INT8 | M=1 | MatmulScheduler | PASS | PASS | 0 |
| `int8_int8_m128` | INT8×INT8 | M=128 | MatmulScheduler | PASS | PASS | 0 |
| `fp16_int4_m1` | FP16×INT4 | M=1 | MatmulDequantizeScheduler | PASS | PASS | 0.0625 |
| `fp16_int4_m128` | FP16×INT4 | M=128 | MatmulDequantizeScheduler | PASS | PASS | 0.1875 |
| `fp16_int8_m1` | FP16×INT8 | M=1 | MatmulDequantizeScheduler | PASS | PASS | 0.017578 |
| `fp16_int8_m128` | FP16×INT8 | M=128 | MatmulDequantizeScheduler | PASS | PASS | 0.062500 |
| `fp16_int2_m1` | FP16×INT2 | M=1 | MatmulDequantizeScheduler | PASS | PASS | 0.015625 |
| `fp16_int2_m128` | FP16×INT2 | M=128 | MatmulDequantizeScheduler | PASS | PASS | 0.03125 |
| `fp16_nf4_m1` | FP16×NF4 | M=1 | MatmulDequantizeScheduler | PASS | PASS | 0.003967 |
| `bf16_int4_m1` | BF16×INT4 | M=1 | MatmulDequantizeScheduler | PASS | PASS | 0.109375 |
| `bf16_int4_m128` | BF16×INT4 | M=128 | MatmulDequantizeScheduler | PASS | PASS | 0 |
| `bf16_uint4_m1` | BF16×UINT4 | M=1 | MatmulDequantizeScheduler | PASS | PASS | 0.191406 |
| `int8_int4_m1` | INT8×INT4 | M=1 | MatmulDequantizeScheduler | PASS | PASS | 0 |
| `fp16_uint4_scale_zero_m1` | FP16×UINT4 | M=1 | MatmulDequantizeScheduler | PASS | PASS | 0.03125 |

All passing cases had a mismatch ratio of zero under the current smoke-test tolerances.

## Fixes included

- Unified the direct INT8 decoder with the common five-argument contract in both SIMT and
  TensorCore paths.
- Fixed packed integer to BF16 CUDA generation by casting through FP32.
- Verified BF16×INT4 for GEMV and GEMM, BF16×UINT4, and FP16×INT8.
- Regressed the existing FP16×INT4 and FP16×INT2 paths.

Detailed BF16 evidence is recorded in `research/bf16-int4-fix.md`.

## Scope and limitations

This baseline proves that these 16 smoke configurations work in the existing BitBLAS TileLang
backend on SM86. It does not prove complete dtype coverage, every layout and quantization mode,
Split-K or dynamic-shape coverage, cross-architecture portability, migration to modern TileLang,
or performance optimality.

The probe still records CUDA-event latency as a harness sanity check. Small-shape latency is not a
current research objective and will not guide migration decisions. Comparative benchmarking and
optimization are deferred until functional migration is complete.

## Migration-focused next actions

1. Keep this 16-case suite as the regression gate for every migration commit.
2. Inventory legacy-only and incomplete paths: Split-K, auxiliary transforms, layout restrictions,
   dynamic shapes, and untested dtype combinations.
3. Establish an isolated modern TileLang environment without disturbing this working baseline.
4. Implement a minimal modern-TileLang FP16×FP16 vertical slice.
5. Add a backend boundary so existing and modern TileLang implementations can coexist.
6. Migrate FP16×INT4 while preserving `MatmulConfig`, weight transformation, and PyTorch API
   compatibility.
7. Expand correctness coverage with each migrated path; perform comparative performance work only
   after functional migration coverage is stable.
