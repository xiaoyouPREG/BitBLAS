# BitBLAS TileLang capability baseline: RTX A2000

## Environment

- Date: 2026-07-04
- Git commit: `1082fbf67`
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

- `research/results/tilelang-capability-20260704T133957Z.csv`
- `research/results/tilelang-capability-20260704T133957Z.jsonl`

## Summary

- Configuration construction: 12/12
- TileLang scheduler selection: 12/12
- CUDA code generation: 11/12
- End-to-end correctness: 11/12
- CUDA-event latency measured: 11/12

## Results

| Case | Dtype | Shape | Scheduler | Codegen | Correctness | Max abs. error |
|---|---|---:|---|---:|---:|---:|
| `fp16_fp16_m1` | FP16×FP16 | M=1 | MatmulScheduler | PASS | PASS | 0.003418 |
| `fp16_fp16_m128` | FP16×FP16 | M=128 | MatmulScheduler | PASS | PASS | 0.011719 |
| `int8_int8_m1` | INT8×INT8 | M=1 | MatmulScheduler | PASS | PASS | 0 |
| `int8_int8_m128` | INT8×INT8 | M=128 | MatmulScheduler | PASS | PASS | 0 |
| `fp16_int4_m1` | FP16×INT4 | M=1 | MatmulDequantizeScheduler | PASS | PASS | 0.0625 |
| `fp16_int4_m128` | FP16×INT4 | M=128 | MatmulDequantizeScheduler | PASS | PASS | 0.1875 |
| `fp16_int2_m1` | FP16×INT2 | M=1 | MatmulDequantizeScheduler | PASS | PASS | 0.015625 |
| `fp16_int2_m128` | FP16×INT2 | M=128 | MatmulDequantizeScheduler | PASS | PASS | 0.03125 |
| `fp16_nf4_m1` | FP16×NF4 | M=1 | MatmulDequantizeScheduler | PASS | PASS | 0.003967 |
| `bf16_int4_m1` | BF16×INT4 | M=1 | MatmulDequantizeScheduler | **FAIL** | SKIP | — |
| `int8_int4_m1` | INT8×INT4 | M=1 | MatmulDequantizeScheduler | PASS | PASS | 0 |
| `fp16_uint4_scale_zero_m1` | FP16×UINT4 | M=1 | MatmulDequantizeScheduler | PASS | PASS | 0.03125 |

All passing cases had a mismatch ratio of zero under the current smoke-test tolerances.

## Preliminary kernel latency

Latency uses 10 warm-up launches followed by 100 individually timed launches. CUDA Events measure
GPU elapsed time; transformed weights and output storage are reused. The values exclude weight
transformation, compilation, and output allocation.

| Case | Median (ms) | P95 (ms) | Mean (ms) |
|---|---:|---:|---:|
| `fp16_fp16_m1` | 0.053504 | 0.083264 | 0.056990 |
| `fp16_fp16_m128` | 0.065536 | 0.086688 | 0.067384 |
| `int8_int8_m1` | 0.067680 | 0.092384 | 0.070636 |
| `int8_int8_m128` | 0.087152 | 0.107136 | 0.088679 |
| `fp16_int4_m1` | 0.066768 | 0.088032 | 0.069783 |
| `fp16_int4_m128` | 0.090576 | 0.110592 | 0.092762 |
| `fp16_int2_m1` | 0.069680 | 0.098592 | 0.072368 |
| `fp16_int2_m128` | 0.091008 | 0.111488 | 0.093248 |
| `fp16_nf4_m1` | 0.056128 | 0.074080 | 0.057611 |
| `bf16_int4_m1` | — | — | — |
| `int8_int4_m1` | 0.057344 | 0.078848 | 0.059230 |
| `fp16_uint4_scale_zero_m1` | 0.059488 | 0.090816 | 0.063688 |

These are harness-validation results for small `N=K=256` shapes, not final performance claims.
Final comparisons require larger representative model shapes, repeated process-level runs, and
legacy BitBLAS/PyTorch baselines under controlled GPU conditions.

## Confirmed failure: BF16 × INT4

The scheduler is selected and a scheduled IRModule is produced, but CUDA compilation fails. The
generated expression casts an unpacked integer directly to `cutlass::bfloat16_t`:

```cpp
B_dequantize_local[v] =
    ((bfloat16_t)(/* unpacked unsigned int */) - bfloat16_t(8.0f));
```

NVCC reports an ambiguous/incompatible `cutlass::bfloat16_t` constructor for the integer cast.
This is a TileLang/code-generation defect in the current BitBLAS implementation, not a PyTorch
reference failure and not evidence that SM86 lacks BF16 support.

Candidate repair: explicitly cast the unpacked integer through `float` before conversion to BF16,
then confirm generated CUDA, numerical correctness, and behavior on another SM80+ GPU.

## Probe corrections made during baseline creation

The first run incorrectly classified three integer cases as failures because PyTorch CUDA does not
implement integer `addmm`, and `torch.rand` cannot generate INT8 tensors. The probe now uses an
explicit broadcasted INT32 dot product and `torch.randint`. After correction, INT8×INT8 and
INT8×INT4 pass exactly.

## Next actions

1. Preserve this report as the pre-change baseline.
2. Reproduce and repair BF16×INT4 in the smallest dequantization primitive.
3. Add strict dtype-specific tolerances before expanding shapes.
4. Add legacy BitBLAS and PyTorch latency baselines.
5. Expand from smoke shapes to the standard shape matrix after the benchmark harness is stable.
