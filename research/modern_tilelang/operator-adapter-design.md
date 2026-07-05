# Modern TileLang Operator Adapter Design

## Objective

Integrate TileLang 0.1.11 into BitBLAS without rewriting the existing
TileLang schedulers or kernel bodies. The first production slice targets one
static FP16 NT matmul on CUDA `sm_86`.

This stage does not migrate tuning, persistent cache, dynamic shapes,
quantization, Split-K, FlashAttention, or performance optimization.

## Verified assumptions

- Existing `@T.prim_func` and `T.Buffer` kernels compile with modern TileLang.
- `T.Kernel`, `T.Pipelined`, `T.copy`, `T.gemm`, and `T.use_swizzle` work on
  the RTX A2000.
- A modern kernel can be built with `tilelang.compile(prim_func, out_idx=...)`.
- TileLang 0.1.11 must currently be paired with apache-tvm-ffi 0.1.10 in this
  environment. Allowing apache-tvm-ffi 0.1.12 caused an import-time abort.
- A PrimFunc created by the legacy TVM process must not be passed into the
  modern TileLang runtime. The production environment must load one TVM stack.

## Current coupling that must be separated

`bitblas/ops/operator.py` currently owns all of the following:

1. scheduler selection and PrimFunc creation;
2. `tvm.build` or legacy `tvm.tl.lower` compilation;
3. TVM `time_evaluator` construction;
4. DLPack conversion with `to_pytorch_func`;
5. CUDA source extraction from `rt_mod.imported_modules`;
6. custom CUDA wrapper generation and shared-library compilation;
7. ctypes loading and invocation;
8. runtime module restoration from the persistent cache.

The modern backend should not add another branch to each of these operations.
They should be represented by one compiled-kernel abstraction.

## Proposed interfaces

Create a backend-neutral artifact protocol, initially internal to BitBLAS:

```python
class CompiledKernel(Protocol):
    def __call__(self, *args): ...
    def get_source(self) -> str: ...
    def profile_latency(self, *args) -> float: ...
    @property
    def native_artifact(self): ...
```

Create a compiler protocol:

```python
class KernelCompiler(Protocol):
    def compile(self, prim_func, *, target, output_indices) -> CompiledKernel: ...
```

The first implementation is `ModernTileLangCompiler`:

```text
PrimFunc
  -> tilelang.compile(..., target=..., out_idx=...)
  -> JITKernel adapter
  -> ModernTileLangCompiledKernel
```

The wrapper delegates:

- invocation to `JITKernel.__call__`;
- source retrieval to `JITKernel.get_kernel_source()`;
- profiling to `JITKernel.get_profiler().do_bench()`.

Do not expose TileLang's concrete JIT type through the public BitBLAS API.

## Backend naming during migration

Use explicit names while both implementations exist:

```text
tir
tl_legacy
tl_modern
```

Do not reinterpret the existing `tl` value in the first commit. Once the
capability matrix is restored, `tl_modern` can become `tl` and the legacy
name can be removed.

## Output ownership

Existing BitBLAS kernels use explicit output buffers and `Operator.forward`
returns the last argument. Modern TileLang supports `out_idx`, which can
allocate and return output tensors.

For the first integration slice, preserve BitBLAS call semantics:

```text
operator(A, B, C) -> C
```

The adapter should call the JIT kernel with all explicit buffers and return
the configured output argument. Automatic output allocation can be considered
after public API parity is established.

## Target mapping

The current public API accepts `tvm.target.Target`. The modern compiler accepts
strings, dictionaries, or its own TVM Target object. During the unified-stack
upgrade, normalize the target at the backend boundary:

```text
CUDA target + arch sm_86 -> {"kind": "cuda", "arch": "sm_86"}
```

Do not pass a Target instance created by the legacy TVM into modern TileLang.

## Source wrapper decision

The first modern backend must use TileLang's JIT adapter directly. It must not
run the current `TLWrapper` and `LibraryGenerator` path. That path depends on:

- old TVM device-module analysis;
- generated CUDA declaration parsing;
- manual grid/block reconstruction;
- custom NVCC shared-library compilation;
- ctypes invocation.

Keeping this path active would hide whether the modern runtime integration is
correct. It may later remain as an optional ahead-of-time export backend.

## Cache boundary

Do not load old `.tar` runtime modules into the modern backend. Introduce a
cache schema version before modern persistent cache support:

```text
schema_version
backend
tilelang_version
tvm_ffi_version
target_kind
target_arch
operator_config_hash
```

The first slice uses only the in-process TileLang cache. Persistent BitBLAS
cache support is a later, separately tested change.

## Implementation sequence

### Commit 1: backend contracts

- Add backend/compiler and compiled-kernel protocols.
- Add backend name validation for `tl_legacy` and `tl_modern`.
- Keep current `tir` and legacy `tl` behavior unchanged.
- Add CPU-only unit tests using fake compiled kernels.

### Commit 2: modern TileLang compiler

- Add imports behind the modern backend path only.
- Implement target normalization and `tilelang.compile` delegation.
- Implement source retrieval and invocation.
- Do not initialize `TLWrapper`, `LibraryGenerator`, or legacy TVM runtime for
  the modern backend.

### Commit 3: one FP16 Matmul vertical slice

- Select `MatmulBlockScheduler` for a static NT FP16 configuration.
- Reuse its existing PrimFunc body.
- Execute through the modern compiled-kernel adapter.
- Compare against PyTorch and the frozen legacy baseline.

### Commit 4: integration hardening

- Add actionable errors for missing or incompatible TileLang dependencies.
- Record compiler versions in diagnostics.
- Test repeated compilation and repeated invocation.
- Test that old persistent cache entries are ignored by the modern backend.

## First-slice acceptance criteria

- Existing frozen legacy capability tests remain unchanged and pass.
- Modern TileLang import loads TVM from the TileLang environment, not
  `BitBLAS/3rdparty/tvm`.
- Static FP16 NT matmul passes for `M=128, N=256, K=256` on the A2000.
- Explicit output-buffer semantics match the current BitBLAS API.
- `get_source()` returns non-empty CUDA source.
- Ten repeated invocations produce correct results.
- Constructing a legacy operator after a modern operator does not silently mix
  FFI objects. Until the stack is unified, this combination must fail clearly
  or be isolated by environment.
- No changes to Split-K, quantization, tuning, or persistent cache behavior.

## Files expected in the first implementation slice

Primary:

```text
bitblas/ops/operator.py
bitblas/base/operator_common.py
bitblas/ops/general_matmul/__init__.py
```

New internal backend module, suggested location:

```text
bitblas/backends/base.py
bitblas/backends/tilelang.py
```

Tests:

```text
testing/python/backends/test_compiled_kernel_contract.py
testing/python/operators/test_general_matmul_modern_tilelang.py
```

Deferred:

```text
bitblas/tl/tuner.py
bitblas/cache/operator.py
bitblas/builder/wrapper/tl.py
bitblas/builder/lib_generator/**
bitblas/utils/tensor_adapter.py
bitblas/utils/rtmod_analysis.py
```

## Stop conditions

Stop the first slice and revisit environment unification if any of these occur:

- both legacy and modern `libtvm` are loaded in one process;
- the scheduler returns an FFI object owned by a different TVM runtime;
- importing modern TileLang requires changing the frozen legacy environment;
- the adapter requires private TileLang or private TVM-FFI APIs;
- correctness requires modifying the FP16 kernel algorithm itself.
