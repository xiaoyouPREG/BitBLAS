import traceback

import torch
import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind


class ExpectedModernBlocker(RuntimeError):
    pass


def _print_kernel_info(op) -> None:
    print("scheduler:", type(getattr(op, "scheduler", None)).__name__)
    print("compiled_kernel:", type(getattr(op, "compiled_kernel", None)))

    kernel = getattr(getattr(op, "compiled_kernel", None), "_kernel", None)
    if kernel is not None:
        print("out_idx:", getattr(kernel, "out_idx", None))
        params = getattr(kernel, "params", None)
        if params is not None:
            for idx, param in enumerate(params):
                print(f"  param[{idx}] dtype={param.dtype} shape={param.shape}")


def _assert_output(name: str, C: torch.Tensor, expected_shape: tuple[int, int]) -> None:
    torch.cuda.synchronize()
    if tuple(C.shape) != expected_shape:
        raise AssertionError(f"{name}: shape mismatch {tuple(C.shape)} != {expected_shape}")
    if C.dtype is not torch.float16:
        raise AssertionError(f"{name}: dtype mismatch {C.dtype} != torch.float16")
    if not torch.isfinite(C).all().item():
        raise AssertionError(f"{name}: output contains non-finite values")
    print(f"PASS_SMOKE {name} shape={tuple(C.shape)} dtype={C.dtype}")


def _make_op(
    *,
    M: int,
    N: int,
    K: int,
    W_dtype: str,
    storage_dtype: str,
    with_scaling: bool = False,
    with_zeros: bool = False,
    group_size: int = -1,
):
    cfg = bitblas.MatmulConfig(
        M=M,
        N=N,
        K=K,
        A_dtype="float16",
        W_dtype=W_dtype,
        out_dtype="float16",
        accum_dtype="float32",
        storage_dtype=storage_dtype,
        layout="nt",
        with_bias=False,
        group_size=group_size,
        with_scaling=with_scaling,
        with_zeros=with_zeros,
        zeros_mode="original",
        propagate_a=TransformKind.NonTransform,
        propagate_b=TransformKind.LDMatrixTransform,
        fast_decoding=True,
    )
    try:
        return bitblas.Matmul(config=cfg, target="cuda", backend="tl_modern", enable_tuning=False)
    except NotImplementedError as err:
        raise ExpectedModernBlocker(
            "LadderPermutate has no modern TileLang runtime path yet; "
            "weight_transform fast_decoding cannot be constructed until that operator is migrated."
        ) from err


def run_int4_case(M: int, N: int, K: int) -> None:
    name = f"weight_transform_int4_fast M={M} N={N} K={K}"
    print("-" * 80)
    print("CASE", name)
    op = _make_op(M=M, N=N, K=K, W_dtype="int4", storage_dtype="int8")
    _print_kernel_info(op)

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W_unpacked = torch.randint(-8, 8, (N, K), device="cuda", dtype=torch.int8)
    W_runtime = op.transform_weight(W_unpacked)
    print("runtime_weight:", tuple(W_runtime.shape), W_runtime.dtype)

    C = op(A, W_runtime)
    _assert_output(name, C, (M, N))


def run_uint4_group_case(M: int, N: int, K: int, group_size: int) -> None:
    name = f"weight_transform_uint4_group_fast M={M} N={N} K={K} group_size={group_size}"
    print("-" * 80)
    print("CASE", name)
    op = _make_op(
        M=M,
        N=N,
        K=K,
        W_dtype="uint4",
        storage_dtype="uint8",
        with_scaling=True,
        with_zeros=True,
        group_size=group_size,
    )
    _print_kernel_info(op)

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W_unpacked = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.uint8)
    W_runtime = op.transform_weight(W_unpacked)
    print("runtime_weight:", tuple(W_runtime.shape), W_runtime.dtype)

    num_groups = K // group_size
    scale = torch.rand((N, num_groups), device="cuda", dtype=torch.float16) * 2
    zeros = torch.randint(0, 16, (N, num_groups), device="cuda", dtype=torch.float16)

    C = op(A, W_runtime, scale=scale, zeros=zeros)
    _assert_output(name, C, (M, N))


def main() -> None:
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for modern weight transform fast_decoding smoke test")

    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("backend: tl_modern")
    print("case: propagate_b=LDMatrixTransform fast_decoding=True")

    cases = [
        (128, 256, 256),
        (64, 64, 128),
    ]

    for M, N, K in cases:
        try:
            run_int4_case(M, N, K)
            run_uint4_group_case(M, N, K, group_size=128)
        except ExpectedModernBlocker as err:
            print(f"EXPECTED_BLOCKER {err}")
            print("RESULT: BLOCKED")
            return

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
