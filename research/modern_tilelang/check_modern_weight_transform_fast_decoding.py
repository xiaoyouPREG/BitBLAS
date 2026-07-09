import traceback

import torch
import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind


def _assert_close(name: str, actual: torch.Tensor, expected: torch.Tensor, tolerance: float) -> None:
    torch.cuda.synchronize()
    max_abs_error = (actual - expected).abs().max().item()
    mean_abs_error = (actual - expected).abs().mean().item()
    print(
        f"PASS_CHECK {name} "
        f"max_abs_error={max_abs_error} mean_abs_error={mean_abs_error}"
    )
    if max_abs_error > tolerance:
        raise AssertionError(
            f"{name}: max_abs_error={max_abs_error} exceeds tolerance={tolerance}"
        )


def _make_op(
    *,
    M: int,
    N: int,
    K: int,
    W_dtype: str,
    storage_dtype: str,
    group_size: int = -1,
    with_scaling: bool = False,
    with_zeros: bool = False,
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
    return bitblas.Matmul(
        config=cfg,
        target="cuda",
        backend="tl_modern",
        enable_tuning=False,
    )


def run_int4_case(M: int, N: int, K: int, tolerance: float = 1.0) -> None:
    name = f"weight_transform_int4_fast M={M} N={N} K={K}"
    op = _make_op(M=M, N=N, K=K, W_dtype="int4", storage_dtype="int8")

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W_unpacked = torch.randint(-8, 8, (N, K), device="cuda", dtype=torch.int8)
    W_runtime = op.transform_weight(W_unpacked)

    C = op(A, W_runtime)
    ref = torch.matmul(A.float(), W_unpacked.float().T).to(torch.float16)

    _assert_close(name, C, ref, tolerance)


def run_uint4_group_case(
    M: int,
    N: int,
    K: int,
    group_size: int = 128,
    tolerance: float = 1.0,
) -> None:
    name = f"weight_transform_uint4_group_fast M={M} N={N} K={K} group_size={group_size}"
    op = _make_op(
        M=M,
        N=N,
        K=K,
        W_dtype="uint4",
        storage_dtype="uint8",
        group_size=group_size,
        with_scaling=True,
        with_zeros=True,
    )

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W_u4 = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.uint8)
    num_groups = K // group_size
    scale = torch.rand((N, num_groups), device="cuda", dtype=torch.float16) * 2
    zeros = torch.randint(0, 16, (N, num_groups), device="cuda", dtype=torch.float16)

    W_runtime = op.transform_weight(W_u4)
    C = op(A, W_runtime, scale=scale, zeros=zeros)

    group_ids = torch.arange(K, device="cuda") // group_size
    scale_full = scale[:, group_ids]
    zeros_full = zeros[:, group_ids]
    W_dequant = (W_u4.float() - zeros_full.float()) * scale_full.float()
    ref = torch.matmul(A.float(), W_dequant.T).to(torch.float16)

    _assert_close(name, C, ref, tolerance)


def main() -> None:
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for modern weight-transform fast-decoding test")

    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("backend: tl_modern")
    print("case: propagate_b=LDMatrixTransform fast_decoding=True correctness")

    cases = [
        (128, 256, 256),
        (64, 64, 128),
        (256, 128, 256),
    ]

    for M, N, K in cases:
        run_int4_case(M, N, K)
        run_uint4_group_case(M, N, K, group_size=128)

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
