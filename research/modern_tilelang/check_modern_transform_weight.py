import traceback

import torch
import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind


def run_int4_case(M: int, N: int, K: int, tolerance: float = 1.0) -> None:
    cfg = bitblas.MatmulConfig(
        M=M,
        N=N,
        K=K,
        A_dtype="float16",
        W_dtype="int4",
        out_dtype="float16",
        accum_dtype="float32",
        storage_dtype="int8",
        layout="nt",
        with_bias=False,
        group_size=-1,
        with_scaling=False,
        with_zeros=False,
        propagate_a=TransformKind.NonTransform,
        propagate_b=TransformKind.NonTransform,
        fast_decoding=False,
    )

    op = bitblas.Matmul(config=cfg, target="cuda", backend="tl_modern", enable_tuning=False)

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W_unpacked = torch.randint(-8, 8, (N, K), device="cuda", dtype=torch.int8)
    W_runtime = op.transform_weight(W_unpacked)

    if W_runtime.shape != (N, K // 2):
        raise AssertionError(f"unexpected int4 runtime weight shape: {W_runtime.shape}")
    if W_runtime.dtype != torch.int8:
        raise AssertionError(f"unexpected int4 runtime weight dtype: {W_runtime.dtype}")

    C = op(A, W_runtime)
    torch.cuda.synchronize()

    ref = torch.matmul(A.float(), W_unpacked.float().T).to(torch.float16)
    max_abs_error = (C - ref).abs().max().item()
    mean_abs_error = (C - ref).abs().mean().item()

    print(
        f"PASS_CHECK transform_int4 M={M} N={N} K={K} "
        f"max_abs_error={max_abs_error} mean_abs_error={mean_abs_error}"
    )
    if max_abs_error > tolerance:
        raise AssertionError(f"int4 max_abs_error={max_abs_error} exceeds tolerance={tolerance}")


def run_uint4_group_case(
    M: int,
    N: int,
    K: int,
    group_size: int = 128,
    tolerance: float = 1.0,
) -> None:
    cfg = bitblas.MatmulConfig(
        M=M,
        N=N,
        K=K,
        A_dtype="float16",
        W_dtype="uint4",
        out_dtype="float16",
        accum_dtype="float32",
        storage_dtype="uint8",
        layout="nt",
        with_bias=False,
        group_size=group_size,
        with_scaling=True,
        with_zeros=True,
        zeros_mode="original",
        propagate_a=TransformKind.NonTransform,
        propagate_b=TransformKind.NonTransform,
        fast_decoding=False,
    )

    op = bitblas.Matmul(config=cfg, target="cuda", backend="tl_modern", enable_tuning=False)

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W_unpacked = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.uint8)
    W_runtime = op.transform_weight(W_unpacked)

    if W_runtime.shape != (N, K // 2):
        raise AssertionError(f"unexpected uint4 runtime weight shape: {W_runtime.shape}")
    if W_runtime.dtype != torch.uint8:
        raise AssertionError(f"unexpected uint4 runtime weight dtype: {W_runtime.dtype}")

    num_groups = K // group_size
    scale = torch.rand((N, num_groups), device="cuda", dtype=torch.float16) * 2
    zeros = torch.randint(0, 16, (N, num_groups), device="cuda", dtype=torch.float16)

    C = op(A, W_runtime, scale=scale, zeros=zeros)
    torch.cuda.synchronize()

    group_ids = torch.arange(K, device="cuda") // group_size
    scale_full = scale[:, group_ids]
    zeros_full = zeros[:, group_ids]
    W_dequant = (W_unpacked.to(torch.float16) - zeros_full) * scale_full
    ref = torch.matmul(A.float(), W_dequant.float().T).to(torch.float16)

    max_abs_error = (C - ref).abs().max().item()
    mean_abs_error = (C - ref).abs().mean().item()

    print(
        f"PASS_CHECK transform_uint4_group M={M} N={N} K={K} group_size={group_size} "
        f"max_abs_error={max_abs_error} mean_abs_error={mean_abs_error}"
    )
    if max_abs_error > tolerance:
        raise AssertionError(
            f"uint4_group max_abs_error={max_abs_error} exceeds tolerance={tolerance}"
        )


def main() -> None:
    torch.manual_seed(0)

    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("backend: tl_modern")

    cases = [
        (128, 256, 256),
        (64, 64, 128),
        (256, 128, 256),
    ]

    for case in cases:
        run_int4_case(*case)
        run_uint4_group_case(*case, group_size=128)

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
