import traceback

import torch
import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind
from bitblas.quantization.packing import pack_uint_weight, unpack_uint_weight
from bitblas.quantization import pack_uint4, unpack_int4_minus_8


def _assert_close(name: str, C: torch.Tensor, ref: torch.Tensor, tolerance: float) -> None:
    max_abs_error = (C - ref).abs().max().item()
    mean_abs_error = (C - ref).abs().mean().item()
    print(f"PASS_CHECK {name} max_abs_error={max_abs_error} mean_abs_error={mean_abs_error}")
    if max_abs_error > tolerance:
        raise AssertionError(
            f"{name}: max_abs_error={max_abs_error} exceeds tolerance={tolerance}"
        )


def _construct(config):
    return bitblas.MatmulWithSplitK(
        config=config,
        target="cuda",
        enable_tuning=False,
    )


def run_fp16_case(M: int, N: int, K: int, k_split: int = 2, tolerance: float = 0.1) -> None:
    cfg = bitblas.MatmulConfigWithSplitK(
        M=M,
        N=N,
        K=K,
        A_dtype="float16",
        W_dtype="float16",
        out_dtype="float16",
        accum_dtype="float32",
        layout="nt",
        with_bias=False,
        propagate_a=TransformKind.NonTransform,
        propagate_b=TransformKind.NonTransform,
        fast_decoding=False,
        k_split=k_split,
    )
    op = _construct(cfg)

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W = torch.randn((N, K), device="cuda", dtype=torch.float16)
    C = op(A, W)
    torch.cuda.synchronize()

    ref = torch.matmul(A.float(), W.float().T).to(torch.float16)
    _assert_close(f"fp16 M={M} N={N} K={K} k_split={k_split}", C, ref, tolerance)


def run_int4_case(M: int, N: int, K: int, k_split: int = 2, tolerance: float = 1.0) -> None:
    cfg = bitblas.MatmulConfigWithSplitK(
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
        k_split=k_split,
    )
    op = _construct(cfg)

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W_u4 = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.int8)
    W_packed = pack_uint4(W_u4, storage_dtype=torch.int8)
    C = op(A, W_packed)
    torch.cuda.synchronize()

    W_dequant = unpack_int4_minus_8(W_packed)
    ref = torch.matmul(A.float(), W_dequant.float().T).to(torch.float16)
    _assert_close(f"int4 M={M} N={N} K={K} k_split={k_split}", C, ref, tolerance)


def run_uint4_group_case(
    M: int,
    N: int,
    K: int,
    k_split: int = 2,
    group_size: int = 128,
    tolerance: float = 1.0,
) -> None:
    cfg = bitblas.MatmulConfigWithSplitK(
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
        k_split=k_split,
    )
    op = _construct(cfg)

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W_u4 = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.uint8)
    W_packed = pack_uint_weight(W_u4, bits=4)

    num_groups = K // group_size
    scale = torch.rand((N, num_groups), device="cuda", dtype=torch.float16) * 2
    zeros = torch.randint(0, 16, (N, num_groups), device="cuda", dtype=torch.float16)

    C = op(A, W_packed, scale=scale, zeros=zeros)
    torch.cuda.synchronize()

    group_ids = torch.arange(K, device="cuda") // group_size
    scale_full = scale[:, group_ids]
    zeros_full = zeros[:, group_ids]
    W_dequant = (unpack_uint_weight(W_packed, bits=4) - zeros_full) * scale_full
    ref = torch.matmul(A.float(), W_dequant.float().T).to(torch.float16)
    _assert_close(
        f"uint4_group M={M} N={N} K={K} k_split={k_split} group_size={group_size}",
        C,
        ref,
        tolerance,
    )


def main() -> None:
    torch.manual_seed(0)
    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("operator: MatmulWithSplitK")
    print("backend: inherited modern default")
    print("note: modern compatibility path currently reuses regular Matmul scheduler")

    cases = [
        (128, 256, 256),
        (64, 64, 128),
        (256, 128, 256),
    ]

    for M, N, K in cases:
        run_fp16_case(M, N, K, k_split=2, tolerance=0.1)
        run_int4_case(M, N, K, k_split=2, tolerance=1.0)
        run_uint4_group_case(M, N, K, k_split=2, group_size=128, tolerance=1.0)

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
