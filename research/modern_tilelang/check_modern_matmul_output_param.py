import traceback

import torch
import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind
from bitblas.quantization import pack_uint4, unpack_int4_minus_8
from bitblas.quantization.packing import pack_uint_weight, unpack_uint_weight


def _assert_output(name: str, result: torch.Tensor, output: torch.Tensor) -> None:
    if result is not output:
        raise AssertionError(f"{name}: returned tensor is not the provided output tensor")


def _assert_close(name: str, actual: torch.Tensor, expected: torch.Tensor, tolerance: float) -> None:
    torch.cuda.synchronize()
    max_abs_error = (actual - expected).abs().max().item()
    mean_abs_error = (actual - expected).abs().mean().item()
    print(
        f"PASS_CHECK {name} "
        f"shape={tuple(actual.shape)} max_abs_error={max_abs_error} mean_abs_error={mean_abs_error}"
    )
    if max_abs_error > tolerance:
        raise AssertionError(
            f"{name}: max_abs_error={max_abs_error} exceeds tolerance={tolerance}"
        )


def run_fp16_output_case(M: int, N: int, K: int, tolerance: float = 1.0) -> None:
    name = f"fp16_output M={M} N={N} K={K}"
    cfg = bitblas.MatmulConfig(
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
    )
    op = bitblas.Matmul(config=cfg, target="cuda", backend="tl_modern", enable_tuning=False)

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W = torch.randn((N, K), device="cuda", dtype=torch.float16)
    output = torch.empty((M, N), device="cuda", dtype=torch.float16)

    result = op(A, W, output=output)
    ref = torch.matmul(A.float(), W.float().T).to(torch.float16)
    _assert_output(name, result, output)
    _assert_close(name, output, ref, tolerance)


def run_fp16_batched_output_case(
    B0: int,
    B1: int,
    M: int,
    N: int,
    K: int,
    tolerance: float = 1.0,
) -> None:
    name = f"fp16_batched_output B0={B0} B1={B1} M={M} N={N} K={K}"
    cfg = bitblas.MatmulConfig(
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
    )
    op = bitblas.Matmul(config=cfg, target="cuda", backend="tl_modern", enable_tuning=False)

    A = torch.randn((B0, B1, M, K), device="cuda", dtype=torch.float16)
    W = torch.randn((N, K), device="cuda", dtype=torch.float16)
    output = torch.empty((B0, B1, M, N), device="cuda", dtype=torch.float16)

    result = op(A, W, output=output)
    ref = torch.matmul(A.float(), W.float().T).to(torch.float16)
    _assert_output(name, result, output)
    _assert_close(name, output, ref, tolerance)


def run_int4_output_case(M: int, N: int, K: int, tolerance: float = 1.0) -> None:
    name = f"int4_output M={M} N={N} K={K}"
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
    W_u4 = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.int8)
    W_packed = pack_uint4(W_u4, storage_dtype=torch.int8)
    output = torch.empty((M, N), device="cuda", dtype=torch.float16)

    result = op(A, W_packed, output=output)
    W_dequant = unpack_int4_minus_8(W_packed)
    ref = torch.matmul(A.float(), W_dequant.float().T).to(torch.float16)
    _assert_output(name, result, output)
    _assert_close(name, output, ref, tolerance)


def run_uint4_group_output_case(
    M: int,
    N: int,
    K: int,
    group_size: int = 128,
    tolerance: float = 1.0,
) -> None:
    name = f"uint4_group_output M={M} N={N} K={K} group_size={group_size}"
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
    W_u4 = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.uint8)
    W_packed = pack_uint_weight(W_u4, bits=4)
    num_groups = K // group_size
    scale = torch.rand((N, num_groups), device="cuda", dtype=torch.float16) * 2
    zeros = torch.randint(0, 16, (N, num_groups), device="cuda", dtype=torch.float16)
    output = torch.empty((M, N), device="cuda", dtype=torch.float16)

    result = op(A, W_packed, scale=scale, zeros=zeros, output=output)

    group_ids = torch.arange(K, device="cuda") // group_size
    scale_full = scale[:, group_ids]
    zeros_full = zeros[:, group_ids]
    W_dequant = (unpack_uint_weight(W_packed, bits=4) - zeros_full) * scale_full
    ref = torch.matmul(A.float(), W_dequant.float().T).to(torch.float16)
    _assert_output(name, result, output)
    _assert_close(name, output, ref, tolerance)


def main() -> None:
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for modern matmul output parameter test")

    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("backend: tl_modern")
    print("case: output= preallocated tensor correctness")

    run_fp16_output_case(128, 256, 256)
    run_fp16_batched_output_case(2, 3, 64, 64, 128)
    run_int4_output_case(128, 256, 256)
    run_uint4_group_output_case(128, 256, 256, group_size=128)

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
