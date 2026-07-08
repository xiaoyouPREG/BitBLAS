import traceback

import torch
import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind
from bitblas.quantization.packing import pack_uint_weight


def _print_kernel_info(op) -> None:
    kernel = getattr(getattr(op, "compiled_kernel", None), "_kernel", None)
    if kernel is None:
        print("compiled_kernel:", type(getattr(op, "compiled_kernel", None)))
        return

    print("compiled_kernel:", type(getattr(op, "compiled_kernel", None)))
    print("out_idx:", getattr(kernel, "out_idx", None))
    for i, param in enumerate(getattr(kernel, "params", []) or []):
        print(
            f"  param[{i}] dtype={getattr(param, 'dtype', None)} "
            f"shape={getattr(param, 'shape', None)}"
        )


def _construct_splitk(config):
    return bitblas.MatmulWithSplitK(
        config=config,
        target="cuda",
        enable_tuning=False,
    )


def run_fp16_case(M: int, N: int, K: int, k_split: int = 2) -> None:
    print(f"CASE fp16 M={M} N={N} K={K} k_split={k_split}")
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

    op = _construct_splitk(cfg)
    print("CONSTRUCT PASS")
    _print_kernel_info(op)

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W = torch.randn((N, K), device="cuda", dtype=torch.float16)
    C = op(A, W)
    torch.cuda.synchronize()
    finite = torch.isfinite(C).all().item()
    print(f"CALL PASS shape={tuple(C.shape)} dtype={C.dtype} finite={finite}")
    if not finite:
        raise AssertionError("fp16 SplitK output contains non-finite values")


def run_int4_case(M: int, N: int, K: int, k_split: int = 2) -> None:
    print(f"CASE int4 M={M} N={N} K={K} k_split={k_split}")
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

    op = _construct_splitk(cfg)
    print("CONSTRUCT PASS")
    _print_kernel_info(op)

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W_u4 = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.int8)
    W_packed = pack_uint_weight(W_u4, bits=4, storage_dtype=torch.int8)
    C = op(A, W_packed)
    torch.cuda.synchronize()
    finite = torch.isfinite(C).all().item()
    print(f"CALL PASS shape={tuple(C.shape)} dtype={C.dtype} finite={finite}")
    if not finite:
        raise AssertionError("int4 SplitK output contains non-finite values")


def run_uint4_group_case(M: int, N: int, K: int, k_split: int = 2, group_size: int = 128) -> None:
    print(f"CASE uint4_group M={M} N={N} K={K} k_split={k_split} group_size={group_size}")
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

    op = _construct_splitk(cfg)
    print("CONSTRUCT PASS")
    _print_kernel_info(op)

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W_u4 = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.uint8)
    W_packed = pack_uint_weight(W_u4, bits=4)
    num_groups = K // group_size
    scale = torch.rand((N, num_groups), device="cuda", dtype=torch.float16)
    zeros = torch.randint(0, 16, (N, num_groups), device="cuda", dtype=torch.float16)
    C = op(A, W_packed, scale=scale, zeros=zeros)
    torch.cuda.synchronize()
    finite = torch.isfinite(C).all().item()
    print(f"CALL PASS shape={tuple(C.shape)} dtype={C.dtype} finite={finite}")
    if not finite:
        raise AssertionError("uint4 group SplitK output contains non-finite values")


def main() -> None:
    torch.manual_seed(0)
    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("operator: MatmulWithSplitK")
    print("backend: inherited modern default")

    cases = [
        (run_fp16_case, (128, 256, 256)),
        (run_int4_case, (128, 256, 256)),
        (run_uint4_group_case, (128, 256, 256)),
    ]

    failures = []
    for fn, args in cases:
        print("-" * 80)
        try:
            fn(*args)
        except BaseException:
            failures.append(fn.__name__)
            print(f"{fn.__name__}: FAILURE")
            traceback.print_exc()

    if failures:
        raise RuntimeError(f"SplitK smoke failures: {failures}")

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
