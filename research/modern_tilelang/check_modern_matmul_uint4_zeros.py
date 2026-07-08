import traceback

import torch
import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind
from bitblas.quantization import pack_uint_weight, unpack_uint_weight


def run_case(M: int, N: int, K: int, tolerance: float = 1.0) -> None:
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
        group_size=-1,
        with_scaling=True,
        with_zeros=True,
        zeros_mode="original",
        propagate_a=TransformKind.NonTransform,
        propagate_b=TransformKind.NonTransform,
        fast_decoding=False,
    )

    op = bitblas.Matmul(
        config=cfg,
        target="cuda",
        backend="tl_modern",
        enable_tuning=False,
    )

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W_u4 = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.int8)
    W_packed = pack_uint_weight(W_u4, bits=4)
    scale=torch.rand((N, 1), device="cuda", dtype=torch.float16) * 2
    zeros = torch.randint(0, 16, (N, 1), device="cuda", dtype=torch.float16)

    C = op(A, W_packed, scale=scale, zeros=zeros)
    torch.cuda.synchronize()

    W_dequant = (unpack_uint_weight(W_packed, bits=4) - zeros) * scale
    ref = torch.matmul(A.float(), W_dequant.float().T).to(torch.float16)

    max_abs_error = (C - ref).abs().max().item()
    mean_abs_error = (C - ref).abs().mean().item()

    print(
        f"PASS_CHECK M={M} N={N} K={K} "
        f"max_abs_error={max_abs_error} mean_abs_error={mean_abs_error}"
    )

    if max_abs_error > tolerance:
        raise AssertionError(
            f"max_abs_error={max_abs_error} exceeds tolerance={tolerance}"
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
        run_case(*case)

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise