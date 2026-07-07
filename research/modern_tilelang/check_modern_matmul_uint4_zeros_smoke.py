import traceback

import torch
import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind


def run_case(M: int, N: int, K: int) -> None:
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

    # uint4 packed into uint8/int8-compatible storage: logical W shape is (N, K),
    # packed storage shape is (N, K / 2). Use int8 because torch has no uint4 and
    # BitBLAS storage paths commonly accept byte tensors through int8/uint8 ABI.
    W_packed = torch.randint(0, 16, (N, K // 2), device="cuda", dtype=torch.uint8)

    scale = torch.rand((N, 1), device="cuda", dtype=torch.float16) * 2
    zeros = torch.randint(0, 16, (N, 1), device="cuda", dtype=torch.float16)

    C = op(A, W_packed, scale=scale, zeros=zeros)
    torch.cuda.synchronize()

    print(
        f"PASS_SMOKE M={M} N={N} K={K} "
        f"shape={tuple(C.shape)} dtype={C.dtype} finite={torch.isfinite(C).all().item()}"
    )


def main() -> None:
    torch.manual_seed(0)

    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("backend: tl_modern")
    print("case: uint4 with_scaling=True with_zeros=True zeros_mode=original")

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
