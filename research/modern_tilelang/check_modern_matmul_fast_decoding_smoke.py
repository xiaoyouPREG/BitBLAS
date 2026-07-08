import traceback

import torch
import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind
from bitblas.ops.quant_compress.modern_tilelang import quant_compress_uint4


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
        with_scaling=False,
        with_zeros=False,
        propagate_a=TransformKind.NonTransform,
        propagate_b=TransformKind.NonTransform,
        fast_decoding=True,
    )

    print(f"CONFIG M={M} N={N} K={K} fast_decoding=True")

    op = bitblas.Matmul(
        config=cfg,
        target="cuda",
        backend="tl_modern",
        enable_tuning=False,
    )

    print("OP CONSTRUCT PASS")
    print("compiled_kernel:", type(getattr(op, "compiled_kernel", None)))

    kernel = getattr(getattr(op, "compiled_kernel", None), "_kernel", None)
    if kernel is not None:
        print("out_idx:", getattr(kernel, "out_idx", None))
        params = getattr(kernel, "params", None)
        if params is not None:
            for idx, param in enumerate(params):
                print(f"  param[{idx}] dtype={param.dtype} shape={param.shape}")

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W_u4 = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.uint8)
    W_packed = quant_compress_uint4(W_u4)

    C = op(A, W_packed)
    torch.cuda.synchronize()

    print(
        f"PASS_SMOKE M={M} N={N} K={K} "
        f"shape={tuple(C.shape)} dtype={C.dtype} finite={torch.isfinite(C).all().item()}"
    )


def main() -> None:
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for modern TileLang fast_decoding smoke test")

    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("backend: tl_modern")
    print("case: uint4 fast_decoding=True smoke")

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
