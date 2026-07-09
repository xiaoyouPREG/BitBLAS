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


def run_fp16_nn_case(M: int, N: int, K: int, tolerance: float = 1.0) -> None:
    name = f"fp16_layout_nn M={M} N={N} K={K}"
    cfg = bitblas.MatmulConfig(
        M=M,
        N=N,
        K=K,
        A_dtype="float16",
        W_dtype="float16",
        out_dtype="float16",
        accum_dtype="float32",
        layout="nn",
        with_bias=False,
        propagate_a=TransformKind.NonTransform,
        propagate_b=TransformKind.NonTransform,
        fast_decoding=False,
    )
    op = bitblas.Matmul(config=cfg, target="cuda", backend="tl_modern", enable_tuning=False)

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W = torch.randn((K, N), device="cuda", dtype=torch.float16)
    C = op(A, W)
    ref = torch.matmul(A.float(), W.float()).to(torch.float16)
    _assert_close(name, C, ref, tolerance)


def main() -> None:
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for modern layout=nn fp16 test")

    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("backend: tl_modern")
    print("case: fp16 layout=nn correctness")

    cases = [
        (128, 256, 256),
        (64, 64, 128),
        (256, 128, 256),
    ]

    for case in cases:
        run_fp16_nn_case(*case)

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
