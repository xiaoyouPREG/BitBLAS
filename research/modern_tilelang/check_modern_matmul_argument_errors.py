import traceback

import torch
import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind


def _make_fp16_op(M: int = 128, N: int = 256, K: int = 256, with_bias: bool = False):
    cfg = bitblas.MatmulConfig(
        M=M,
        N=N,
        K=K,
        A_dtype="float16",
        W_dtype="float16",
        out_dtype="float16",
        accum_dtype="float32",
        layout="nt",
        with_bias=with_bias,
        propagate_a=TransformKind.NonTransform,
        propagate_b=TransformKind.NonTransform,
        fast_decoding=False,
    )
    return bitblas.Matmul(config=cfg, target="cuda", backend="tl_modern", enable_tuning=False)


def _expect_error(name: str, expected_type: type[BaseException], expected_substring: str, fn) -> None:
    try:
        fn()
    except expected_type as err:
        message = str(err)
        if expected_substring and expected_substring not in message:
            raise AssertionError(
                f"{name}: error message mismatch: "
                f"expected substring {expected_substring!r}, got {message!r}"
            ) from err
        print(f"PASS_ERROR {name}: {type(err).__name__}: {message}")
        return
    raise AssertionError(f"{name}: expected {expected_type.__name__}")


def test_batched_a_shape_error() -> None:
    M, N, K = 128, 256, 256
    op = _make_fp16_op(M=M, N=N, K=K)
    A = torch.randn((2, M + 1, K), device="cuda", dtype=torch.float16)
    W = torch.randn((N, K), device="cuda", dtype=torch.float16)

    _expect_error(
        "batched_a_shape",
        ValueError,
        f"Expected higher-rank A shape (..., {M}, {K})",
        lambda: op(A, W),
    )


def test_missing_bias_error() -> None:
    M, N, K = 128, 256, 256
    op = _make_fp16_op(M=M, N=N, K=K, with_bias=True)
    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W = torch.randn((N, K), device="cuda", dtype=torch.float16)

    _expect_error(
        "missing_bias",
        ValueError,
        "bias is required when MatmulConfig.with_bias=True",
        lambda: op(A, W),
    )


def test_output_shape_error() -> None:
    M, N, K = 128, 256, 256
    op = _make_fp16_op(M=M, N=N, K=K)
    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W = torch.randn((N, K), device="cuda", dtype=torch.float16)
    bad_output = torch.empty((M, N + 1), device="cuda", dtype=torch.float16)

    _expect_error(
        "output_shape",
        ValueError,
        "Expected output shape",
        lambda: op(A, W, output=bad_output),
    )


def test_batched_output_shape_error() -> None:
    M, N, K = 64, 64, 128
    op = _make_fp16_op(M=M, N=N, K=K)
    A = torch.randn((2, 3, M, K), device="cuda", dtype=torch.float16)
    W = torch.randn((N, K), device="cuda", dtype=torch.float16)
    bad_output = torch.empty((2, 3, M, N + 1), device="cuda", dtype=torch.float16)

    _expect_error(
        "batched_output_shape",
        ValueError,
        "Expected output shape",
        lambda: op(A, W, output=bad_output),
    )


def main() -> None:
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for modern matmul argument error test")

    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("backend: tl_modern")
    print("case: Matmul.forward argument errors")

    test_batched_a_shape_error()
    test_missing_bias_error()
    test_output_shape_error()
    test_batched_output_shape_error()

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
