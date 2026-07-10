import traceback

import torch
import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind


PUBLIC_BATCH_NAMES = [
    "BatchMatmul",
    "BatchMatMul",
    "BatchMatmulConfig",
    "BatchMatMulConfig",
]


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


def test_public_batch_operator_absent() -> None:
    available = [name for name in PUBLIC_BATCH_NAMES if hasattr(bitblas, name)]
    if available:
        raise AssertionError(
            "Unexpected public batch matmul API found; update this smoke test to exercise it: "
            f"{available}"
        )
    print(
        "EXPECTED_BLOCKER public_batch_matmul_api: "
        f"none of {PUBLIC_BATCH_NAMES} is exported by bitblas"
    )


def test_regular_matmul_rejects_per_batch_weight() -> None:
    batch, M, N, K = 2, 128, 256, 256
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

    A = torch.randn((batch, M, K), device="cuda", dtype=torch.float16)
    per_batch_W = torch.randn((batch, N, K), device="cuda", dtype=torch.float16)

    _expect_error(
        "regular_matmul_per_batch_W",
        ValueError,
        "Expected W shape",
        lambda: op(A, per_batch_W),
    )


def main() -> None:
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for modern batch matmul smoke test")

    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("backend: tl_modern")
    print("case: true batch matmul API smoke/blocker")

    test_public_batch_operator_absent()
    test_regular_matmul_rejects_per_batch_weight()

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
