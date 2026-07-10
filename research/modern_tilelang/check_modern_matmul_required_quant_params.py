import traceback

import torch
import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind
from bitblas.quantization.packing import pack_uint_weight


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


def _make_uint4_op(with_scaling: bool, with_zeros: bool):
    cfg = bitblas.MatmulConfig(
        M=128,
        N=256,
        K=256,
        A_dtype="float16",
        W_dtype="uint4",
        out_dtype="float16",
        accum_dtype="float32",
        storage_dtype="uint8",
        layout="nt",
        with_bias=False,
        group_size=128,
        with_scaling=with_scaling,
        with_zeros=with_zeros,
        zeros_mode="original",
        propagate_a=TransformKind.NonTransform,
        propagate_b=TransformKind.NonTransform,
        fast_decoding=False,
    )
    return bitblas.Matmul(config=cfg, target="cuda", backend="tl_modern", enable_tuning=False)


def _inputs():
    M, N, K = 128, 256, 256
    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W_u4 = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.uint8)
    W_packed = pack_uint_weight(W_u4, bits=4)
    scale = torch.rand((N, 2), device="cuda", dtype=torch.float16)
    zeros = torch.randint(0, 16, (N, 2), device="cuda", dtype=torch.float16)
    return A, W_packed, scale, zeros


def test_missing_scale_error() -> None:
    op = _make_uint4_op(with_scaling=True, with_zeros=False)
    A, W_packed, _scale, _zeros = _inputs()

    _expect_error(
        "missing_scale",
        ValueError,
        "scale is required when MatmulConfig.with_scaling=True",
        lambda: op(A, W_packed),
    )


def test_missing_zeros_error() -> None:
    op = _make_uint4_op(with_scaling=True, with_zeros=True)
    A, W_packed, scale, _zeros = _inputs()

    _expect_error(
        "missing_zeros",
        ValueError,
        "zeros is required when MatmulConfig.with_zeros=True",
        lambda: op(A, W_packed, scale=scale),
    )


def test_present_scale_zeros_smoke() -> None:
    op = _make_uint4_op(with_scaling=True, with_zeros=True)
    A, W_packed, scale, zeros = _inputs()
    C = op(A, W_packed, scale=scale, zeros=zeros)
    torch.cuda.synchronize()
    if C.shape != (128, 256):
        raise AssertionError(f"unexpected output shape: {tuple(C.shape)}")
    if C.dtype != torch.float16:
        raise AssertionError(f"unexpected output dtype: {C.dtype}")
    if not torch.isfinite(C).all().item():
        raise AssertionError("output contains non-finite values")
    print(f"PASS_SMOKE present_scale_zeros shape={tuple(C.shape)} dtype={C.dtype}")


def main() -> None:
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for modern required quant params test")

    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("backend: tl_modern")
    print("case: required quant params")

    test_missing_scale_error()
    test_missing_zeros_error()
    test_present_scale_zeros_smoke()

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
