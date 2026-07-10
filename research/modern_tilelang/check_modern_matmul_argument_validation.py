import traceback

import torch
import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind
from bitblas.quantization import pack_uint4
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


def _make_dense_op(M: int = 128, N: int = 256, K: int = 256, layout: str = "nt"):
    cfg = bitblas.MatmulConfig(
        M=M,
        N=N,
        K=K,
        A_dtype="float16",
        W_dtype="float16",
        out_dtype="float16",
        accum_dtype="float32",
        layout=layout,
        with_bias=False,
        propagate_a=TransformKind.NonTransform,
        propagate_b=TransformKind.NonTransform,
        fast_decoding=False,
    )
    return bitblas.Matmul(config=cfg, target="cuda", backend="tl_modern", enable_tuning=False)


def _make_int4_op(M: int = 128, N: int = 256, K: int = 256):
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
    return bitblas.Matmul(config=cfg, target="cuda", backend="tl_modern", enable_tuning=False)


def _make_uint4_group_op(
    M: int = 128,
    N: int = 256,
    K: int = 256,
    group_size: int = 128,
):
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
    return bitblas.Matmul(config=cfg, target="cuda", backend="tl_modern", enable_tuning=False)


def test_dense_w_shape_error() -> None:
    M, N, K = 128, 256, 256
    op = _make_dense_op(M=M, N=N, K=K, layout="nt")
    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    bad_W = torch.randn((N + 1, K), device="cuda", dtype=torch.float16)

    _expect_error(
        "dense_w_shape",
        ValueError,
        "Expected W shape",
        lambda: op(A, bad_W),
    )


def test_dense_w_dtype_error() -> None:
    M, N, K = 128, 256, 256
    op = _make_dense_op(M=M, N=N, K=K, layout="nt")
    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    bad_W = torch.randint(0, 8, (N, K), device="cuda", dtype=torch.int8)

    _expect_error(
        "dense_w_dtype",
        TypeError,
        "Expected W dtype",
        lambda: op(A, bad_W),
    )


def test_int4_w_shape_error() -> None:
    M, N, K = 128, 256, 256
    op = _make_int4_op(M=M, N=N, K=K)
    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W_u4 = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.int8)
    good_W = pack_uint4(W_u4, storage_dtype=torch.int8)
    bad_W = good_W[:, :-1].contiguous()

    _expect_error(
        "int4_w_shape",
        ValueError,
        "Expected W shape",
        lambda: op(A, bad_W),
    )


def test_int4_w_dtype_error() -> None:
    M, N, K = 128, 256, 256
    op = _make_int4_op(M=M, N=N, K=K)
    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    bad_W = torch.randint(0, 16, (N, K // 2), device="cuda", dtype=torch.uint8)

    _expect_error(
        "int4_w_dtype",
        TypeError,
        "Expected W dtype",
        lambda: op(A, bad_W),
    )


def test_uint4_group_scale_shape_error() -> None:
    M, N, K, group_size = 128, 256, 256, 128
    op = _make_uint4_group_op(M=M, N=N, K=K, group_size=group_size)
    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W_u4 = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.uint8)
    W_packed = pack_uint_weight(W_u4, bits=4)
    bad_scale = torch.rand((N, K // group_size + 1), device="cuda", dtype=torch.float16)
    zeros = torch.randint(0, 16, (N, K // group_size), device="cuda", dtype=torch.float16)

    _expect_error(
        "uint4_group_scale_shape",
        ValueError,
        "Expected scale shape",
        lambda: op(A, W_packed, scale=bad_scale, zeros=zeros),
    )


def test_uint4_group_zeros_shape_error() -> None:
    M, N, K, group_size = 128, 256, 256, 128
    op = _make_uint4_group_op(M=M, N=N, K=K, group_size=group_size)
    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W_u4 = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.uint8)
    W_packed = pack_uint_weight(W_u4, bits=4)
    scale = torch.rand((N, K // group_size), device="cuda", dtype=torch.float16)
    bad_zeros = torch.randint(0, 16, (N + 1, K // group_size), device="cuda", dtype=torch.float16)

    _expect_error(
        "uint4_group_zeros_shape",
        ValueError,
        "Expected zeros shape",
        lambda: op(A, W_packed, scale=scale, zeros=bad_zeros),
    )


def main() -> None:
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for modern matmul argument validation test")

    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("backend: tl_modern")
    print("case: Matmul.forward argument validation")

    test_dense_w_shape_error()
    test_dense_w_dtype_error()
    test_int4_w_shape_error()
    test_int4_w_dtype_error()
    test_uint4_group_scale_shape_error()
    test_uint4_group_zeros_shape_error()

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
