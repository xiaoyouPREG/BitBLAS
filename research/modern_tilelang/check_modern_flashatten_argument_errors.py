import traceback

import torch
import tilelang
import bitblas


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


def _make_op(layout: str = "nnn", is_causal: bool = False):
    cfg = bitblas.FlashAttenConfig(
        batch=1,
        heads=4,
        seq_len=128,
        dim=64,
        Q_dtype="float16",
        K_dtype="float16",
        V_dtype="float16",
        Accu_dtype="float32",
        Out_dtype="float16",
        layout=layout,
        is_causal=is_causal,
    )
    return bitblas.FlashAtten(
        config=cfg,
        target="cuda",
        backend="tl_modern",
        enable_tuning=False,
    )


def _valid_inputs(layout: str = "nnn"):
    batch, heads, seq_len, dim = 1, 4, 128, 64
    Q = torch.randn((batch, seq_len, heads, dim), device="cuda", dtype=torch.float16)
    if layout == "ntn":
        K = torch.randn((batch, dim, heads, seq_len), device="cuda", dtype=torch.float16)
    else:
        K = torch.randn((batch, seq_len, heads, dim), device="cuda", dtype=torch.float16)
    V = torch.randn((batch, seq_len, heads, dim), device="cuda", dtype=torch.float16)
    return Q, K, V


def test_q_shape_error() -> None:
    op = _make_op(layout="nnn")
    Q, K, V = _valid_inputs(layout="nnn")
    bad_Q = torch.randn((1, 129, 4, 64), device="cuda", dtype=torch.float16)

    _expect_error(
        "q_shape",
        ValueError,
        "Expected Q shape",
        lambda: op(bad_Q, K, V),
    )


def test_k_shape_error_nnn() -> None:
    op = _make_op(layout="nnn")
    Q, _K, V = _valid_inputs(layout="nnn")
    bad_K = torch.randn((1, 128, 4, 65), device="cuda", dtype=torch.float16)

    _expect_error(
        "k_shape_nnn",
        ValueError,
        "Expected K shape",
        lambda: op(Q, bad_K, V),
    )


def test_k_shape_error_ntn() -> None:
    op = _make_op(layout="ntn")
    Q, _K, V = _valid_inputs(layout="ntn")
    bad_K = torch.randn((1, 128, 4, 64), device="cuda", dtype=torch.float16)

    _expect_error(
        "k_shape_ntn",
        ValueError,
        "Expected K shape",
        lambda: op(Q, bad_K, V),
    )


def test_v_shape_error() -> None:
    op = _make_op(layout="nnn")
    Q, K, _V = _valid_inputs(layout="nnn")
    bad_V = torch.randn((1, 128, 5, 64), device="cuda", dtype=torch.float16)

    _expect_error(
        "v_shape",
        ValueError,
        "Expected V shape",
        lambda: op(Q, K, bad_V),
    )


def test_q_dtype_error() -> None:
    op = _make_op(layout="nnn")
    _Q, K, V = _valid_inputs(layout="nnn")
    bad_Q = torch.randn((1, 128, 4, 64), device="cuda", dtype=torch.float32)

    _expect_error(
        "q_dtype",
        TypeError,
        "Expected Q dtype",
        lambda: op(bad_Q, K, V),
    )


def test_output_shape_error() -> None:
    op = _make_op(layout="nnn")
    Q, K, V = _valid_inputs(layout="nnn")
    bad_output = torch.empty((1, 128, 4, 65), device="cuda", dtype=torch.float16)

    _expect_error(
        "output_shape",
        ValueError,
        "Expected output shape",
        lambda: op(Q, K, V, output=bad_output),
    )


def test_unsupported_layout_error() -> None:
    _expect_error(
        "unsupported_layout",
        ValueError,
        "Unsupported layout",
        lambda: _make_op(layout="nnt"),
    )


def main() -> None:
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for modern FlashAtten argument error test")

    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("operator: FlashAtten")
    print("backend: tl_modern")
    print("case: argument errors")

    test_q_shape_error()
    test_k_shape_error_nnn()
    test_k_shape_error_ntn()
    test_v_shape_error()
    test_q_dtype_error()
    test_output_shape_error()
    test_unsupported_layout_error()

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
