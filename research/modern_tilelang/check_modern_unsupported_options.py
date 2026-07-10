import traceback

import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind


def _base_config(**overrides):
    kwargs = dict(
        M=128,
        N=256,
        K=256,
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
    kwargs.update(overrides)
    return bitblas.MatmulConfig(**kwargs)


def _expect_blocker(name: str, expected_substring: str, fn) -> None:
    try:
        fn()
    except NotImplementedError as err:
        message = str(err)
        if expected_substring not in message:
            raise AssertionError(
                f"{name}: blocker message mismatch: expected {expected_substring!r}, got {message!r}"
            ) from err
        print(f"PASS_BLOCKER {name}: {message}")
        return
    raise AssertionError(f"{name}: expected NotImplementedError")


def test_enable_tuning_blocker() -> None:
    cfg = _base_config()
    _expect_blocker(
        "enable_tuning",
        "enable_tuning=True",
        lambda: bitblas.Matmul(
            config=cfg,
            target="cuda",
            backend="tl_modern",
            enable_tuning=True,
        ),
    )


def test_propagate_a_blocker() -> None:
    cfg = _base_config(
        propagate_a=TransformKind.IntraWarpTransform,
        propagate_b=TransformKind.LDMatrixTransform,
    )
    _expect_blocker(
        "propagate_a",
        "does not support propagate_a",
        lambda: bitblas.Matmul(
            config=cfg,
            target="cuda",
            backend="tl_modern",
            enable_tuning=False,
        ),
    )


def main() -> None:
    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("backend: tl_modern")
    print("case: unsupported modern options")

    test_enable_tuning_blocker()
    test_propagate_a_blocker()

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
