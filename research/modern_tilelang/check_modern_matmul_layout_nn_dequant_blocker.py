import traceback

import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind


def _expect_blocker(name: str, fn) -> None:
    try:
        fn()
    except NotImplementedError as err:
        message = str(err)
        if "layout='nn'" not in message:
            raise AssertionError(f"{name}: unexpected blocker message: {message}") from err
        print(f"PASS_BLOCKER {name}: {message}")
        return
    raise AssertionError(f"{name}: expected NotImplementedError")


def _make_int4_nn() -> None:
    cfg = bitblas.MatmulConfig(
        M=128,
        N=256,
        K=256,
        A_dtype="float16",
        W_dtype="int4",
        out_dtype="float16",
        accum_dtype="float32",
        storage_dtype="int8",
        layout="nn",
        with_bias=False,
        group_size=-1,
        with_scaling=False,
        with_zeros=False,
        propagate_a=TransformKind.NonTransform,
        propagate_b=TransformKind.NonTransform,
        fast_decoding=False,
    )
    bitblas.Matmul(config=cfg, target="cuda", backend="tl_modern", enable_tuning=False)


def _make_uint4_nn() -> None:
    cfg = bitblas.MatmulConfig(
        M=128,
        N=256,
        K=256,
        A_dtype="float16",
        W_dtype="uint4",
        out_dtype="float16",
        accum_dtype="float32",
        storage_dtype="uint8",
        layout="nn",
        with_bias=False,
        group_size=128,
        with_scaling=True,
        with_zeros=True,
        zeros_mode="original",
        propagate_a=TransformKind.NonTransform,
        propagate_b=TransformKind.NonTransform,
        fast_decoding=False,
    )
    bitblas.Matmul(config=cfg, target="cuda", backend="tl_modern", enable_tuning=False)


def main() -> None:
    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("backend: tl_modern")
    print("case: dequant layout=nn expected blocker")

    _expect_blocker("int4_layout_nn", _make_int4_nn)
    _expect_blocker("uint4_group_layout_nn", _make_uint4_nn)

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
