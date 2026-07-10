import traceback

import torch
import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind


class ExpectedModernBlocker(RuntimeError):
    pass


def _print_kernel_info(op) -> None:
    print("propagate_a:", op.propagate_a)
    print("propagate_b:", op.propagate_b)
    print("ladder_permutate_a:", type(getattr(op, "ladder_permutate_a", None)))
    print("ladder_permutate_b:", type(getattr(op, "ladder_permutate_b", None)))
    print("compiled_kernel:", type(getattr(op, "compiled_kernel", None)))
    kernel = getattr(getattr(op, "compiled_kernel", None), "_kernel", None)
    if kernel is not None:
        print("out_idx:", getattr(kernel, "out_idx", None))
        params = getattr(kernel, "params", None)
        if params is not None:
            for idx, param in enumerate(params):
                print(f"  param[{idx}] dtype={param.dtype} shape={param.shape}")


def run_case(M: int, N: int, K: int) -> None:
    print("-" * 80)
    print(f"CASE fp16 propagate_a+propagate_b M={M} N={N} K={K}")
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
        propagate_a=TransformKind.IntraWarpTransform,
        propagate_b=TransformKind.LDMatrixTransform,
        fast_decoding=False,
    )
    try:
        op = bitblas.Matmul(
            config=cfg,
            target="cuda",
            backend="tl_modern",
            enable_tuning=False,
        )
    except NotImplementedError as err:
        raise ExpectedModernBlocker(str(err)) from err

    _print_kernel_info(op)

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W = torch.randn((N, K), device="cuda", dtype=torch.float16)

    C = op(A, W)
    torch.cuda.synchronize()
    if not torch.isfinite(C.float()).all().item():
        raise AssertionError("output contains non-finite values")
    print(f"PASS_SMOKE shape={tuple(C.shape)} dtype={C.dtype}")


def main() -> None:
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for modern input-transform smoke test")

    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("backend: tl_modern")
    print("case: propagate_a=IntraWarpTransform propagate_b=LDMatrixTransform")

    try:
        run_case(128, 256, 256)
    except ExpectedModernBlocker as err:
        print("EXPECTED_BLOCKER", err)
        print("RESULT: BLOCKED")
        return

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
