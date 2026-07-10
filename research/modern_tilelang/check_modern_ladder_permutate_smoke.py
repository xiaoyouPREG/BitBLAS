import traceback

import torch
import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind
from bitblas.ops.ladder_permutate import LadderPermutate, LadderPermutateConfig


def _print_kernel_info(op) -> None:
    print("compiled_kernel:", type(getattr(op, "compiled_kernel", None)))
    kernel = getattr(getattr(op, "compiled_kernel", None), "_kernel", None)
    if kernel is not None:
        print("out_idx:", getattr(kernel, "out_idx", None))
        params = getattr(kernel, "params", None)
        if params is not None:
            for idx, param in enumerate(params):
                print(f"  param[{idx}] dtype={param.dtype} shape={param.shape}")


def _assert_output(name: str, out: torch.Tensor) -> None:
    torch.cuda.synchronize()
    if not out.is_cuda:
        raise AssertionError(f"{name}: output is not CUDA")
    if not torch.isfinite(out.float()).all().item():
        raise AssertionError(f"{name}: output contains non-finite values")
    print(f"PASS_SMOKE {name} shape={tuple(out.shape)} dtype={out.dtype}")


def run_case(
    *,
    M: int,
    N: int,
    datatype: str,
    storage_dtype: str,
    transform_kind: TransformKind,
    transpose_matrix: bool,
) -> None:
    name = (
        f"ladder M={M} N={N} datatype={datatype} "
        f"storage={storage_dtype} transform={transform_kind.name} transpose={transpose_matrix}"
    )
    print("-" * 80)
    print("CASE", name)
    cfg = LadderPermutateConfig(
        M=M,
        N=N,
        datatype=datatype,
        dequantize_bits=-1,
        storage_dtype=storage_dtype,
        propagate_kind="B",
        transpose_matrix=transpose_matrix,
        transform_kind=transform_kind,
    )
    op = LadderPermutate(config=cfg, target="cuda")
    _print_kernel_info(op)

    dtype = getattr(torch, storage_dtype)
    if dtype in {torch.int8, torch.uint8}:
        inp = torch.randint(0, 8, (M, N), device="cuda", dtype=dtype)
    else:
        inp = torch.randn((M, N), device="cuda", dtype=dtype)

    out = op(inp)
    _assert_output(name, out)


def main() -> None:
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for modern LadderPermutate smoke test")

    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("operator: LadderPermutate")
    print("backend: tl_modern")

    run_case(
        M=256,
        N=256,
        datatype="float16",
        storage_dtype="float16",
        transform_kind=TransformKind.LDMatrixTransform,
        transpose_matrix=True,
    )
    run_case(
        M=256,
        N=128,
        datatype="int8",
        storage_dtype="int8",
        transform_kind=TransformKind.LDMatrixTransform,
        transpose_matrix=True,
    )

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
