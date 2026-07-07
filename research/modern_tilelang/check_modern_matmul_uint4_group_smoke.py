import traceback

import torch
import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind


def torch_dtype_from_kernel_param(param):
    dtype_name = str(param.dtype)
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "float32":
        return torch.float32
    if dtype_name == "int8":
        return torch.int8
    if dtype_name == "uint8":
        return torch.uint8
    raise TypeError(f"Unsupported kernel param dtype: {dtype_name}")


def make_tensor_from_kernel_param(param, device, fill=None):
    shape = tuple(int(x) for x in param.shape)
    dtype = torch_dtype_from_kernel_param(param)

    if fill is not None:
        return torch.full(shape, fill, dtype=dtype, device=device)

    if dtype in (torch.int8, torch.uint8):
        return torch.randint(0, 16, shape, dtype=dtype, device=device)

    return torch.rand(shape, dtype=dtype, device=device) * 2


def run_case(M: int, N: int, K: int, group_size: int = 128) -> None:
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

    op = bitblas.Matmul(
        config=cfg,
        target="cuda",
        backend="tl_modern",
        enable_tuning=False,
    )

    kernel_params = op.compiled_kernel._kernel.params

    print(f"PARAMS M={M} N={N} K={K} group_size={group_size}")
    for idx, param in enumerate(kernel_params):
        print(f"  {idx}: dtype={param.dtype} shape={param.shape}")

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W_packed = torch.randint(0, 16, (N, K // 2), device="cuda", dtype=torch.uint8)

    # Kernel signature for quantized matmul is:
    # A, B, LUT, Scale, Qzeros, Zeros, Bias, C
    scale = make_tensor_from_kernel_param(kernel_params[3], A.device)
    zeros = make_tensor_from_kernel_param(kernel_params[5], A.device)

    C = op(A, W_packed, scale=scale, zeros=zeros)
    torch.cuda.synchronize()

    print(
        f"PASS_SMOKE M={M} N={N} K={K} group_size={group_size} "
        f"shape={tuple(C.shape)} dtype={C.dtype} finite={torch.isfinite(C).all().item()}"
    )


def main() -> None:
    torch.manual_seed(0)

    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("backend: tl_modern")
    print("case: uint4 with_scaling=True with_zeros=True group_size=128")

    cases = [
        (128, 256, 256),
        (64, 64, 128),
        (256, 128, 256),
    ]

    for case in cases:
        run_case(*case, group_size=128)

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
