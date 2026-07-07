import traceback

import torch
import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind


def pack_uint4(weight_u4: torch.Tensor) -> torch.Tensor:
    """Pack uint4 values [0, 15] into int8 storage.

    Input shape:  (N, K)
    Output shape: (N, K / 2)
    """
    weight_u4 = weight_u4.to(torch.int8)
    low = weight_u4[:, 0::2]
    high = weight_u4[:, 1::2]
    return (low | (high << 4)).to(torch.int8)


def unpack_uint4_minus_8(weight_packed: torch.Tensor) -> torch.Tensor:
    """Unpack BitBLAS int4 dequant format.

    Kernel semantics:
        uint4 [0, 15] -> float16 -> subtract 8
    """
    low = weight_packed & 0xF
    high = (weight_packed >> 4) & 0xF

    weight_u4 = torch.empty(
        (weight_packed.shape[0], weight_packed.shape[1] * 2),
        device=weight_packed.device,
        dtype=torch.int8,
    )
    weight_u4[:, 0::2] = low
    weight_u4[:, 1::2] = high

    return weight_u4.to(torch.float16) - 8.0


def run_case(M: int, N: int, K: int, tolerance: float = 1.0) -> None:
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
        with_scaling=True,
        with_zeros=False,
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

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W_u4 = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.int8)
    W_packed = pack_uint4(W_u4)
    scale=torch.rand((N, 1), device="cuda", dtype=torch.float16) * 2

    C = op(A, W_packed, scale=scale)
    torch.cuda.synchronize()

    W_dequant = unpack_uint4_minus_8(W_packed) * scale
    ref = torch.matmul(A.float(), W_dequant.float().T).to(torch.float16)

    max_abs_error = (C - ref).abs().max().item()
    mean_abs_error = (C - ref).abs().mean().item()

    print(
        f"PASS_CHECK M={M} N={N} K={K} "
        f"max_abs_error={max_abs_error} mean_abs_error={mean_abs_error}"
    )

    if max_abs_error > tolerance:
        raise AssertionError(
            f"max_abs_error={max_abs_error} exceeds tolerance={tolerance}"
        )


def main() -> None:
    torch.manual_seed(0)

    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("backend: tl_modern")

    cases = [
        (128, 256, 256),
        (64, 64, 128),
        (256, 128, 256),
    ]

    for case in cases:
        run_case(*case)

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise