import traceback

import torch
import tilelang
import bitblas
from bitblas.base.operator_common import TransformKind


def pack_uint4(weight_u4: torch.Tensor) -> torch.Tensor:
    """Pack uint4 values [0, 15] into uint8 storage.

    Input shape:  (N, K)
    Output shape: (N, K / 2)
    """
    weight_u4 = weight_u4.to(torch.uint8)
    low = weight_u4[:, 0::2]
    high = weight_u4[:, 1::2]
    return (low | (high << 4)).to(torch.uint8)


def unpack_uint4(weight_packed: torch.Tensor) -> torch.Tensor:
    """Unpack uint4 values [0, 15] from uint8 storage."""
    low = weight_packed & 0xF
    high = (weight_packed >> 4) & 0xF

    weight_u4 = torch.empty(
        (weight_packed.shape[0], weight_packed.shape[1] * 2),
        device=weight_packed.device,
        dtype=torch.uint8,
    )
    weight_u4[:, 0::2] = low
    weight_u4[:, 1::2] = high

    return weight_u4.to(torch.float16)


def run_case(M: int, N: int, K: int, group_size: int = 128, tolerance: float = 1.0) -> None:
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

    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    W_u4 = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.uint8)
    W_packed = pack_uint4(W_u4)

    num_groups = K // group_size
    scale = torch.rand((N, num_groups), device="cuda", dtype=torch.float16) * 2
    zeros = torch.randint(0, 16, (N, num_groups), device="cuda", dtype=torch.float16)

    C = op(A, W_packed, scale=scale, zeros=zeros)
    torch.cuda.synchronize()

    group_ids = torch.arange(K, device="cuda") // group_size
    scale_full = scale[:, group_ids]
    zeros_full = zeros[:, group_ids]
    W_dequant = (unpack_uint4(W_packed) - zeros_full) * scale_full
    ref = torch.matmul(A.float(), W_dequant.float().T).to(torch.float16)

    max_abs_error = (C - ref).abs().max().item()
    mean_abs_error = (C - ref).abs().mean().item()

    print(
        f"PASS_CHECK M={M} N={N} K={K} group_size={group_size} "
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
