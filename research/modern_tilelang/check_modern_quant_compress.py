import traceback

import torch

from bitblas.ops.quant_compress.modern_tilelang import (
    quant_compress_int4_as_uint4_minus_8,
    quant_compress_uint4,
)
from bitblas.quantization import pack_int4_as_uint4_minus_8, pack_uint4


def run_uint4_case(N: int, K: int) -> None:
    weight = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.uint8)

    expected = pack_uint4(weight, storage_dtype=torch.uint8)
    actual = quant_compress_uint4(weight)
    torch.cuda.synchronize()

    if actual.shape != expected.shape:
        raise AssertionError(f"shape mismatch: {actual.shape} != {expected.shape}")
    if actual.dtype != expected.dtype:
        raise AssertionError(f"dtype mismatch: {actual.dtype} != {expected.dtype}")
    if not torch.equal(actual, expected):
        diff = (actual.to(torch.int16) - expected.to(torch.int16)).abs().max().item()
        raise AssertionError(f"value mismatch max_abs_diff={diff}")

    print(f"PASS uint4 N={N} K={K} shape={tuple(actual.shape)} dtype={actual.dtype}")


def run_int4_case(N: int, K: int) -> None:
    weight = torch.randint(-8, 8, (N, K), device="cuda", dtype=torch.int8)

    expected = pack_int4_as_uint4_minus_8(weight, storage_dtype=torch.uint8)
    actual = quant_compress_int4_as_uint4_minus_8(weight)
    torch.cuda.synchronize()

    if actual.shape != expected.shape:
        raise AssertionError(f"shape mismatch: {actual.shape} != {expected.shape}")
    if actual.dtype != expected.dtype:
        raise AssertionError(f"dtype mismatch: {actual.dtype} != {expected.dtype}")
    if not torch.equal(actual, expected):
        diff = (actual.to(torch.int16) - expected.to(torch.int16)).abs().max().item()
        raise AssertionError(f"value mismatch max_abs_diff={diff}")

    print(f"PASS int4 N={N} K={K} shape={tuple(actual.shape)} dtype={actual.dtype}")


def check_invalid_values() -> None:
    uint4_weight = torch.zeros((1, 2), device="cuda", dtype=torch.uint8)
    uint4_weight[0, 1] = 16
    try:
        quant_compress_uint4(uint4_weight)
    except ValueError:
        print("PASS invalid_uint4_rejected")
    else:
        raise AssertionError("invalid uint4 value was not rejected")

    int4_weight = torch.tensor([[-9, 0, 7, 8]], device="cuda", dtype=torch.int8)
    try:
        quant_compress_int4_as_uint4_minus_8(int4_weight)
    except ValueError:
        print("PASS invalid_int4_rejected")
    else:
        raise AssertionError("invalid int4 value was not rejected")


def main() -> None:
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for modern TileLang quant compress test")

    cases = [
        (256, 256),
        (64, 128),
        (128, 512),
        (7, 64),
    ]

    for case in cases:
        run_uint4_case(*case)
        run_int4_case(*case)

    check_invalid_values()
    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
