import traceback

import torch

from bitblas.ops.general_matmul.tilelang.dequantize.modern_lop3_decode import (
    decode_int4_minus_8_to_fp16,
    decode_uint4_to_fp16,
)
from bitblas.quantization import (
    pack_int4_as_uint4_minus_8,
    pack_uint4,
    unpack_int4_minus_8,
    unpack_uint4,
)


def _assert_equal(name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.cuda.synchronize()
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: shape mismatch {tuple(actual.shape)} != {tuple(expected.shape)}")
    if actual.dtype != expected.dtype:
        raise AssertionError(f"{name}: dtype mismatch {actual.dtype} != {expected.dtype}")
    if not torch.equal(actual, expected):
        diff = (actual - expected).abs().max().item()
        raise AssertionError(f"{name}: value mismatch max_abs_diff={diff}")
    print(f"PASS {name} shape={tuple(actual.shape)} dtype={actual.dtype}")


def run_uint4_case(N: int, K: int) -> None:
    weight = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.uint8)
    packed = pack_uint4(weight, storage_dtype=torch.uint8)
    actual = decode_uint4_to_fp16(packed)
    expected = unpack_uint4(packed, output_dtype=torch.float16)
    _assert_equal(f"uint4_decode N={N} K={K}", actual, expected)


def run_int4_case(N: int, K: int) -> None:
    weight = torch.randint(-8, 8, (N, K), device="cuda", dtype=torch.int8)
    packed = pack_int4_as_uint4_minus_8(weight, storage_dtype=torch.int8)
    actual = decode_int4_minus_8_to_fp16(packed)
    expected = unpack_int4_minus_8(packed, output_dtype=torch.float16)
    _assert_equal(f"int4_minus_8_decode N={N} K={K}", actual, expected)


def check_invalid_inputs() -> None:
    cpu_packed = torch.zeros((1, 1), dtype=torch.uint8)
    try:
        decode_uint4_to_fp16(cpu_packed)
    except ValueError:
        print("PASS cpu_input_rejected")
    else:
        raise AssertionError("CPU input was not rejected")

    wrong_dtype = torch.zeros((1, 1), device="cuda", dtype=torch.int8)
    try:
        decode_uint4_to_fp16(wrong_dtype)
    except TypeError:
        print("PASS wrong_dtype_rejected")
    else:
        raise AssertionError("wrong dtype was not rejected")


def main() -> None:
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for modern TileLang LOP3 decode test")

    cases = [
        (256, 256),
        (64, 128),
        (128, 512),
        (7, 64),
    ]

    for N, K in cases:
        run_uint4_case(N, K)
        run_int4_case(N, K)

    check_invalid_inputs()
    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
