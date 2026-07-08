import traceback

import torch

from bitblas.quantization import (
    pack_int4_as_uint4_minus_8,
    pack_uint4,
    pack_uint_weight,
    unpack_int4_minus_8,
    unpack_uint4,
    unpack_uint_weight,
)


def assert_equal(name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: shape mismatch {actual.shape} != {expected.shape}")

    if not torch.equal(actual.cpu(), expected.cpu()):
        diff = (actual.to(torch.int16) - expected.to(torch.int16)).abs().max().item()
        raise AssertionError(f"{name}: value mismatch max_abs_diff={diff}")

    print(f"PASS {name} shape={tuple(actual.shape)} dtype={actual.dtype}")


def check_uint4_roundtrip(device: str) -> None:
    weight = torch.randint(0, 16, (7, 64), device=device, dtype=torch.uint8)
    packed = pack_uint4(weight, storage_dtype=torch.uint8)
    unpacked = unpack_uint4(packed, output_dtype=torch.uint8)

    assert packed.shape == (7, 32), packed.shape
    assert packed.dtype == torch.uint8, packed.dtype
    assert_equal("uint4_roundtrip", unpacked, weight)


def check_int4_minus_8_roundtrip(device: str) -> None:
    weight = torch.randint(-8, 8, (5, 64), device=device, dtype=torch.int8)
    packed = pack_int4_as_uint4_minus_8(weight, storage_dtype=torch.int8)
    unpacked = unpack_int4_minus_8(packed, output_dtype=torch.int8)

    assert packed.shape == (5, 32), packed.shape
    assert packed.dtype == torch.int8, packed.dtype
    assert_equal("int4_minus_8_roundtrip", unpacked, weight)


def check_generic_uint_roundtrip(device: str) -> None:
    cases = [
        (1, 64),
        (2, 64),
        (4, 64),
        (8, 64),
    ]

    for bits, k in cases:
        max_value = (1 << bits) - 1
        weight = torch.randint(0, max_value + 1, (3, k), device=device, dtype=torch.uint8)
        packed = pack_uint_weight(weight, bits=bits, storage_dtype=torch.uint8)
        unpacked = unpack_uint_weight(packed, bits=bits, output_dtype=torch.uint8)

        expected_last_dim = k // (8 // bits)
        assert packed.shape == (3, expected_last_dim), packed.shape
        assert packed.dtype == torch.uint8, packed.dtype
        assert_equal(f"uint{bits}_generic_roundtrip", unpacked, weight)


def check_invalid_values(device: str) -> None:
    bad_uint4 = torch.tensor([[0, 16]], device=device, dtype=torch.uint8)
    try:
        pack_uint4(bad_uint4)
    except ValueError:
        print("PASS invalid_uint4_rejected")
    else:
        raise AssertionError("invalid uint4 value was not rejected")

    bad_int4 = torch.tensor([[-9, 0, 7, 8]], device=device, dtype=torch.int8)
    try:
        pack_int4_as_uint4_minus_8(bad_int4)
    except ValueError:
        print("PASS invalid_int4_rejected")
    else:
        raise AssertionError("invalid int4 value was not rejected")


def main() -> None:
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    check_uint4_roundtrip(device)
    check_int4_minus_8_roundtrip(device)
    check_generic_uint_roundtrip(device)
    check_invalid_values(device)

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
