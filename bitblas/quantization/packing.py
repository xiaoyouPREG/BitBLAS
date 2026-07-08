# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""PyTorch reference utilities for low-bit weight packing.

These helpers are intentionally independent from TVM/TileLang. They provide a
small, stable reference implementation that can be used by modern TileLang tests
and by future GPU pack kernels.
"""

from __future__ import annotations

from typing import Literal

import torch


StorageDType = Literal["uint8", "int8"]


def _check_bits(bits: int) -> None:
    if bits not in (1, 2, 4, 8):
        raise ValueError(f"bits must be one of 1, 2, 4, 8, got {bits}")


def _torch_storage_dtype(storage_dtype: StorageDType | torch.dtype) -> torch.dtype:
    if storage_dtype in ("uint8", torch.uint8):
        return torch.uint8
    if storage_dtype in ("int8", torch.int8):
        return torch.int8
    raise ValueError(f"storage_dtype must be 'uint8' or 'int8', got {storage_dtype}")


def pack_uint_weight(
    weight: torch.Tensor,
    bits: int,
    storage_dtype: StorageDType | torch.dtype = torch.uint8,
) -> torch.Tensor:
    """Pack unsigned low-bit values into byte storage.

    Parameters
    ----------
    weight:
        Tensor with shape ``(..., K)``. Values must be in
        ``[0, 2 ** bits - 1]``.
    bits:
        Number of bits per logical element. Supported values: 1, 2, 4, 8.
    storage_dtype:
        Byte storage dtype. Use ``torch.uint8`` for uint paths and ``torch.int8``
        when matching older BitBLAS int8 storage ABI.

    Returns
    -------
    torch.Tensor
        Packed tensor with shape ``(..., K // (8 // bits))``.
    """
    _check_bits(bits)
    out_dtype = _torch_storage_dtype(storage_dtype)

    values_per_byte = 8 // bits
    if weight.shape[-1] % values_per_byte != 0:
        raise ValueError(
            f"last dimension {weight.shape[-1]} must be divisible by {values_per_byte}")

    max_value = (1 << bits) - 1
    if torch.any(weight < 0) or torch.any(weight > max_value):
        raise ValueError(f"weight values must be in [0, {max_value}] for bits={bits}")

    unpacked = weight.to(torch.uint8)
    packed_shape = unpacked.shape[:-1] + (unpacked.shape[-1] // values_per_byte,)
    packed = torch.zeros(packed_shape, dtype=torch.uint8, device=weight.device)

    for lane in range(values_per_byte):
        lane_values = unpacked[..., lane::values_per_byte] & max_value
        packed |= lane_values << (bits * lane)

    return packed.to(out_dtype)


def unpack_uint_weight(
    packed: torch.Tensor,
    bits: int,
    output_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Unpack unsigned low-bit values from byte storage.

    This is the inverse of :func:`pack_uint_weight`.
    """
    _check_bits(bits)
    values_per_byte = 8 // bits
    max_value = (1 << bits) - 1

    packed_u8 = packed.to(torch.uint8)
    unpacked_shape = packed_u8.shape[:-1] + (packed_u8.shape[-1] * values_per_byte,)
    unpacked = torch.empty(unpacked_shape, dtype=torch.uint8, device=packed.device)

    for lane in range(values_per_byte):
        unpacked[..., lane::values_per_byte] = (packed_u8 >> (bits * lane)) & max_value

    return unpacked.to(output_dtype)


def pack_int4_as_uint4_minus_8(
    weight: torch.Tensor,
    storage_dtype: StorageDType | torch.dtype = torch.int8,
) -> torch.Tensor:
    """Pack signed int4 values using BitBLAS modern int4 dequant semantics.

    Modern BitBLAS int4 dequant currently interprets stored values as
    ``uint4 - 8`` rather than two's-complement signed int4. Therefore values in
    ``[-8, 7]`` are shifted to ``[0, 15]`` before packing.
    """
    if torch.any(weight < -8) or torch.any(weight > 7):
        raise ValueError("int4 weight values must be in [-8, 7]")

    return pack_uint_weight(weight.to(torch.int16) + 8, bits=4, storage_dtype=storage_dtype)


def unpack_int4_minus_8(
    packed: torch.Tensor,
    output_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Unpack BitBLAS modern int4 format as ``uint4 - 8``."""
    return unpack_uint_weight(packed, bits=4, output_dtype=output_dtype) - 8


def pack_uint4(
    weight: torch.Tensor,
    storage_dtype: StorageDType | torch.dtype = torch.uint8,
) -> torch.Tensor:
    """Convenience wrapper for unsigned uint4 packing."""
    return pack_uint_weight(weight, bits=4, storage_dtype=storage_dtype)


def unpack_uint4(
    packed: torch.Tensor,
    output_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Convenience wrapper for unsigned uint4 unpacking."""
    return unpack_uint_weight(packed, bits=4, output_dtype=output_dtype)
