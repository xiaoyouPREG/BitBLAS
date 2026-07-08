# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Modern TileLang implementation of low-bit weight compression.

This module is intentionally standalone.  It does not replace the legacy
QuantCompress operator yet; it provides a small GPU kernel that can be validated
against the PyTorch reference packers in :mod:`bitblas.quantization.packing`.
"""

from __future__ import annotations

import torch


def _validate_uint4_weight(weight: torch.Tensor) -> None:
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"weight must be a torch.Tensor, got {type(weight)!r}")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D with shape (N, K), got {tuple(weight.shape)}")
    if weight.dtype is not torch.uint8:
        raise TypeError(f"quant_compress_uint4 expects torch.uint8 input, got {weight.dtype}")
    if weight.shape[-1] % 2 != 0:
        raise ValueError(f"K must be divisible by 2 for uint4 packing, got K={weight.shape[-1]}")
    if not weight.is_cuda:
        raise ValueError("quant_compress_uint4 currently requires a CUDA tensor")


def _validate_int4_weight(weight: torch.Tensor) -> None:
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"weight must be a torch.Tensor, got {type(weight)!r}")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D with shape (N, K), got {tuple(weight.shape)}")
    if weight.dtype is not torch.int8:
        raise TypeError(
            f"quant_compress_int4_as_uint4_minus_8 expects torch.int8 input, got {weight.dtype}")
    if weight.shape[-1] % 2 != 0:
        raise ValueError(f"K must be divisible by 2 for int4 packing, got K={weight.shape[-1]}")
    if not weight.is_cuda:
        raise ValueError("quant_compress_int4_as_uint4_minus_8 currently requires a CUDA tensor")


def _build_quant_compress_uint4_kernel():
    import tilelang
    import tilelang.language as T

    @tilelang.jit(target="cuda")
    def _kernel(
        W,
        block_N: int = 16,
        block_QK: int = 16,
    ):
        N, K = T.const("N, K")
        W: T.Tensor[[N, K], T.uint8]
        QW = T.empty([N, K // 2], T.uint8)

        with T.Kernel(T.ceildiv(K // 2, block_QK), T.ceildiv(N, block_N), threads=128) as (
            bx,
            by,
        ):
            for i, j in T.Parallel(block_N, block_QK):
                n = by * block_N + i
                k_pack = bx * block_QK + j
                if n < N and k_pack < K // 2:
                    low = T.bitwise_and(W[n, k_pack * 2], T.uint8(15))
                    high = T.bitwise_and(W[n, k_pack * 2 + 1], T.uint8(15))
                    QW[n, k_pack] = low | (high << T.uint8(4))

        return QW

    return _kernel


_quant_compress_uint4_kernel = None


def quant_compress_uint4(weight: torch.Tensor) -> torch.Tensor:
    """Pack uint4 values on GPU using modern TileLang.

    Parameters
    ----------
    weight:
        ``torch.uint8`` CUDA tensor with shape ``(N, K)`` and values in
        ``[0, 15]``.

    Returns
    -------
    torch.Tensor
        ``torch.uint8`` CUDA tensor with shape ``(N, K // 2)``.
    """
    _validate_uint4_weight(weight)

    # Keep validation on the Python side.  This is a reference-quality utility,
    # so failing early with a useful error is preferable to silently truncating.
    if torch.any(weight > 15):
        raise ValueError("uint4 weight values must be in [0, 15]")

    global _quant_compress_uint4_kernel
    if _quant_compress_uint4_kernel is None:
        _quant_compress_uint4_kernel = _build_quant_compress_uint4_kernel()

    return _quant_compress_uint4_kernel(weight)

def quant_compress_int4_as_uint4_minus_8(weight: torch.Tensor) -> torch.Tensor:
    """Pack signed int4 values using BitBLAS ``uint4 - 8`` semantics.

    The input tensor contains logical signed int4 values in ``[-8, 7]``.  The
    values are shifted to ``[0, 15]`` and then packed by the same modern TileLang
    uint4 kernel used by :func:`quant_compress_uint4`.
    """
    _validate_int4_weight(weight)

    if torch.any(weight < -8) or torch.any(weight > 7):
        raise ValueError("int4 weight values must be in [-8, 7]")

    return quant_compress_uint4((weight.to(torch.int16) + 8).to(torch.uint8))

