# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Standalone modern TileLang low-bit decode kernels.

This module is the first isolated implementation point for modern TileLang LOP3
fast decoding.  The kernels are intentionally kept outside Matmul routing so the
inline PTX path can be validated independently before it is fused into the main
dequantized matmul kernels.
"""

from __future__ import annotations

import torch


LOP3_DECODE_PRELUDE = r'''
#include <cuda_fp16.h>

extern "C" __device__ __forceinline__ void bitblas_decode_uint4_pair_lop3(
    const void* packed,
    void* low_out,
    void* high_out
) {
    const unsigned char value_u8 = *reinterpret_cast<const unsigned char*>(packed);
    unsigned int value = static_cast<unsigned int>(value_u8);
    unsigned int low;
    unsigned int shifted;
    unsigned int high;

    asm volatile(
        "lop3.b32 %0, %1, %2, %3, %4;\n"
        : "=r"(low)
        : "r"(value), "r"(0x0fu), "r"(0u), "n"(0xea)
    );
    shifted = value >> 4;
    asm volatile(
        "lop3.b32 %0, %1, %2, %3, %4;\n"
        : "=r"(high)
        : "r"(shifted), "r"(0x0fu), "r"(0u), "n"(0xea)
    );

    *reinterpret_cast<half*>(low_out) = __ushort2half_rn(static_cast<unsigned short>(low));
    *reinterpret_cast<half*>(high_out) = __ushort2half_rn(static_cast<unsigned short>(high));
}

extern "C" __device__ __forceinline__ void bitblas_decode_int4_minus_8_pair_lop3(
    const void* packed,
    void* low_out,
    void* high_out
) {
    const unsigned char value_u8 = *reinterpret_cast<const unsigned char*>(packed);
    unsigned int value = static_cast<unsigned int>(value_u8);
    unsigned int low;
    unsigned int shifted;
    unsigned int high;

    asm volatile(
        "lop3.b32 %0, %1, %2, %3, %4;\n"
        : "=r"(low)
        : "r"(value), "r"(0x0fu), "r"(0u), "n"(0xea)
    );
    shifted = value >> 4;
    asm volatile(
        "lop3.b32 %0, %1, %2, %3, %4;\n"
        : "=r"(high)
        : "r"(shifted), "r"(0x0fu), "r"(0u), "n"(0xea)
    );

    *reinterpret_cast<half*>(low_out) = __float2half_rn(static_cast<float>(low) - 8.0f);
    *reinterpret_cast<half*>(high_out) = __float2half_rn(static_cast<float>(high) - 8.0f);
}
'''


LOP3_MATMUL_DEQUANT_PRELUDE = r'''
#include <cuda_fp16.h>

extern "C" __device__ __forceinline__ unsigned int bitblas_lop3_low_nibble(
    unsigned int value
) {
    unsigned int out;
    asm volatile(
        "lop3.b32 %0, %1, %2, %3, %4;\n"
        : "=r"(out)
        : "r"(value), "r"(0x0fu), "r"(0u), "n"(0xea)
    );
    return out;
}

extern "C" __device__ __forceinline__ void bitblas_decode_i4_to_f16_local(
    const void* packed,
    void* out,
    bool is_signed,
    const void* scale,
    const void* zeros,
    int zeros_mode
) {
    const unsigned char* src = reinterpret_cast<const unsigned char*>(packed);
    half* dst = reinterpret_cast<half*>(out);
    const half scale_value = scale == nullptr ? __float2half_rn(1.0f)
                                            : *reinterpret_cast<const half*>(scale);
    const half zero_value = zeros == nullptr ? __float2half_rn(0.0f)
                                           : *reinterpret_cast<const half*>(zeros);

    #pragma unroll
    for (int byte_idx = 0; byte_idx < 4; ++byte_idx) {
        const unsigned int value = static_cast<unsigned int>(src[byte_idx]);

        #pragma unroll
        for (int nibble_idx = 0; nibble_idx < 2; ++nibble_idx) {
            const unsigned int decoded = bitblas_lop3_low_nibble(value >> (4 * nibble_idx));
            float result = static_cast<float>(decoded);
            if (is_signed) {
                result -= 8.0f;
            }
            if (scale != nullptr) {
                if (zeros != nullptr && zeros_mode == 0) {
                    result = (result - __half2float(zero_value)) * __half2float(scale_value);
                } else if (zeros != nullptr && zeros_mode == 1) {
                    result = result * __half2float(scale_value) - __half2float(zero_value);
                } else {
                    result *= __half2float(scale_value);
                }
            }
            dst[byte_idx * 2 + nibble_idx] = __float2half_rn(result);
        }
    }
}

extern "C" __device__ __forceinline__ void decode_i4u_to_f16(
    const void* packed,
    void* out
) {
    bitblas_decode_i4_to_f16_local(packed, out, false, nullptr, nullptr, -1);
}

extern "C" __device__ __forceinline__ void decode_i4s_to_f16(
    const void* packed,
    void* out
) {
    bitblas_decode_i4_to_f16_local(packed, out, true, nullptr, nullptr, -1);
}

extern "C" __device__ __forceinline__ void decode_i4u_to_f16_scale(
    const void* packed,
    void* out,
    const void* scale
) {
    bitblas_decode_i4_to_f16_local(packed, out, false, scale, nullptr, -1);
}

extern "C" __device__ __forceinline__ void decode_i4s_to_f16_scale(
    const void* packed,
    void* out,
    const void* scale
) {
    bitblas_decode_i4_to_f16_local(packed, out, true, scale, nullptr, -1);
}

extern "C" __device__ __forceinline__ void decode_i4u_to_f16_scale_zeros_original(
    const void* packed,
    void* out,
    const void* scale,
    const void* zeros
) {
    bitblas_decode_i4_to_f16_local(packed, out, false, scale, zeros, 0);
}

extern "C" __device__ __forceinline__ void decode_i4u_to_f16_scale_zeros_rescale(
    const void* packed,
    void* out,
    const void* scale,
    const void* zeros
) {
    bitblas_decode_i4_to_f16_local(packed, out, false, scale, zeros, 1);
}
'''


def get_modern_lop3_intrin_group(
    *,
    out_dtype: str,
    source_format: str = "uint",
    source_bit: int = 4,
    storage_dtype: str = "int8",
    with_scaling: bool = False,
    with_zeros: bool = False,
    zeros_mode: str = "original",
    storage_scope: str = "local",
) -> dict[str, str]:
    """Return a modern TileLang LOP3 decode prelude matching the legacy ABI."""
    del storage_scope
    if out_dtype != "float16":
        raise ValueError(f"modern LOP3 fast decoding only supports float16 output, got {out_dtype}")
    if source_bit != 4:
        raise ValueError(f"modern LOP3 fast decoding only supports 4-bit sources, got {source_bit}")
    if source_format not in {"uint", "int"}:
        raise ValueError(f"modern LOP3 fast decoding only supports uint/int sources, got {source_format}")
    if storage_dtype not in {"uint8", "int8"}:
        raise ValueError(f"modern LOP3 fast decoding only supports uint8/int8 storage, got {storage_dtype}")
    if with_zeros and source_format == "int":
        raise ValueError("modern LOP3 fast decoding does not support zeros for signed int4")
    if with_zeros and zeros_mode not in {"original", "rescale"}:
        raise ValueError(f"modern LOP3 fast decoding does not support zeros_mode={zeros_mode!r}")

    source_symbol = "u" if source_format == "uint" else "s"
    func_name = f"decode_i4{source_symbol}_to_f16"
    if with_scaling:
        func_name += "_scale"
    if with_zeros:
        func_name += f"_zeros_{zeros_mode}"

    return {
        "func_name": func_name,
        "c_source": LOP3_MATMUL_DEQUANT_PRELUDE,
        "compute": f"modern_lop3_{func_name}",
    }



def _validate_packed_2d(packed: torch.Tensor, *, dtype: torch.dtype, name: str) -> None:
    if not isinstance(packed, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(packed)!r}")
    if packed.ndim != 2:
        raise ValueError(f"{name} must be 2D with shape (N, packed_K), got {tuple(packed.shape)}")
    if packed.dtype is not dtype:
        raise TypeError(f"{name} expects dtype={dtype}, got {packed.dtype}")
    if not packed.is_cuda:
        raise ValueError(f"{name} currently requires a CUDA tensor")


def _build_decode_uint4_kernel():
    import tilelang
    import tilelang.language as T

    @tilelang.jit(target="cuda")
    def _kernel(
        Packed,
        block_N: int = 16,
        block_PackedK: int = 16,
    ):
        N, PackedK = T.const("N, PackedK")
        Packed: T.Tensor[[N, PackedK], T.uint8]
        Decoded = T.empty([N, PackedK * 2], T.float16)

        with T.Kernel(
            T.ceildiv(PackedK, block_PackedK),
            T.ceildiv(N, block_N),
            threads=128,
            prelude=LOP3_DECODE_PRELUDE,
        ) as (bx, by):
            for i, j in T.Parallel(block_N, block_PackedK):
                n = by * block_N + i
                pk = bx * block_PackedK + j
                if n < N and pk < PackedK:
                    T.call_extern(
                        "handle",
                        "bitblas_decode_uint4_pair_lop3",
                        T.address_of(Packed[n, pk]),
                        T.address_of(Decoded[n, pk * 2]),
                        T.address_of(Decoded[n, pk * 2 + 1]),
                    )

        return Decoded

    return _kernel


def _build_decode_int4_minus_8_kernel():
    import tilelang
    import tilelang.language as T

    @tilelang.jit(target="cuda")
    def _kernel(
        Packed,
        block_N: int = 16,
        block_PackedK: int = 16,
    ):
        N, PackedK = T.const("N, PackedK")
        Packed: T.Tensor[[N, PackedK], T.int8]
        Decoded = T.empty([N, PackedK * 2], T.float16)

        with T.Kernel(
            T.ceildiv(PackedK, block_PackedK),
            T.ceildiv(N, block_N),
            threads=128,
            prelude=LOP3_DECODE_PRELUDE,
        ) as (bx, by):
            for i, j in T.Parallel(block_N, block_PackedK):
                n = by * block_N + i
                pk = bx * block_PackedK + j
                if n < N and pk < PackedK:
                    T.call_extern(
                        "handle",
                        "bitblas_decode_int4_minus_8_pair_lop3",
                        T.address_of(Packed[n, pk]),
                        T.address_of(Decoded[n, pk * 2]),
                        T.address_of(Decoded[n, pk * 2 + 1]),
                    )

        return Decoded

    return _kernel


_decode_uint4_kernel = None
_decode_int4_minus_8_kernel = None


def decode_uint4_to_fp16(packed: torch.Tensor) -> torch.Tensor:
    """Decode packed uint4 values to a ``torch.float16`` CUDA tensor."""
    _validate_packed_2d(packed, dtype=torch.uint8, name="decode_uint4_to_fp16 input")

    global _decode_uint4_kernel
    if _decode_uint4_kernel is None:
        _decode_uint4_kernel = _build_decode_uint4_kernel()
    return _decode_uint4_kernel(packed)


def decode_int4_minus_8_to_fp16(packed: torch.Tensor) -> torch.Tensor:
    """Decode BitBLAS int4 storage as ``uint4 - 8`` into ``torch.float16``."""
    _validate_packed_2d(
        packed,
        dtype=torch.int8,
        name="decode_int4_minus_8_to_fp16 input",
    )

    global _decode_int4_minus_8_kernel
    if _decode_int4_minus_8_kernel is None:
        _decode_int4_minus_8_kernel = _build_decode_int4_minus_8_kernel()
    return _decode_int4_minus_8_kernel(packed)
