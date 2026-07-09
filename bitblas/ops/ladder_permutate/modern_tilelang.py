# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Modern TileLang kernels for LadderPermutate.

This path is intentionally implemented as a direct TileLang JIT kernel instead
of lowering the historical TE implementation.  The TE PrimFunc contains
non-opaque blocks that are not accepted by the standalone TileLang lowering
pipeline.
"""

from __future__ import annotations

from functools import lru_cache


def _tile_shape(datatype: str) -> tuple[int, int]:
    if datatype in {"int8", "e4m3_float8", "e5m2_float8"}:
        return 16, 32
    return 16, 16


def _tl_dtype(dtype: str):
    import tilelang.language as T

    mapping = {
        "float16": T.float16,
        "bfloat16": T.bfloat16,
        "float32": T.float32,
        "int8": T.int8,
        "uint8": T.uint8,
        "int32": T.int32,
        "uint32": T.uint32,
    }
    if dtype not in mapping:
        raise NotImplementedError(f"Unsupported LadderPermutate dtype for tl_modern: {dtype}")
    return mapping[dtype]


@lru_cache(maxsize=None)
def build_ladder_permutate_kernel(
    *,
    datatype: str,
    storage_dtype: str,
    dequantize_bits: int,
    propagate_kind: str,
    transpose_matrix: bool,
    transform_kind: int,
):
    if propagate_kind != "B":
        raise NotImplementedError("tl_modern LadderPermutate currently supports propagate_kind='B'")
    if not transpose_matrix:
        raise NotImplementedError("tl_modern LadderPermutate currently requires transpose_matrix=True")
    if transform_kind < 1:
        raise NotImplementedError("tl_modern LadderPermutate requires transform_kind >= 1")
    if transform_kind > 3:
        raise NotImplementedError("tl_modern LadderPermutate only supports transform_kind <= LDMatrix")

    import tilelang
    import tilelang.language as T

    l, base_r = _tile_shape(datatype)
    target_bits = 8 if datatype in {"int8", "e4m3_float8", "e5m2_float8"} else 16
    storage_bits = 8 if storage_dtype in {"int8", "uint8"} else 16
    scaling_factor = 1
    if 0 < dequantize_bits < target_bits:
        scaling_factor = (target_bits // dequantize_bits) * storage_bits // target_bits
    r = base_r // scaling_factor
    @tilelang.jit(target="cuda")
    def _kernel(inp, block_items: int = 256, dtype: T.dtype = T.float16):
        M, N = T.const("M, N")
        inp: T.Tensor[[M, N], dtype]
        out = T.empty([M // l, N // r, l, r], dtype)
        total = (M // l) * (N // r) * l * r

        with T.Kernel(T.ceildiv(total, block_items), threads=128) as bx:
            for tx in T.Parallel(block_items):
                linear = bx * block_items + tx
                if linear < total:
                    jj = linear % r
                    tmp0 = linear // r
                    ii = tmp0 % l
                    tmp1 = tmp0 // l
                    tile_j = tmp1 % (N // r)
                    tile_i = tmp1 // (N // r)

                    if transform_kind >= 3:
                        if r == 8:
                            map_i = (ii // 4) + 4 * (jj % 4)
                            map_j = (ii % 4) * 2 + (jj // 4)
                            src_i = (map_i // 8) * 8 + (map_i % 4) * 2 + (map_j // 4)
                            src_j = ((map_i % 8) // 4) * 4 + (map_j % 4)
                            out[tile_i, tile_j, ii, jj] = inp[tile_i * l + src_i, tile_j * r + src_j]
                        elif r == 16:
                            map_i = (ii // 4) + 4 * ((jj % 8) // 2)
                            map_j = (ii % 4) * 4 + (jj // 8) * 2 + (jj % 2)
                            src_i = (map_i // 8) * 8 + (map_i % 4) * 2 + (map_j // 8)
                            src_j = ((map_i % 8) // 4) * 8 + (map_j % 8)
                            out[tile_i, tile_j, ii, jj] = inp[tile_i * l + src_i, tile_j * r + src_j]
                        else:
                            map_i = (ii // 4) + 4 * ((jj % 16) // 4)
                            map_j = (ii % 4) * 8 + (jj // 16) * 4 + (jj % 4)
                            src_i = (map_i // 8) * 8 + (map_i % 4) * 2 + (map_j // 16)
                            src_j = ((map_i % 8) // 4) * 16 + (map_j % 16)
                            out[tile_i, tile_j, ii, jj] = inp[tile_i * l + src_i, tile_j * r + src_j]
                    elif transform_kind >= 2:
                        if r == 8:
                            src_i = (ii // 8) * 8 + (ii % 4) * 2 + (jj // 4)
                            src_j = ((ii % 8) // 4) * 4 + (jj % 4)
                            out[tile_i, tile_j, ii, jj] = inp[tile_i * l + src_i, tile_j * r + src_j]
                        elif r == 16:
                            src_i = (ii // 8) * 8 + (ii % 4) * 2 + (jj // 8)
                            src_j = ((ii % 8) // 4) * 8 + (jj % 8)
                            out[tile_i, tile_j, ii, jj] = inp[tile_i * l + src_i, tile_j * r + src_j]
                        else:
                            src_i = (ii // 8) * 8 + (ii % 4) * 2 + (jj // 16)
                            src_j = ((ii % 8) // 4) * 16 + (jj % 16)
                            out[tile_i, tile_j, ii, jj] = inp[tile_i * l + src_i, tile_j * r + src_j]
                    else:
                        out[tile_i, tile_j, ii, jj] = inp[tile_i * l + ii, tile_j * r + jj]

        return out

    return _kernel


def retrieve_output_shape(config) -> tuple[list[int], str]:
    l, base_r = _tile_shape(config.datatype)
    target_bits = 8 if config.datatype in {"int8", "e4m3_float8", "e5m2_float8"} else 16
    storage_bits = 8 if config.storage_dtype in {"int8", "uint8"} else 16
    scaling_factor = 1
    if 0 < config.dequantize_bits < target_bits:
        scaling_factor = (target_bits // config.dequantize_bits) * storage_bits // target_bits
    r = base_r // scaling_factor
    return [config.M // l, (config.N // scaling_factor) // r, l, r], config.storage_dtype
