# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
from tvm.target import Target
from typing import Literal, Union
from ..operator import Operator
from .ladder_permutate_impl import select_implementation
from dataclasses import dataclass
import torch



@dataclass(frozen=True)
class LadderPermutateConfig:
    M: int
    N: int
    datatype: Literal["int8", "e4m3_float8", "e5m2_float8"] = "float16"
    dequantize_bits: int = -1
    storage_dtype: Literal["float16", "int8", "uint8", "int32", "uint32"] = "float16"
    propagate_kind: Literal["A", "B"] = "B"  # "A" or "B"
    transpose_matrix: bool = False
    transform_kind: int = 2  # 0: none, 1: inter_warp 2: intra_warp
    target_instruction: Literal["nvidia-mma"] = (
        "nvidia-mma"  # maybe extend to "cdna-mfma" in future.
    )


class LadderPermutate(Operator):

    def __init__(
        self,
        config: LadderPermutateConfig,
        name: str = "permutate",
        target: Union[str, Target] = "llvm",  # assume to do permutation on cpu.
        enable_tuning: bool = False,
        from_database: bool = False,
    ):
        # consider to warp the arguments to MatmulConfig
        super().__init__(name, config, target)

        target = self.target
        if not self.is_modern_tilelang_backend():
            raise NotImplementedError("LadderPermutate only supports backend='tl_modern'")
        if enable_tuning:
            raise NotImplementedError("LadderPermutate tuning is disabled in tl_modern")
        from .modern_tilelang import build_ladder_permutate_kernel

        self.ir_module = None
        self.scheduled_ir_module = None
        self.compiled_kernel = build_ladder_permutate_kernel(
            datatype=self.datatype,
            storage_dtype=self.storage_dtype,
            dequantize_bits=self.dequantize_bits,
            propagate_kind=self.propagate_kind,
            transpose_matrix=self.transpose_matrix,
            transform_kind=int(self.transform_kind),
        )

    # select implementation based on the Operator config
    def _select_implementation(self):
        return select_implementation(
            M=self.M,
            N=self.N,
            datatype=self.datatype,
            dequantize_bits=self.dequantize_bits,
            storage_dtype=self.storage_dtype,
            propagate_kind=self.propagate_kind,
            transpose_matrix=self.transpose_matrix,
            transform_kind=self.transform_kind,
            target_instruction=self.target_instruction,
        )

    def _select_scheduler(self):
        return None

    def forward(self, inp, out=None):
        if out is not None:
            raise NotImplementedError("tl_modern LadderPermutate currently returns a new output tensor")
        if self.compiled_kernel is None:
            raise RuntimeError("tl_modern LadderPermutate kernel has not been compiled")
        from .modern_tilelang import _tl_dtype

        return self.compiled_kernel(inp, dtype=_tl_dtype(self.storage_dtype))

    def retrieve_output_shape(self):
        """Retrieve the output shape of the operator."""
        from .modern_tilelang import retrieve_output_shape

        shape, dtype = retrieve_output_shape(self.config)
        return shape, getattr(torch, dtype)

    @property
    def M(self):
        return self.config.M

    @property
    def N(self):
        return self.config.N

    @property
    def datatype(self):
        return self.config.datatype

    @property
    def dequantize_bits(self):
        return self.config.dequantize_bits

    @property
    def storage_dtype(self):
        return self.config.storage_dtype

    @property
    def propagate_kind(self):
        return self.config.propagate_kind

    @property
    def transpose_matrix(self):
        return self.config.transpose_matrix

    @property
    def transform_kind(self):
        return self.config.transform_kind

    @property
    def target_instruction(self):
        return self.config.target_instruction


__all__ = ["LadderPermutate", "LadderPermutateConfig"]
