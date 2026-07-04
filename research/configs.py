"""Canonical capability-probe configurations."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ProbeCase:
    name: str
    M: int
    N: int
    K: int
    A_dtype: str
    W_dtype: str
    accum_dtype: str
    out_dtype: str
    layout: str = "nt"
    with_bias: bool = False
    group_size: int = -1
    with_scaling: bool = False
    with_zeros: bool = False
    zeros_mode: str = "original"
    fast_decoding: Optional[bool] = None

    def as_matmul_kwargs(self) -> Dict[str, Any]:
        values = asdict(self)
        values.pop("name")
        return values


# Small shapes keep the initial smoke matrix affordable while exercising both
# GEMV and GEMM dispatch paths.
CASES: List[ProbeCase] = [
    ProbeCase("fp16_fp16_m1", 1, 256, 256, "float16", "float16", "float16", "float16"),
    ProbeCase("fp16_fp16_m128", 128, 256, 256, "float16", "float16", "float16", "float16"),
    ProbeCase("int8_int8_m1", 1, 256, 256, "int8", "int8", "int32", "int8"),
    ProbeCase("int8_int8_m128", 128, 256, 256, "int8", "int8", "int32", "int8"),
    ProbeCase("fp16_int4_m1", 1, 256, 256, "float16", "int4", "float16", "float16"),
    ProbeCase("fp16_int4_m128", 128, 256, 256, "float16", "int4", "float16", "float16"),
    ProbeCase("fp16_int8_m1", 1, 256, 256, "float16", "int8", "float16", "float16"),
    ProbeCase("fp16_int8_m128", 128, 256, 256, "float16", "int8", "float16", "float16"),
    ProbeCase("fp16_int2_m1", 1, 256, 256, "float16", "int2", "float16", "float16"),
    ProbeCase("fp16_int2_m128", 128, 256, 256, "float16", "int2", "float16", "float16"),
    ProbeCase("fp16_nf4_m1", 1, 256, 256, "float16", "nf4", "float16", "float16", fast_decoding=False),
    ProbeCase("bf16_int4_m1", 1, 256, 256, "bfloat16", "int4", "float32", "float16", fast_decoding=False),
    ProbeCase("bf16_int4_m128", 128, 256, 256, "bfloat16", "int4", "float32", "float16", fast_decoding=False),
    ProbeCase("bf16_uint4_m1", 1, 256, 256, "bfloat16", "uint4", "float32", "float16", fast_decoding=False),
    ProbeCase("int8_int4_m1", 1, 256, 256, "int8", "int4", "int32", "int8", fast_decoding=False),
    ProbeCase(
        "fp16_uint4_scale_zero_m1", 1, 256, 256, "float16", "uint4", "float16", "float16",
        group_size=32, with_scaling=True, with_zeros=True,
    ),
]

CASE_BY_NAME = {case.name: case for case in CASES}
if len(CASE_BY_NAME) != len(CASES):
    raise ValueError("Probe case names must be unique")
