"""Correctness smoke test for BitBLAS Matmul on the modern TileLang backend.

Run inside the modern TileLang environment, for example:

    unset TVM_HOME
    export PYTHONPATH=
    export LD_LIBRARY_PATH=/usr/local/cuda/lib64
    cd /tmp
    /workspace/experiments/modern-tilelang/venv/bin/python \
        /workspace/BitBLAS/research/modern_tilelang/check_modern_matmul_fp16.py
"""

from __future__ import annotations

import torch
import tilelang

import bitblas
from bitblas.base.operator_common import TransformKind


CASES = [
    # M, N, K, layout
    (128, 256, 256, "nt"),
    (64, 64, 128, "nt"),
    (256, 128, 256, "nt"),
]

RTOL = 1e-2
ATOL = 1e-2


def make_config(m: int, n: int, k: int, layout: str) -> bitblas.MatmulConfig:
    return bitblas.MatmulConfig(
        M=m,
        N=n,
        K=k,
        A_dtype="float16",
        W_dtype="float16",
        out_dtype="float16",
        accum_dtype="float32",
        layout=layout,
        with_bias=False,
        propagate_a=TransformKind.NonTransform,
        propagate_b=TransformKind.NonTransform,
        fast_decoding=False,
    )


def reference_matmul(a: torch.Tensor, w: torch.Tensor, layout: str) -> torch.Tensor:
    if layout == "nt":
        return a @ w.T
    raise NotImplementedError(f"Unsupported layout in this smoke test: {layout}")


def run_case(m: int, n: int, k: int, layout: str) -> float:
    cfg = make_config(m, n, k, layout)
    op = bitblas.Matmul(
        config=cfg,
        target="cuda",
        backend="tl_modern",
        enable_tuning=False,
    )

    a = torch.randn((m, k), device="cuda", dtype=torch.float16)
    if layout == "nt":
        w = torch.randn((n, k), device="cuda", dtype=torch.float16)
    else:
        raise NotImplementedError(f"Unsupported layout in this smoke test: {layout}")

    actual = op(a, w)
    torch.cuda.synchronize()

    expected = reference_matmul(a, w, layout)
    torch.testing.assert_close(actual, expected, rtol=RTOL, atol=ATOL)
    return (actual - expected).abs().max().item()


def main() -> None:
    torch.manual_seed(0)

    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("backend: tl_modern")

    for m, n, k, layout in CASES:
        max_abs_error = run_case(m, n, k, layout)
        print(
            f"PASS M={m} N={n} K={k} layout={layout} "
            f"max_abs_error={max_abs_error}"
        )

    print("RESULT: PASS")


if __name__ == "__main__":
    main()
