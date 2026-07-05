"""Minimal port of MatmulBlockScheduler.apply_config to modern TileLang.

The kernel body intentionally keeps the legacy BitBLAS PrimFunc/Buffer style.
Only the TileLang import and compilation/runtime entry point are modernized.
"""

import torch
import tilelang
import tilelang.language as T


M, N, K = 128, 256, 256
BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32
THREADS = 128
NUM_STAGES = 2


@T.prim_func
def main(
    A: T.Buffer((M, K), "float16"),
    B: T.Buffer((N, K), "float16"),
    C: T.Buffer((M, N), "float16"),
):
    with T.Kernel(T.ceildiv(N, BLOCK_N), T.ceildiv(M, BLOCK_M), threads=THREADS) as (
        bx,
        by,
    ):
        A_shared = T.alloc_shared((BLOCK_M, BLOCK_K), "float16")
        B_shared = T.alloc_shared((BLOCK_N, BLOCK_K), "float16")
        C_local = T.alloc_fragment((BLOCK_M, BLOCK_N), "float32")

        T.use_swizzle(10, enable=False)
        T.clear(C_local)
        for k in T.Pipelined(T.ceildiv(K, BLOCK_K), num_stages=NUM_STAGES):
            T.copy(A[by * BLOCK_M, k * BLOCK_K], A_shared)
            T.copy(B[bx * BLOCK_N, k * BLOCK_K], B_shared)
            T.gemm(A_shared, B_shared, C_local, False, True)

        T.copy(C_local, C[by * BLOCK_M, bx * BLOCK_N])


def run():
    torch.manual_seed(0)
    a = torch.randn((M, K), device="cuda", dtype=torch.float16)
    b = torch.randn((N, K), device="cuda", dtype=torch.float16)
    expected = a @ b.T

    kernel = tilelang.compile(main, out_idx=[2], target="cuda")
    actual = kernel(a, b)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

    print("tilelang:", tilelang.__version__)
    print("max_abs_error:", (actual - expected).abs().max().item())
    print("kernel_source_chars:", len(kernel.get_kernel_source()))
    print("RESULT: PASS")


if __name__ == "__main__":
    run()
