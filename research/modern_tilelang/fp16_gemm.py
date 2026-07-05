import torch
import tilelang
import tilelang.language as T


@tilelang.jit(target="cuda")
def matmul(
    A,
    B,
    block_M: int = 64,
    block_N: int = 64,
    block_K: int = 32,
    dtype: T.dtype = T.float16,
    accum_dtype: T.dtype = T.float32,
):
    M, N, K = T.const("M, N, K")
    A: T.Tensor[[M, K], dtype]
    B: T.Tensor[[K, N], dtype]
    C = T.empty([M, N], dtype)

    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
        A_shared = T.alloc_shared((block_M, block_K), dtype)
        B_shared = T.alloc_shared((block_K, block_N), dtype)
        C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
        T.clear(C_local)

        for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
            T.copy(A[by * block_M, ko * block_K], A_shared)
            T.copy(B[ko * block_K, bx * block_N], B_shared)
            T.gemm(A_shared, B_shared, C_local)

        T.copy(C_local, C[by * block_M, bx * block_N])

    return C


def main():
    torch.manual_seed(0)
    M, N, K = 128, 256, 256
    a = torch.randn((M, K), device="cuda", dtype=torch.float16)
    b = torch.randn((K, N), device="cuda", dtype=torch.float16)
    expected = a @ b
    actual = matmul(a, b)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

    kernel = matmul.compile(a, b)
    print("tilelang:", tilelang.__version__)
    print("torch:", torch.__version__)
    print("gpu:", torch.cuda.get_device_name(0))
    print("capability:", torch.cuda.get_device_capability(0))
    print("max_abs_error:", (actual - expected).abs().max().item())
    print("kernel_source_chars:", len(kernel.get_kernel_source()))
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
