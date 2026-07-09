import traceback

import torch
import tilelang
import tilelang.language as T


LOP3_OR_PRELUDE = r'''
extern "C" __device__ __forceinline__ void bitblas_lop3_or_i32(
    const int* a,
    const int* b,
    const int* c,
    int* out
) {
    int res;
    asm volatile(
        "lop3.b32 %0, %1, %2, %3, %4;\n"
        : "=r"(res)
        : "r"(*a), "r"(*b), "r"(*c), "n"(0xea)
    );
    *out = res;
}
'''


def _build_lop3_probe_kernel():
    @tilelang.jit(target="cuda")
    def _kernel(A, B, C, block_N: int = 128):
        N = T.const("N")
        A: T.Tensor[[N], T.int32]
        B: T.Tensor[[N], T.int32]
        C: T.Tensor[[N], T.int32]
        Out = T.empty([N], T.int32)

        with T.Kernel(T.ceildiv(N, block_N), threads=128, prelude=LOP3_OR_PRELUDE) as bx:
            for i in T.Parallel(block_N):
                idx = bx * block_N + i
                if idx < N:
                    T.call_extern(
                        "handle",
                        "bitblas_lop3_or_i32",
                        T.address_of(A[idx]),
                        T.address_of(B[idx]),
                        T.address_of(C[idx]),
                        T.address_of(Out[idx]),
                    )

        return Out

    return _kernel


def run_case(N: int) -> None:
    kernel = _build_lop3_probe_kernel()
    A = torch.randint(0, 1 << 20, (N,), device="cuda", dtype=torch.int32)
    B = torch.randint(0, 1 << 20, (N,), device="cuda", dtype=torch.int32)
    C = torch.randint(0, 1 << 20, (N,), device="cuda", dtype=torch.int32)

    actual = kernel(A, B, C)
    torch.cuda.synchronize()
    expected = (A & B) | C

    if actual.shape != expected.shape:
        raise AssertionError(f"shape mismatch: {tuple(actual.shape)} != {tuple(expected.shape)}")
    if actual.dtype != expected.dtype:
        raise AssertionError(f"dtype mismatch: {actual.dtype} != {expected.dtype}")
    if not torch.equal(actual, expected):
        diff = (actual.to(torch.int64) - expected.to(torch.int64)).abs().max().item()
        raise AssertionError(f"lop3 result mismatch max_abs_diff={diff}")

    print(f"PASS lop3_ptx_probe N={N} shape={tuple(actual.shape)} dtype={actual.dtype}")


def main() -> None:
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for modern TileLang LOP3 PTX probe")

    print("TileLang:", tilelang.__version__)
    for N in [1, 7, 128, 1024]:
        run_case(N)
    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
