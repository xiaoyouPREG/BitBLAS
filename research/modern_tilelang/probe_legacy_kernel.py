import importlib.util
from pathlib import Path

import tilelang


def main():
    source = Path(
        "/workspace/BitBLAS/bitblas/ops/general_matmul/tilelang/dense/"
        "matmul_tensorcore.py"
    )
    text = source.read_text(encoding="utf-8")
    print("tilelang:", tilelang.__version__)
    print("legacy_kernel:", source)
    print("uses_legacy_language_import:", "import tvm.tl.language as T" in text)
    print("modern_language_available:", importlib.util.find_spec("tilelang.language") is not None)
    print("legacy_tvm_available:", importlib.util.find_spec("tvm") is not None)
    print("uses_prim_func:", "@T.prim_func" in text)
    print("uses_kernel:", "T.Kernel" in text)
    print("uses_gemm:", "T.gemm" in text)


if __name__ == "__main__":
    main()
