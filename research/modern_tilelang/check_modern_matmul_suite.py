"""Run the current modern TileLang BitBLAS validation suite.

Run inside the modern TileLang environment, for example:

    unset TVM_HOME
    export PYTHONPATH=
    export LD_LIBRARY_PATH=/usr/local/cuda/lib64
    cd /tmp
    /workspace/experiments/modern-tilelang/venv/bin/python \
        /workspace/BitBLAS/research/modern_tilelang/check_modern_matmul_suite.py

This suite intentionally launches each check in a fresh Python process. TileLang
JIT compilation and CUDA runtime state are easier to reason about when each
scenario is isolated.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent

# Keep this list ordered from basic functionality to integrated paths.
GREEN = "\033[32m"
RED = "\033[31m"
RESET = "\033[0m"


def green(text: str) -> str:
    return f"{GREEN}{text}{RESET}"


def red(text: str) -> str:
    return f"{RED}{text}{RESET}"


CHECKS = [
    "check_quant_packing.py",
    "check_modern_matmul_fp16.py",
    "check_modern_matmul_int4.py",
    "check_modern_matmul_int4_scaling.py",
    "check_modern_matmul_uint4_zeros.py",
    "check_modern_matmul_uint4_group.py",
    "check_modern_matmul_bias.py",
    "check_modern_matmul_layout_nn.py",
    "check_modern_matmul_layout_nn_dequant_blocker.py",
    "check_modern_matmul_batched.py",
    "check_modern_matmul_output_param.py",
    "check_modern_matmul_argument_errors.py",
    "check_modern_matmul_argument_validation.py",
    "check_modern_matmul_required_quant_params.py",
    "check_modern_batch_matmul_smoke.py",
    "check_modern_quant_compress.py",
    "check_modern_quant_compress_matmul.py",
    "check_modern_transform_weight.py",
    "check_modern_lop3_decode.py",
    "check_modern_lop3_ptx_probe.py",
    "check_modern_matmul_fast_decoding.py",
    "check_modern_weight_transform_fast_decoding.py",
    "check_modern_input_transform_smoke.py",
    "check_modern_unsupported_options.py",
    "check_modern_gemv_dequant_fast_decoding_smoke.py",
    "check_modern_matmul_splitk_smoke.py",
    "check_modern_matmul_splitk.py",
    "check_modern_flashatten_smoke.py",
    "check_modern_flashatten.py",
    "check_modern_flashatten_argument_errors.py",
    "check_modern_matmul_fast_decoding_smoke.py",
]


def run_check(script_name: str) -> int:
    script_path = SCRIPT_DIR / script_name
    print("=" * 80, flush=True)
    print(f"RUN {script_name}", flush=True)
    print("=" * 80, flush=True)

    completed = subprocess.run([sys.executable, str(script_path)], check=False)
    if completed.returncode == 0:
        print(green(f"PASS {script_name}"), flush=True)
    else:
        print(red(f"FAIL {script_name} exit_code={completed.returncode}"), flush=True)
    return completed.returncode


def main() -> None:
    failures: list[tuple[str, int]] = []

    print("Modern TileLang BitBLAS suite", flush=True)
    print(f"python: {sys.executable}", flush=True)
    print(f"script_dir: {SCRIPT_DIR}", flush=True)
    print(f"checks: {len(CHECKS)}", flush=True)

    for script_name in CHECKS:
        code = run_check(script_name)
        if code != 0:
            failures.append((script_name, code))

    print("=" * 80, flush=True)
    if failures:
        print(red("RESULT: FAILURE"), flush=True)
        for script_name, code in failures:
            print(red(f"  {script_name}: exit_code={code}"), flush=True)
        raise SystemExit(1)

    print(green("RESULT: PASS"), flush=True)


if __name__ == "__main__":
    main()
