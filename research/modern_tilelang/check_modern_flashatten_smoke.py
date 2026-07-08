import traceback

import torch
import tilelang
import bitblas


def _print_kernel_info(op) -> None:
    kernel = getattr(getattr(op, "compiled_kernel", None), "_kernel", None)
    print("compiled_kernel:", type(getattr(op, "compiled_kernel", None)))
    if kernel is None:
        return
    print("out_idx:", getattr(kernel, "out_idx", None))
    for i, param in enumerate(getattr(kernel, "params", []) or []):
        print(
            f"  param[{i}] dtype={getattr(param, 'dtype', None)} "
            f"shape={getattr(param, 'shape', None)}"
        )


def run_case(batch: int, heads: int, seq_len: int, dim: int, layout: str, is_causal: bool) -> None:
    print(
        f"CASE batch={batch} heads={heads} seq_len={seq_len} dim={dim} "
        f"layout={layout} causal={is_causal}"
    )
    cfg = bitblas.FlashAttenConfig(
        batch=batch,
        heads=heads,
        seq_len=seq_len,
        dim=dim,
        Q_dtype="float16",
        K_dtype="float16",
        V_dtype="float16",
        Accu_dtype="float32",
        Out_dtype="float16",
        layout=layout,
        is_causal=is_causal,
    )
    op = bitblas.FlashAtten(
        config=cfg,
        target="cuda",
        backend="tl_modern",
        enable_tuning=False,
    )
    print("CONSTRUCT PASS")
    _print_kernel_info(op)

    Q = torch.randn((batch, seq_len, heads, dim), device="cuda", dtype=torch.float16)
    if layout == "ntn":
        K = torch.randn((batch, dim, heads, seq_len), device="cuda", dtype=torch.float16)
    else:
        K = torch.randn((batch, seq_len, heads, dim), device="cuda", dtype=torch.float16)
    V = torch.randn((batch, seq_len, heads, dim), device="cuda", dtype=torch.float16)

    out = op(Q, K, V)
    torch.cuda.synchronize()
    finite = torch.isfinite(out).all().item()
    print(f"CALL PASS shape={tuple(out.shape)} dtype={out.dtype} finite={finite}")
    if tuple(out.shape) != (batch, seq_len, heads, dim):
        raise AssertionError(f"unexpected output shape: {tuple(out.shape)}")
    if out.dtype is not torch.float16:
        raise AssertionError(f"unexpected output dtype: {out.dtype}")
    if not finite:
        raise AssertionError("FlashAtten output contains non-finite values")


def main() -> None:
    torch.manual_seed(0)
    print("BitBLAS:", bitblas.__version__)
    print("TileLang:", tilelang.__version__)
    print("operator: FlashAtten")
    print("backend: tl_modern")

    cases = [
        (1, 4, 128, 64, "nnn", False),
        (1, 4, 128, 64, "nnn", True),
        (1, 4, 128, 64, "ntn", False),
    ]
    for case in cases:
        print("-" * 80)
        run_case(*case)

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
