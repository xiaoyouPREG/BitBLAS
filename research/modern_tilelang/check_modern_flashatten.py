import math
import traceback

import torch
import tilelang
import bitblas


def _reference_flash_attention(Q, K, V, layout: str, is_causal: bool):
    # Q/V: [B, S, H, D]
    # K nnn: [B, S, H, D]
    # K ntn: [B, D, H, S]
    if layout == "ntn":
        K_ref = K.permute(0, 3, 2, 1).contiguous()
    else:
        K_ref = K

    Qf = Q.float().permute(0, 2, 1, 3)  # [B, H, S, D]
    Kf = K_ref.float().permute(0, 2, 1, 3)  # [B, H, S, D]
    Vf = V.float().permute(0, 2, 1, 3)  # [B, H, S, D]

    dim = Q.shape[-1]
    scores = torch.matmul(Qf, Kf.transpose(-1, -2)) / math.sqrt(dim)

    if is_causal:
        seq_len = Q.shape[1]
        mask = torch.triu(
            torch.ones((seq_len, seq_len), device=Q.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(mask, float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, Vf)
    return out.permute(0, 2, 1, 3).contiguous().to(torch.float16)


def run_case(
    batch: int,
    heads: int,
    seq_len: int,
    dim: int,
    layout: str,
    is_causal: bool,
    tolerance: float = 1.0,
) -> None:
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

    Q = torch.randn((batch, seq_len, heads, dim), device="cuda", dtype=torch.float16)
    if layout == "ntn":
        K = torch.randn((batch, dim, heads, seq_len), device="cuda", dtype=torch.float16)
    else:
        K = torch.randn((batch, seq_len, heads, dim), device="cuda", dtype=torch.float16)
    V = torch.randn((batch, seq_len, heads, dim), device="cuda", dtype=torch.float16)

    out = op(Q, K, V)
    torch.cuda.synchronize()

    ref = _reference_flash_attention(Q, K, V, layout=layout, is_causal=is_causal)
    max_abs_error = (out - ref).abs().max().item()
    mean_abs_error = (out - ref).abs().mean().item()
    print(
        f"PASS_CHECK layout={layout} causal={is_causal} "
        f"batch={batch} heads={heads} seq_len={seq_len} dim={dim} "
        f"max_abs_error={max_abs_error} mean_abs_error={mean_abs_error}"
    )
    if max_abs_error > tolerance:
        raise AssertionError(
            f"FlashAtten layout={layout} causal={is_causal}: "
            f"max_abs_error={max_abs_error} exceeds tolerance={tolerance}"
        )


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
        run_case(*case, tolerance=1e-2)

    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        print("RESULT: FAILURE")
        traceback.print_exc()
        raise
