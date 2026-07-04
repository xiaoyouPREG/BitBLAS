#!/usr/bin/env python3
"""Probe one configuration through the BitBLAS TileLang codegen path."""

import argparse
import json
import platform
import statistics
import time
import traceback
from dataclasses import asdict

from research.configs import CASE_BY_NAME

RESULT_PREFIX = "BITBLAS_PROBE_RESULT="


def _tolerances(dtype):
    if dtype == "bfloat16":
        return 2e-2, 4.0
    if dtype in {"float16", "float32"}:
        return 1e-2, 1.0
    return 0.0, 0.0


def _native_inputs(case, torch):
    dtype = getattr(torch, case.A_dtype)
    if dtype.is_floating_point:
        A = torch.rand((case.M, case.K), dtype=dtype, device="cuda") - 0.5
        W = torch.rand((case.N, case.K), dtype=dtype, device="cuda") - 0.5
        reference = torch.matmul(A.float(), W.T.float()).to(getattr(torch, case.out_dtype))
    else:
        # Small signed values keep an INT8 output away from saturation for the
        # smoke shapes while still exercising negative products.
        A = torch.randint(-1, 2, (case.M, case.K), dtype=dtype, device="cuda")
        W = torch.randint(-1, 2, (case.N, case.K), dtype=dtype, device="cuda")
        # torch.matmul/addmm does not implement integer CUDA tensors.  An
        # explicit broadcasted dot product provides an independent INT32
        # reference for the small smoke shapes.
        reference = (
            A.int().unsqueeze(1) * W.int().unsqueeze(0)
        ).sum(dim=-1).to(getattr(torch, case.out_dtype))
    return A, W, reference


def _dequant_inputs(op, case, torch):
    input_dtype = getattr(torch, case.A_dtype)
    if input_dtype.is_floating_point:
        A = torch.rand((case.M, case.K), dtype=input_dtype, device="cuda") - 0.5
    else:
        A = torch.randint(-1, 2, (case.M, case.K), dtype=input_dtype, device="cuda")
    source_format, bit = op.source_format, op.bit
    scale = zeros = None

    if source_format == "int":
        # Full-range INT8 dot products can overflow FP16 for this synthetic
        # shape; a small range still validates the direct-cast decode path.
        limit = 4 if bit == 8 else 2 ** (bit - 1)
        W = torch.randint(-limit, limit, (case.N, case.K), dtype=torch.int8, device="cuda")
        dequantized = W.to(A.dtype)
    elif source_format == "uint":
        levels = 2**bit
        W = torch.randint(0, levels, (case.N, case.K), dtype=torch.int8, device="cuda")
        dequantized = W.to(A.dtype)
    elif source_format == "nf":
        levels = 2**bit
        W = torch.randint(0, levels, (case.N, case.K), dtype=torch.int8, device="cuda")
        dequantized = op.lut[W.long()].to(A.dtype)
    else:
        raise NotImplementedError(
            f"Correctness input generation is not implemented for source_format={source_format}"
        )

    group_size = case.K if case.group_size == -1 else case.group_size
    if case.with_scaling:
        scale = torch.rand(
            (case.N, case.K // group_size), dtype=A.dtype, device="cuda"
        ) + 0.25
        group_index = torch.arange(case.K, device="cuda") // group_size
        expanded_scale = scale[:, group_index]
        if case.with_zeros:
            zero_value = float(2 ** (bit - 1))
            zeros = torch.full(
                (case.N, case.K // group_size), zero_value, dtype=A.dtype, device="cuda"
            )
            expanded_zeros = zeros[:, group_index]
            if case.zeros_mode == "original":
                dequantized = (dequantized - expanded_zeros) * expanded_scale
            elif case.zeros_mode == "rescale":
                zeros = zeros * scale
                dequantized = dequantized * expanded_scale - zeros[:, group_index]
            else:
                raise NotImplementedError(
                    "The initial probe does not yet generate packed quantized zero-points"
                )
        else:
            dequantized = dequantized * expanded_scale

    packed_weight = op.transform_weight(W)
    if input_dtype.is_floating_point:
        reference = torch.matmul(A.float(), dequantized.T.float())
    else:
        reference = (
            A.int().unsqueeze(1) * dequantized.int().unsqueeze(0)
        ).sum(dim=-1)
    reference = reference.to(getattr(torch, case.out_dtype))
    return A, packed_weight, scale, zeros, reference


def check_correctness(op, case, torch):
    torch.manual_seed(0)
    if case.W_dtype == case.A_dtype:
        A, W, reference = _native_inputs(case, torch)
        transformed = op.transform_weight(W)
        call_args = (A, transformed)
        call_kwargs = {}
    else:
        A, transformed, scale, zeros, reference = _dequant_inputs(op, case, torch)
        call_args = (A, transformed)
        call_kwargs = {"scale": scale, "zeros": zeros}

    output = op(*call_args, **call_kwargs)

    torch.cuda.synchronize()
    rtol, atol = _tolerances(case.out_dtype)
    output_float = output.float()
    reference_float = reference.float()
    difference = (output_float - reference_float).abs()
    close = torch.isclose(output_float, reference_float, rtol=rtol, atol=atol)
    metrics = {
        "correctness_ok": bool(close.all().item()),
        "max_abs_error": float(difference.max().item()),
        "mean_abs_error": float(difference.mean().item()),
        "mismatch_ratio": float((~close).float().mean().item()),
        "rtol": rtol,
        "atol": atol,
    }
    return metrics, call_args, call_kwargs


def benchmark_latency(op, case, call_args, call_kwargs, torch, warmup=10, samples=100):
    """Measure individual kernel launches with CUDA events.

    Inputs, transformed weights, and output storage are reused, so this excludes
    weight transformation and allocator cost.  It includes the generated
    BitBLAS kernel and any operations enqueued by one operator invocation.
    """
    output = torch.empty(
        (case.M, case.N), dtype=getattr(torch, case.out_dtype), device="cuda"
    )
    benchmark_kwargs = dict(call_kwargs)
    benchmark_kwargs["output"] = output

    for _ in range(warmup):
        op(*call_args, **benchmark_kwargs)
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(samples)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(samples)]
    for start, end in zip(starts, ends):
        start.record()
        op(*call_args, **benchmark_kwargs)
        end.record()
    torch.cuda.synchronize()

    timings = [start.elapsed_time(end) for start, end in zip(starts, ends)]
    ordered = sorted(timings)
    p95_index = min(len(ordered) - 1, int(0.95 * len(ordered)))
    return {
        "latency_ok": True,
        "latency_mean_ms": float(statistics.fmean(timings)),
        "latency_median_ms": float(statistics.median(timings)),
        "latency_p95_ms": float(ordered[p95_index]),
        "latency_min_ms": float(ordered[0]),
        "latency_max_ms": float(ordered[-1]),
        "latency_warmup": warmup,
        "latency_samples": samples,
    }


def probe(case_name):
    case = CASE_BY_NAME[case_name]
    result = {
        "case": case.name,
        "config": asdict(case),
        "config_ok": False,
        "scheduler_ok": False,
        "codegen_ok": False,
        "correctness_ok": False,
        "correctness_error_type": None,
        "correctness_error": None,
        "latency_ok": False,
        "latency_error_type": None,
        "latency_error": None,
        "scheduler": None,
        "source_chars": 0,
        "elapsed_s": None,
        "error_type": None,
        "error": None,
        "traceback": None,
        "environment": {"python": platform.python_version()},
    }
    started = time.perf_counter()
    op = None
    try:
        import bitblas
        import torch
        from bitblas import Matmul, MatmulConfig

        result["environment"].update({
            "bitblas": bitblas.__version__,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "compute_capability": list(torch.cuda.get_device_capability(0))
            if torch.cuda.is_available() else None,
        })
        config = MatmulConfig(**case.as_matmul_kwargs())
        result["config_ok"] = True

        # Construction performs scheduler selection, default lowering and CUDA
        # compilation. Tuning is disabled to probe capability, not search quality.
        op = Matmul(config=config, enable_tuning=False, backend="tl")
        result["scheduler"] = type(op.scheduler).__name__ if op.scheduler else None
        result["scheduler_ok"] = op.scheduler is not None
        source = op.get_source()
        result["source_chars"] = len(source) if source else 0
        result["codegen_ok"] = bool(source)

        if not result["codegen_ok"]:
            result["error_type"] = "CodegenFailure"
            result["error"] = "Runtime module or generated source is unavailable"
        else:
            try:
                correctness, call_args, call_kwargs = check_correctness(op, case, torch)
                result.update(correctness)
                if not result["correctness_ok"]:
                    result["correctness_error_type"] = "OutputMismatch"
                    result["correctness_error"] = (
                        f"max_abs_error={result['max_abs_error']}, "
                        f"mismatch_ratio={result['mismatch_ratio']}"
                    )
                else:
                    try:
                        result.update(
                            benchmark_latency(op, case, call_args, call_kwargs, torch)
                        )
                    except Exception as exc:
                        result["latency_error_type"] = type(exc).__name__
                        result["latency_error"] = str(exc)
            except Exception as exc:
                result["correctness_error_type"] = type(exc).__name__
                result["correctness_error"] = str(exc)
    except Exception as exc:
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()
    finally:
        result["elapsed_s"] = round(time.perf_counter() - started, 6)
        if op is not None:
            try:
                op.cleanup()
            except (AttributeError, NotImplementedError):
                pass
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=sorted(CASE_BY_NAME), required=True)
    args = parser.parse_args()
    result = probe(args.case)
    print(RESULT_PREFIX + json.dumps(result, sort_keys=True), flush=True)
    return 0 if (
        result["codegen_ok"] and result["correctness_ok"] and result["latency_ok"]
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
