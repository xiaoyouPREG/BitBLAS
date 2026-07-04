#!/usr/bin/env python3
"""Run TileLang capability probes in isolated subprocesses."""

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from research.configs import CASES
from research.probe_tilelang import RESULT_PREFIX

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT / "research" / "results"


def select_cases(patterns):
    if not patterns:
        return CASES
    selected = [case for case in CASES if any(pattern in case.name for pattern in patterns)]
    if not selected:
        raise ValueError(f"No cases matched: {patterns}")
    return selected


def parse_result(stdout):
    for line in reversed(stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])
    raise ValueError("Probe output did not contain a result marker")


def run_case(case_name, timeout):
    command = [sys.executable, "-m", "research.probe_tilelang", "--case", case_name]
    try:
        completed = subprocess.run(
            command, cwd=ROOT, env=os.environ.copy(), capture_output=True,
            text=True, timeout=timeout, check=False,
        )
        try:
            result = parse_result(completed.stdout)
        except ValueError as exc:
            result = {
                "case": case_name, "config_ok": False, "scheduler_ok": False,
                "codegen_ok": False, "correctness_ok": False, "latency_ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc), "elapsed_s": None,
            }
        result["process_returncode"] = completed.returncode
        result["stderr_tail"] = completed.stderr[-4000:]
        return result
    except subprocess.TimeoutExpired as exc:
        return {
            "case": case_name, "config_ok": False, "scheduler_ok": False,
            "codegen_ok": False, "correctness_ok": False, "latency_ok": False,
            "error_type": "TimeoutExpired",
            "error": f"Probe exceeded {timeout}s", "elapsed_s": timeout,
            "process_returncode": None,
            "stderr_tail": (exc.stderr or "")[-4000:] if isinstance(exc.stderr, str) else "",
        }


def csv_row(result):
    config = result.get("config", {})
    environment = result.get("environment", {})
    return {
        "case": result.get("case"), "M": config.get("M"), "N": config.get("N"),
        "K": config.get("K"), "A_dtype": config.get("A_dtype"),
        "W_dtype": config.get("W_dtype"), "accum_dtype": config.get("accum_dtype"),
        "out_dtype": config.get("out_dtype"), "config_ok": result.get("config_ok"),
        "scheduler_ok": result.get("scheduler_ok"), "codegen_ok": result.get("codegen_ok"),
        "correctness_ok": result.get("correctness_ok"),
        "latency_ok": result.get("latency_ok"),
        "scheduler": result.get("scheduler"), "source_chars": result.get("source_chars"),
        "elapsed_s": result.get("elapsed_s"), "gpu": environment.get("gpu"),
        "compute_capability": environment.get("compute_capability"),
        "max_abs_error": result.get("max_abs_error"),
        "mean_abs_error": result.get("mean_abs_error"),
        "mismatch_ratio": result.get("mismatch_ratio"),
        "rtol": result.get("rtol"), "atol": result.get("atol"),
        "latency_mean_ms": result.get("latency_mean_ms"),
        "latency_median_ms": result.get("latency_median_ms"),
        "latency_p95_ms": result.get("latency_p95_ms"),
        "latency_min_ms": result.get("latency_min_ms"),
        "latency_max_ms": result.get("latency_max_ms"),
        "latency_warmup": result.get("latency_warmup"),
        "latency_samples": result.get("latency_samples"),
        "error_type": result.get("error_type"), "error": result.get("error"),
        "correctness_error_type": result.get("correctness_error_type"),
        "correctness_error": result.get("correctness_error"),
        "latency_error_type": result.get("latency_error_type"),
        "latency_error": result.get("latency_error"),
    }


def write_results(results, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jsonl_path = output_dir / f"tilelang-capability-{stamp}.jsonl"
    csv_path = output_dir / f"tilelang-capability-{stamp}.csv"
    with jsonl_path.open("w", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, sort_keys=True) + "\n")
    rows = [csv_row(result) for result in results]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return jsonl_path, csv_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--match", action="append", default=[])
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    cases = select_cases(args.match)
    if args.list:
        print("\n".join(case.name for case in cases))
        return 0

    results = []
    for index, case in enumerate(cases, 1):
        print(f"[{index}/{len(cases)}] {case.name}", flush=True)
        result = run_case(case.name, args.timeout)
        results.append(result)
        passed_case = (
            result.get("codegen_ok")
            and result.get("correctness_ok")
            and result.get("latency_ok")
        )
        print(f"  {'PASS' if passed_case else 'FAIL'} ({result.get('elapsed_s')}s)")
    jsonl_path, csv_path = write_results(results, args.output_dir)
    codegen_passed = sum(bool(result.get("codegen_ok")) for result in results)
    passed = sum(
        bool(result.get("codegen_ok") and result.get("correctness_ok")) for result in results
    )
    latency_passed = sum(bool(result.get("latency_ok")) for result in results)
    print(f"Codegen:     {codegen_passed}/{len(results)} passed")
    print(f"Correctness: {passed}/{len(results)} passed")
    print(f"Latency:     {latency_passed}/{len(results)} measured")
    print(f"JSONL: {jsonl_path}\nCSV:   {csv_path}")
    return 0 if latency_passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
