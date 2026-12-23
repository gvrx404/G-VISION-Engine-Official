"""Capture and compare profiled World View runs on matching hardware."""
import argparse
import json
import math
import platform
import statistics
import subprocess
from pathlib import Path

from metrics import frame_metrics, compare_frames


def summarize(report):
    if report.get("workload") != "world_view_opaque_tonemap_v1" or not report.get("adapter"):
        raise ValueError("Missing or unknown GPU workload")
    for key in ("width", "height"):
        if type(report.get(key)) is not int or report[key] <= 0:
            raise ValueError(f"Invalid {key}")
    for key in ("frame_ms", "gpu_pass_ms"):
        if len(report.get(key, [])) != 120:
            raise ValueError(f"Expected 120 {key} samples")
    return {key: frame_metrics(report[key], 33.333) for key in ("frame_ms", "gpu_pass_ms")}


def summarize_runs(report):
    runs = report.get("runs", [{key: report[key] for key in ("frame_ms", "gpu_pass_ms")}])
    if not isinstance(runs, list) or not 1 <= len(runs) <= 10:
        raise ValueError("Invalid run count")
    summaries = []
    for run in runs:
        if not isinstance(run, dict) or set(run) != {"frame_ms", "gpu_pass_ms"}:
            raise ValueError("Invalid run samples")
        summaries.append(summarize(dict(report, **run)))
    return {field: {key: statistics.median(s[field][key] for s in summaries)
                    for key in ("p50_ms", "p95_ms", "p99_ms")}
            for field in ("frame_ms", "gpu_pass_ms")}


def compare(current, reference, ratio, tolerance_ms):
    for key in ("workload", "adapter", "width", "height", "machine", "os", "build"):
        if not current.get(key) or current.get(key) != reference.get(key):
            raise ValueError(f"Incompatible or missing {key}")
    summarize(current)
    summarize(reference)
    current_runs = current.get("runs", [current])
    reference_runs = reference.get("runs", [reference])
    if not current_runs or len(current_runs) != len(reference_runs):
        raise ValueError("Incompatible run counts")
    actual_runs = summarize_runs(current)
    baseline_runs = summarize_runs(reference)
    if len(current_runs) > 1:
        if not math.isfinite(ratio) or ratio <= 0 or not math.isfinite(tolerance_ms) or tolerance_ms < 0:
            raise ValueError("Invalid comparison limits")
        results = {}
        for field in ("frame_ms", "gpu_pass_ms"):
            actual = actual_runs[field]
            baseline = baseline_runs[field]
            limits = {key: max(baseline[key] * ratio, baseline[key] + tolerance_ms) for key in actual}
            results[field] = {"ratios": {key: actual[key] / baseline[key] for key in actual},
                              "limits_ms": limits, "pass": all(actual[key] <= limits[key] for key in actual)}
        return {"pass": all(result["pass"] for result in results.values()), "metrics": results}
    results = {}
    for field in ("frame_ms", "gpu_pass_ms"):
        def as_frames(report):
            return dict(report, frame_ms=report[field], hitch_ms=33.333)
        results[field] = compare_frames(as_frames(current), as_frames(reference), ratio, tolerance_ms)
    return {"pass": all(result["pass"] for result in results.values()), "metrics": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machine", required=True, help="Stable hardware and power configuration identifier")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--runs", type=int, default=1, help="Independent runs, 1 to 10")
    parser.add_argument("--max-ratio", type=float, default=1.1)
    parser.add_argument("--tolerance-ms", type=float, default=0.2)
    args = parser.parse_args()
    if not 1 <= args.runs <= 10 or not args.machine.strip() or not math.isfinite(args.max_ratio) or args.max_ratio <= 0 or not math.isfinite(args.tolerance_ms) or args.tolerance_ms < 0:
        parser.error("invalid machine or comparison limits")
    root = Path(__file__).resolve().parents[2]
    command = ["cargo", "run", "--locked", "--release", "-q", "-p", "gv-render-wgpu", "--features",
               "world-vegetation", "--example", "world_view", "--", "--gpu-json"]
    runs = []
    report = None
    for _ in range(args.runs):
        process = subprocess.run(command, cwd=root, capture_output=True, text=True)
        if process.returncode:
            raise SystemExit(process.stderr or f"Benchmark exited with {process.returncode}")
        sample = json.loads(process.stdout)
        summarize(sample)
        if report is None:
            report = sample
        elif any(sample[key] != report[key] for key in ("workload", "adapter", "width", "height")):
            raise SystemExit("Hardware or workload changed between runs")
        runs.append({key: sample[key] for key in ("frame_ms", "gpu_pass_ms")})
    if args.runs > 1:
        report["runs"] = runs
    report.update(machine=args.machine, os=f"{platform.system()} {platform.release()}", build="release")
    report["summary"] = summarize(report)
    if args.runs > 1:
        report["median_run_summary"] = summarize_runs(report)
    if args.reference:
        report["comparison"] = compare(report, json.loads(args.reference.read_text(encoding="utf-8")),
                                       args.max_ratio, args.tolerance_ms)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report.get("median_run_summary", report["summary"])))
    if args.reference and not report["comparison"]["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
