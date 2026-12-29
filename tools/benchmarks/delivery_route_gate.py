"""Compare the native 1080p delivery route against a matching GPU baseline."""
import argparse
import json
import math
from pathlib import Path
import sys

METRICS = ("fixed_tick", "cpu_submit", "gpu_pass")
MEMORY = (
    "peak_working_set_bytes",
    "peak_sampled_private_bytes",
    "renderer_tracked_gpu_payload_bytes",
    "renderer_tracked_cpu_payload_bytes",
)


def parse_profile(source):
    lines = source.splitlines()
    values = {}
    for line in lines:
        if line.startswith("Adapter: "):
            values["adapter"] = line.removeprefix("Adapter: ")
        elif line.startswith("Workload: "):
            values["workload"] = line.removeprefix("Workload: ")
        elif line.startswith("Resolution: "):
            first = line.removeprefix("Resolution: ").split(";", 1)[0]
            values["resolution"] = first.replace(" × ", "x").replace(" ", "")
            parts = line.split("route samples: ", 1)
            if len(parts) != 2 or "; measured after " not in parts[1]:
                raise ValueError("Invalid route sample summary")
            count, warmup = parts[1].split("; measured after ", 1)
            values["route_samples"] = int(count)
            values["warmup_samples"] = int(warmup.removesuffix(" warmup samples"))
        elif line.startswith("Delivery: "):
            parts = line.split("ticks: ", 1)
            if len(parts) != 2:
                raise ValueError("Invalid delivery summary")
            values["ticks"] = int(parts[1].split(";", 1)[0])
        else:
            labels = (
                ("Fixed simulation tick ms p50/p95/max: ", "fixed_tick"),
                ("CPU render submission ms p50/p95/max: ", "cpu_submit"),
                ("GPU render pass ms p50/p95/max: ", "gpu_pass"),
            )
            for prefix, key in labels:
                if line.startswith(prefix):
                    samples = [float(value) for value in line.removeprefix(prefix).split("/")]
                    if len(samples) != 3 or any(not math.isfinite(value) or value <= 0 for value in samples):
                        raise ValueError(f"Invalid {key} timing summary")
                    values.setdefault("p95_ms", {})[key] = samples[1]
                    values.setdefault("max_ms", {})[key] = samples[2]
    required = {"adapter", "workload", "resolution", "route_samples", "warmup_samples", "ticks", "p95_ms", "max_ms"}
    if not required.issubset(values) or set(values["p95_ms"]) != set(METRICS):
        raise ValueError("Delivery route profile is incomplete")
    return values


def compare(profile, memory, baseline, max_ratio):
    if not math.isfinite(max_ratio) or max_ratio <= 0:
        raise ValueError("Maximum ratio must be positive and finite")
    if baseline.get("schema") != 1:
        raise ValueError("Unsupported delivery route baseline schema")
    for key in ("workload", "adapter", "resolution", "route_samples", "warmup_samples", "ticks"):
        if profile.get(key) != baseline.get(key):
            raise ValueError(f"Incompatible delivery route {key}")
    comparisons = {}
    passed = True
    for metric in METRICS:
        for group in ("p95_ms", "max_ms"):
            actual = profile[group][metric]
            reference = baseline[group][metric]
            if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0 for value in (actual, reference)):
                raise ValueError(f"Invalid {group} timing for {metric}")
            limit = reference * max_ratio
            ok = actual <= limit
            comparisons[f"{metric}_{group}"] = {"actual": actual, "baseline": reference, "limit": limit, "pass": ok}
            passed &= ok
    for name in MEMORY:
        actual = memory[name]
        reference = baseline["memory_bytes"][name]
        if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 for value in (actual, reference)):
            raise ValueError(f"Invalid memory value for {name}")
        limit = reference * max_ratio
        ok = actual <= limit
        comparisons[name] = {"actual": actual, "baseline": reference, "limit": limit, "pass": ok}
        passed &= ok
    return {"pass": passed, "max_ratio": max_ratio, "comparisons": comparisons}


def latest_report(root):
    candidates = sorted(Path(root).glob("*/memory-report.json"), key=lambda path: path.stat().st_mtime_ns, reverse=True)
    if not candidates:
        raise ValueError(f"No delivery route memory reports found under {root}")
    path = candidates[0]
    memory_report = json.loads(path.read_text(encoding="utf-8-sig"))
    profile = parse_profile(memory_report["route_profile"])
    memory = {
        "peak_working_set_bytes": memory_report["peak_working_set_bytes"],
        "peak_sampled_private_bytes": memory_report["peak_sampled_private_bytes"],
        "renderer_tracked_gpu_payload_bytes": profile_payload(memory_report["route_profile"], "Renderer tracked GPU payload: "),
        "renderer_tracked_cpu_payload_bytes": profile_payload(memory_report["route_profile"], "Renderer tracked CPU payload: "),
    }
    return path.parent, profile, memory


def profile_payload(source, prefix):
    for line in source.splitlines():
        if line.startswith(prefix):
            label = " bytes"
            value = line.removeprefix(prefix).split(label, 1)[0]
            return int(value)
    raise ValueError(f"Missing profile memory field {prefix}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-ratio", type=float, default=1.5)
    args = parser.parse_args()
    try:
        run_directory, profile, memory = latest_report(args.reports)
        baseline = json.loads(args.baseline.read_text(encoding="utf-8-sig"))
        comparison = compare(profile, memory, baseline, args.max_ratio)
        report = {"run_directory": str(run_directory), "profile": profile, "memory": memory, **comparison}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        if not comparison["pass"]:
            raise SystemExit(1)
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
        parser.exit(1, f"Delivery route comparison failed: {error}\n")


if __name__ == "__main__":
    main()
