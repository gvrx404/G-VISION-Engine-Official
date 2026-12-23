"""Run the CPU terrain workload and optionally compare a matching reference report."""
import argparse
import json
import math
import platform
import statistics
import subprocess
from pathlib import Path


def summarize(samples):
    if len(samples) < 5 or any(not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in samples):
        raise ValueError("At least five positive finite samples are required")
    ordered = sorted(samples)
    return {"median_ms": statistics.median(ordered), "p99_ms": ordered[math.ceil(len(ordered) * 0.99) - 1]}


def compare(current, reference, max_ratio):
    for key in ("workload", "machine", "os", "build", "triangles"):
        if current.get(key) != reference.get(key) or current.get(key) is None:
            raise ValueError(f"Incompatible or missing {key}")
    current_stats = summarize(current["terrain_ms"])
    reference_stats = summarize(reference["terrain_ms"])
    ratios = {key: current_stats[key] / reference_stats[key] for key in current_stats}
    return {"ratios": ratios, "pass": all(ratio <= max_ratio for ratio in ratios.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machine", required=True, help="Stable hardware and power configuration identifier")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Report using the same workload and metadata")
    parser.add_argument("--max-ratio", type=float, default=1.0, help="Maximum allowed time relative to reference")
    args = parser.parse_args()
    if not math.isfinite(args.max_ratio) or args.max_ratio <= 0 or not args.machine.strip():
        parser.error("A machine identifier and positive finite ratio are required")
    root = Path(__file__).resolve().parents[2]
    output = subprocess.check_output(["cargo", "run", "--locked", "--release", "-q", "-p", "gv-terrain", "--example", "benchmark"], cwd=root, text=True)
    report = json.loads(output)
    report.update(machine=args.machine, os=f"{platform.system()} {platform.release()}", engine="G-VISION", build="release")
    report["summary"] = summarize(report["terrain_ms"])
    if args.reference:
        report["comparison"] = compare(report, json.loads(args.reference.read_text(encoding="utf-8")), args.max_ratio)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"]))
    if args.reference and not report["comparison"]["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
