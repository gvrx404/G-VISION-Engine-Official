"""Run a paced world traversal and validate its reported metrics."""
import argparse
import json
import math
import platform
import subprocess
from pathlib import Path


def validate(report, side, laps, max_p95_ms, max_regions):
    errors = []
    expected = {"regions_per_side": side, "laps": laps, "frames": side * side * laps,
                "span_m": side * 64, "paced": True, "prefetch": True}
    for key, value in expected.items():
        if report.get(key) != value:
            errors.append(f"{key}: expected {value}, got {report.get(key)}")
    for key, limit in [("missing_center", 0), ("hitches", 0), ("peak_regions", max_regions),
                       ("p95_work_ms", max_p95_ms)]:
        value = report.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or value > limit:
            errors.append(f"{key}: {value} exceeds or violates limit {limit}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=24)
    parser.add_argument("--laps", type=int, default=2)
    parser.add_argument("--max-p95-ms", type=float, default=4.0)
    parser.add_argument("--max-regions", type=int, default=25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (1 <= args.side <= 250 and 1 <= args.laps <= 40 and
            math.isfinite(args.max_p95_ms) and args.max_p95_ms > 0 and args.max_regions > 0):
        parser.error("invalid gate limits")
    root = Path(__file__).resolve().parents[2]
    command = ["cargo", "run", "--locked", "--release", "-q", "-p", "gv-world",
               "--example", "traverse_world", "--", "--side", str(args.side),
               "--laps", str(args.laps), "--prefetch"]
    process = subprocess.run(command, cwd=root, stdout=subprocess.PIPE, text=True, check=True)
    report = json.loads(process.stdout)
    errors = validate(report, args.side, args.laps, args.max_p95_ms, args.max_regions)
    result = {"os": platform.platform(), "build": "release", "workload": report,
              "limits": {"max_p95_ms": args.max_p95_ms, "max_regions": args.max_regions,
                         "missing_center": 0, "hitches": 0}, "pass": not errors, "errors": errors}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
