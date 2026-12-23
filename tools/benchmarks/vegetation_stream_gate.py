"""Run the vegetation CPU benchmark and validate workload and optional timing limits."""
import argparse
import json
import math
import platform
import subprocess
from pathlib import Path


def validate(report, radius, budget, trials, max_p95_ms=None):
    regions = (2 * radius + 1) ** 2
    expected = {"workload": "vegetation_stream_v1", "regions": regions, "budget": budget,
                "trials": trials, "updates": math.ceil(regions / budget) * trials}
    errors = []
    for key, value in expected.items():
        actual = report.get(key)
        if type(actual) is not type(value) or actual != value:
            errors.append(f"{key}: expected {value}, got {actual}")
    for key in ("median_total_ms", "p95_update_ms", "peak_update_ms", "terrain_bytes"):
        value = report.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            errors.append(f"invalid {key}: {value}")
    if not errors:
        if type(report["terrain_bytes"]) is not int or report["terrain_bytes"] < regions * 17 * 17 * 9:
            errors.append("terrain array capacity is below the required payload")
        if report["p95_update_ms"] > report["peak_update_ms"]:
            errors.append("p95 exceeds peak")
        if max_p95_ms is not None and report["p95_update_ms"] > max_p95_ms:
            errors.append("p95 exceeds configured limit")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radius", type=int, default=4)
    parser.add_argument("--budget", type=int, default=2)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--max-p95-ms", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not (1 <= args.radius <= 8 and 1 <= args.budget <= 289 and 1 <= args.trials <= 30):
        parser.error("invalid workload dimensions")
    if args.max_p95_ms is not None and (not math.isfinite(args.max_p95_ms) or args.max_p95_ms <= 0):
        parser.error("p95 limit must be positive and finite")
    root = Path(__file__).resolve().parents[2]
    command = ["cargo", "run", "--locked", "--release", "-q", "-p", "gv-world", "--example",
               "vegetation_stream_benchmark", "--", str(args.radius), str(args.budget), str(args.trials), "--json"]
    result = subprocess.run(command, cwd=root, capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    errors = validate(report, args.radius, args.budget, args.trials, args.max_p95_ms)
    output = {"os": platform.platform(), "build": "release", "report": report,
              "max_p95_ms": args.max_p95_ms, "pass": not errors, "errors": errors}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output))
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()
