"""Run and validate the physics-only guarded corridor traversal diagnostic."""
import argparse
import json
import math
import subprocess
from pathlib import Path


def validate(report, side, steps):
    errors = []
    expected = {
        "side": side,
        "steps_per_cell": steps,
        "span_m": side * 64,
        "velocity_prefetch": True,
        "corridor_prefetch": True,
        "guard_traversal": True,
        "reached_end": True,
        "pass": True,
        "missing_terrain": 0,
        "collision_misses": 0,
    }
    for key, value in expected.items():
        actual = report.get(key)
        if type(actual) is not type(value) or actual != value:
            errors.append(f"{key}: expected {value}, got {actual}")
    for key in ("p95_wall_ms", "max_wall_ms", "elapsed_ms"):
        value = report.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            errors.append(f"{key}: invalid metric {value}")
    if type(report.get("measured_frames")) is not int or report["measured_frames"] <= 0:
        errors.append("measured_frames must be positive")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=4)
    parser.add_argument("--steps-per-cell", type=int, default=4)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.side <= 250 or not 1 <= args.steps_per_cell <= 64:
        parser.error("invalid workload")
    root = Path(__file__).resolve().parents[2]
    command = ["cargo", "run", "--locked", "-q"]
    if not args.debug:
        command.append("--release")
    command += ["-p", "gv-render-wgpu", "--features", "world-physics",
                "--example", "integrated_world_traversal", "--", "--physics-only",
                "--unpaced", "--side", str(args.side), "--steps-per-cell", str(args.steps_per_cell),
                "--corridor-prefetch", "--guard-traversal"]
    process = subprocess.run(command, cwd=root, stdout=subprocess.PIPE, text=True)
    lines = [line for line in process.stdout.splitlines() if line.startswith("{")]
    report = json.loads(lines[-1]) if lines else {}
    errors = validate(report, args.side, args.steps_per_cell)
    if process.returncode:
        errors.append(f"traversal exited with {process.returncode}")
    result = {"build": "debug" if args.debug else "release", "workload": report, "pass": not errors, "errors": errors}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
