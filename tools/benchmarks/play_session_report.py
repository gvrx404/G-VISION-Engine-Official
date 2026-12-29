"""Convert a PlaySession benchmark log into a validated JSON report."""
import argparse
import json
import math
from pathlib import Path
import re

WORKLOAD = re.compile(
    r"^PlaySession (box-runtime baseline|traversal workload): "
    r"objects=(\d+), ticks=(\d+), elapsed=([\d.]+)ms, ns/tick=(\d+), "
    r"worst_tick=([\d.]+)(ns|µs|ms|s), ticks/s=(\d+)"
    r"(?:, delivery_ticks=(\d+), score=(\d+), integrity=(\d+)%)?$"
)


def parse_report(source):
    fields = {
        "runner_image": None,
        "cpu_name": None,
        "cpu_cores": None,
        "cpu_logical_processors": None,
        "os_caption": None,
        "os_version": None,
        "os_build": None,
        "os_architecture": None,
    }
    labels = {
        "Name": "cpu_name",
        "NumberOfCores": "cpu_cores",
        "NumberOfLogicalProcessors": "cpu_logical_processors",
        "Caption": "os_caption",
        "Version": "os_version",
        "BuildNumber": "os_build",
        "OSArchitecture": "os_architecture",
    }
    workloads = {}
    for line in source.splitlines():
        if line.startswith("Runner image: "):
            fields["runner_image"] = line.removeprefix("Runner image: ").strip()
            continue
        if ":" in line:
            key, value = line.split(":", 1)
            if key.strip() in labels:
                fields[labels[key.strip()]] = value.strip()
        match = WORKLOAD.fullmatch(line.strip())
        if match is None:
            continue
        label, objects, ticks, elapsed_ms, ns_per_tick, worst_tick, unit, ticks_per_second, *delivery = match.groups()
        key = "box_runtime" if label == "box-runtime baseline" else "traversal"
        if key in workloads:
            raise ValueError(f"Duplicate PlaySession workload: {key}")
        metrics = {
            "objects": int(objects),
            "ticks": int(ticks),
            "elapsed_ms": float(elapsed_ms),
            "ns_per_tick": int(ns_per_tick),
            "worst_tick_us": float(worst_tick) * {"ns": 0.001, "µs": 1, "ms": 1000, "s": 1_000_000}[unit],
            "ticks_per_second": int(ticks_per_second),
        }
        if any(not math.isfinite(value) or value <= 0 for value in metrics.values()):
            raise ValueError(f"Invalid {key} workload measurement")
        if delivery[0] is not None:
            if key != "traversal":
                raise ValueError("Box runtime workload cannot include delivery results")
            delivery_ticks, score, integrity = map(int, delivery)
            if delivery_ticks > metrics["ticks"] or score < 0 or not 0 <= integrity <= 100:
                raise ValueError("Invalid traversal delivery results")
            metrics.update({
                "delivery_ticks": delivery_ticks,
                "score": score,
                "integrity_percent": integrity,
            })
        elif key == "traversal":
            raise ValueError("Traversal workload is missing delivery results")
        workloads[key] = metrics
    if set(workloads) != {"box_runtime", "traversal"}:
        raise ValueError("PlaySession log must contain both workload summaries")
    return {
        "schema": 1,
        "runner": fields,
        "workloads": workloads,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = parse_report(args.input.read_text(encoding="utf-8-sig"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
