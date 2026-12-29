"""Aggregate compatible one-run PlaySession JSON reports."""
import argparse
import json
from pathlib import Path
import statistics

MEASUREMENTS = ("elapsed_ms", "ns_per_tick", "worst_tick_us", "ticks_per_second")
WORKLOADS = ("box_runtime", "traversal")
DELIVERY_FIELDS = ("delivery_ticks", "score", "integrity_percent")


def aggregate_reports(reports):
    if len(reports) < 2:
        raise ValueError("At least two PlaySession reports are required")
    first = reports[0]
    if first.get("schema") != 1 or set(first.get("workloads", {})) != set(WORKLOADS):
        raise ValueError("Invalid PlaySession report schema")
    runner = first.get("runner")
    if not isinstance(runner, dict):
        raise ValueError("PlaySession report is missing runner identity")
    workload_reports = {}
    for name in WORKLOADS:
        initial = first["workloads"][name]
        identity = (initial.get("objects"), initial.get("ticks"))
        samples = []
        for report in reports:
            if report.get("schema") != 1 or report.get("runner") != runner:
                raise ValueError("PlaySession runner identity changed between samples")
            workload = report.get("workloads", {}).get(name)
            if workload is None or (workload.get("objects"), workload.get("ticks")) != identity:
                raise ValueError(f"PlaySession {name} workload changed between samples")
            sample = {key: workload[key] for key in MEASUREMENTS}
            if name == "traversal":
                if any(workload.get(key) != initial.get(key) for key in DELIVERY_FIELDS):
                    raise ValueError("PlaySession delivery result changed between samples")
            samples.append(sample)
        summary = {
            key: {
                "minimum": min(sample[key] for sample in samples),
                "median": statistics.median(sample[key] for sample in samples),
                "maximum": max(sample[key] for sample in samples),
            }
            for key in MEASUREMENTS
        }
        workload_reports[name] = {
            "objects": identity[0],
            "ticks": identity[1],
            "samples": samples,
            "measurements": summary,
        }
        if name == "traversal":
            workload_reports[name].update({key: initial[key] for key in DELIVERY_FIELDS})
    return {
        "schema": 1,
        "runner": runner,
        "sample_count": len(reports),
        "workloads": workload_reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8-sig")) for path in args.inputs]
    report = aggregate_reports(reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
