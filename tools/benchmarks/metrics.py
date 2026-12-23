"""Frame-time metrics and regression checks for benchmark reports."""
import math
import statistics


def frame_metrics(samples, hitch_ms):
    if not math.isfinite(hitch_ms) or hitch_ms <= 0:
        raise ValueError("Hitch threshold must be positive and finite")
    if len(samples) < 5 or any(
        isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0
        for x in samples
    ):
        raise ValueError("At least five positive finite frame times are required")
    ordered = sorted(samples)

    def percentile(p):
        return ordered[math.ceil(len(ordered) * p) - 1]

    return {
        "p50_ms": statistics.median(ordered),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
        "max_ms": ordered[-1],
        "hitches": sum(x > hitch_ms for x in samples),
        "frames": len(samples),
    }


def cpu_report_metrics(report):
    """Use median per-run percentiles when repeated CPU measurements are present."""
    runs = report.get("cpu_runs")
    if runs is None:
        return frame_metrics(report["frame_ms"], report["hitch_ms"])
    if not runs:
        raise ValueError("At least one CPU run is required")
    metrics = [frame_metrics(run, report["hitch_ms"]) for run in runs]
    return {
        **{key: statistics.median(m[key] for m in metrics) for key in ("p50_ms", "p95_ms", "p99_ms")},
        "max_ms": max(m["max_ms"] for m in metrics),
        "hitches": sum(m["hitches"] for m in metrics),
        "frames": sum(m["frames"] for m in metrics),
    }


def compare_frames(current, baseline, max_ratio, absolute_tolerance_ms=0.0):
    if not math.isfinite(max_ratio) or max_ratio <= 0:
        raise ValueError("Ratio must be positive and finite")
    if not math.isfinite(absolute_tolerance_ms) or absolute_tolerance_ms < 0:
        raise ValueError("Absolute tolerance must be nonnegative and finite")
    for key in ("workload", "machine", "os", "build", "hitch_ms"):
        if current.get(key) is None or current.get(key) != baseline.get(key):
            raise ValueError(f"Incompatible or missing {key}")
    actual = cpu_report_metrics(current)
    reference = cpu_report_metrics(baseline)
    ratios = {key: actual[key] / reference[key] for key in ("p50_ms", "p95_ms", "p99_ms")}
    limits = {key: max(reference[key] * max_ratio, reference[key] + absolute_tolerance_ms)
              for key in ratios}
    return {"ratios": ratios, "limits_ms": limits,
            "pass": all(actual[key] <= limits[key] for key in ratios)}


def compare_gpu(current, baseline, hitch_ms, max_ratio):
    if not math.isfinite(max_ratio) or max_ratio <= 0:
        raise ValueError("Ratio must be positive and finite")
    for key in ("workload", "adapter"):
        if not current.get(key) or current.get(key) != baseline.get(key):
            raise ValueError(f"Incompatible or missing GPU {key}")
    ratios = {}
    for field in ("cpu_submit_ms", "gpu_pass_ms"):
        if current.get(field) is None or baseline.get(field) is None:
            raise ValueError(f"Missing {field} for GPU comparison")
        actual = frame_metrics(current[field], hitch_ms)
        reference = frame_metrics(baseline[field], hitch_ms)
        for key in ("p50_ms", "p95_ms", "p99_ms"):
            ratios[f"{field}_{key}"] = actual[key] / reference[key]
    return {"ratios": ratios, "pass": all(value <= max_ratio for value in ratios.values())}
