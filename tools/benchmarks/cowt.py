"""Run the fixed CPU traversal and optionally enforce a stored baseline."""
import argparse
import json
import platform
import subprocess
import tempfile
from pathlib import Path

from metrics import compare_frames, compare_gpu, cpu_report_metrics, frame_metrics
from visual import compare_rgba


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machine", required=True, help="Stable hardware and power profile identifier")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--max-ratio", type=float, default=1.25)
    parser.add_argument("--absolute-tolerance-ms", type=float, default=0.0,
                        help="Minimum allowed CPU percentile increase in milliseconds")
    parser.add_argument("--cpu-runs", type=int, default=1, help="Independent CPU runs for percentile aggregation")
    parser.add_argument("--hitch-ms", type=float, default=16.67)
    parser.add_argument("--gpu", action="store_true", help="Also run the headless GPU scene")
    parser.add_argument("--visual-baseline", type=Path, help="Compare the GPU scene against an RGBA8 capture")
    args = parser.parse_args()
    if not args.machine.strip():
        parser.error("Machine identifier must be nonempty")
    if not 1 <= args.cpu_runs <= 9:
        parser.error("--cpu-runs must be between 1 and 9")
    if args.visual_baseline and not args.gpu:
        parser.error("--visual-baseline requires --gpu")
    root = Path(__file__).resolve().parents[2]
    command = ["cargo", "run", "--locked", "--release", "-q", "-p", "gv-terrain", "--example", "frame_benchmark"]
    runs = [json.loads(subprocess.check_output(command, cwd=root, text=True)) for _ in range(args.cpu_runs)]
    report = runs[0]
    if any(run["workload"] != report["workload"] for run in runs):
        raise ValueError("CPU workload changed between runs")
    report.update(machine=args.machine, os=f"{platform.system()} {platform.release()}",
                  build="release", hitch_ms=args.hitch_ms)
    if args.cpu_runs > 1:
        report["cpu_runs"] = [run["frame_ms"] for run in runs]
        report["peak_payload_bytes"] = max(run["peak_payload_bytes"] for run in runs)
    report["metrics"] = cpu_report_metrics(report)
    if args.gpu:
        with tempfile.TemporaryDirectory() as temp:
            capture = Path(temp) / "capture.rgba"
            command = ["cargo", "run", "--locked", "--release", "-q", "-p", "gv-render-wgpu",
                       "--example", "gpu_benchmark"]
            if args.visual_baseline:
                command.extend(["--", str(capture)])
            process = subprocess.run(command, cwd=root, text=True, capture_output=True, check=True)
            if args.visual_baseline:
                report["visual"] = compare_rgba(capture.read_bytes(), args.visual_baseline.read_bytes())
        gpu = json.loads(process.stdout)
        gpu["adapter"] = next((line.removeprefix("Adapter: ") for line in process.stderr.splitlines()
                               if line.startswith("Adapter: ")), "unknown")
        gpu["cpu_metrics"] = frame_metrics(gpu["cpu_submit_ms"], args.hitch_ms)
        if "wall_ms" in gpu:
            gpu["wall_metrics"] = frame_metrics(gpu["wall_ms"], args.hitch_ms)
        gpu["gpu_metrics"] = (frame_metrics(gpu["gpu_pass_ms"], args.hitch_ms)
                              if gpu["gpu_pass_ms"] is not None else None)
        report["gpu_scene"] = gpu
    if args.baseline:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        report["comparison"] = compare_frames(report, baseline, args.max_ratio, args.absolute_tolerance_ms)
        if "gpu_scene" in baseline:
            if "gpu_scene" not in report:
                raise ValueError("GPU baseline requires --gpu")
            report["gpu_comparison"] = compare_gpu(report["gpu_scene"], baseline["gpu_scene"],
                                                   args.hitch_ms, args.max_ratio)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"]))
    if "comparison" in report:
        print("CPU comparison:", json.dumps(report["comparison"]))
    if "gpu_comparison" in report:
        print("GPU comparison:", json.dumps(report["gpu_comparison"]))
    if (args.baseline and not report["comparison"]["pass"]) or (
        "gpu_comparison" in report and not report["gpu_comparison"]["pass"]
    ) or (
        args.visual_baseline and not report["visual"]["pass"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
