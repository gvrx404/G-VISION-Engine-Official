"""Measure the synthetic visible-instance render workload."""
import argparse
import json
import platform
import subprocess
from pathlib import Path

from metrics import frame_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machine", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    process = subprocess.run(
        ["cargo", "run", "--locked", "--release", "-q", "-p", "gv-render-wgpu", "--example", "instance_gate"],
        cwd=root, capture_output=True, text=True, check=True,
    )
    report = json.loads(process.stdout)
    if report["visible"] <= 1_000_000:
        raise ValueError("Visible instance count must exceed one million")
    report["adapter"] = next((s.removeprefix("Adapter: ") for s in process.stderr.splitlines()
                              if s.startswith("Adapter: ")), "unknown")
    report.update(machine=args.machine, os=f"{platform.system()} {platform.release()}", build="release")
    report["wall_metrics"] = frame_metrics(report["wall_ms"], 16.67)
    report["render_metrics"] = (frame_metrics(report["render_gpu_ms"], 16.67)
                                if report["render_gpu_ms"] is not None else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["wall_metrics"]))


if __name__ == "__main__":
    main()
