"""Compare fixed-camera lighting captures and a camera movement against references."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from visual import compare_rgba

ROOT = Path(__file__).resolve().parents[2]


def compare_sequence(actual: Path, baseline: Path):
    reference = {
        name: compare_rgba((actual / name).read_bytes(), (baseline / name).read_bytes())
        for name in ("frame-87.rgba", "frame-96.rgba")
    }
    fixed = {
        f"frame-{i}.rgba": compare_rgba(
            (actual / f"frame-{i}.rgba").read_bytes(),
            (actual / "frame-87.rgba").read_bytes(),
            channel_tolerance=0,
            max_bad_fraction=0,
        )
        for i in range(88, 96)
    }
    return {"references": reference, "fixed_camera": fixed,
            "pass": all(r["pass"] for r in (*reference.values(), *fixed.values()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "benchmarks/reference/lighting")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        env = os.environ.copy()
        for key in ("GV_QUALITY_NO_SSR", "GV_QUALITY_NO_SHADOWS", "GV_QUALITY_NO_TAA", "GV_QUALITY_PHOTOMETRIC"):
            env.pop(key, None)
        subprocess.run(["cargo", "run", "--locked", "--release", "-q", "-p", "gv-render-wgpu",
                        "--example", "lighting_quality", "--", temp], cwd=ROOT, env=env, check=True)
        report = compare_sequence(Path(temp), args.baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
