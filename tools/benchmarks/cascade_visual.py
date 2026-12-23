"""Capture and compare the directional-shadow visual path."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from visual import compare_rgba

ROOT = Path(__file__).resolve().parents[2]
FRAMES = ("frame-00.rgba", "frame-08.rgba", "frame-09.rgba")
STATIC_FRAMES = tuple(f"frame-{i:02}.rgba" for i in range(1, 8))


def compare_sequence(actual: Path, baseline: Path):
    frames = {name: compare_rgba((actual / name).read_bytes(), (baseline / name).read_bytes())
              for name in FRAMES}
    # Eight consecutive frames use the same camera and must remain stable.
    temporal = {name: compare_rgba((actual / name).read_bytes(), (actual / FRAMES[0]).read_bytes(),
                                    channel_tolerance=0, max_bad_fraction=0) for name in STATIC_FRAMES}
    return {"frames": frames, "fixed_camera": temporal,
            "pass": all(frame["pass"] for frame in temporal.values()) and all(frame["pass"] for frame in frames.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        subprocess.run(["cargo", "run", "--locked", "--release", "-q", "-p", "gv-render-wgpu",
                        "--example", "cascade_visual", "--", temp], cwd=ROOT, check=True)
        report = compare_sequence(Path(temp), args.baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
