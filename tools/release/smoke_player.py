"""Package a Windows Player, verify it, and run its headless Play smoke check."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def run(command, env=None):
    result = subprocess.run(command, capture_output=True, text=True, timeout=90, env=env)
    if result.stdout:
        sys.stdout.write(result.stdout)
    if result.stderr:
        sys.stderr.write(result.stderr)
    if result.returncode:
        raise RuntimeError(f"Command exited with status {result.returncode}: {command[0]}")


def smoke(binary, project):
    if os.name != "nt":
        raise RuntimeError("Windows Player smoke requires Windows")
    binary = Path(binary).resolve(strict=True)
    project = Path(project).resolve(strict=True)
    system_root = os.environ.get("SystemRoot")
    if not system_root:
        raise RuntimeError("SystemRoot is not set")
    env = os.environ.copy()
    env["PATH"] = str(Path(system_root) / "System32")
    with tempfile.TemporaryDirectory(prefix="gv-player-smoke-") as temporary:
        package = Path(temporary) / "package"
        run([str(binary), "--package", str(project), str(package)])
        run([str(binary), "--verify-package", str(package)])
        packaged_player = package / "gv-player.exe"
        run([str(packaged_player), "--smoke-project", str(package / "project")], env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", help="built Windows gv-player.exe")
    parser.add_argument("project", help="project folder to package")
    args = parser.parse_args()
    try:
        smoke(args.binary, args.project)
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Player smoke failed: {error}\n")


if __name__ == "__main__":
    main()
