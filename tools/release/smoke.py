"""Exercise a packaged headless server without modifying project assets."""
import os
from pathlib import Path
import subprocess
import tempfile

from package import pack, verify


def main():
    binary = (Path(os.environ.get("CARGO_TARGET_DIR", "target")) / "debug").resolve() / ("gv-server.exe" if os.name == "nt" else "gv-server")
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        assets = root / "assets"
        assets.mkdir()
        output = root / "release"
        pack(binary, assets, output, "ci")
        manifest = verify(output)
        subprocess.run([str(output / manifest["executable"]), "128", "2"],
                       cwd=output, check=True, timeout=15)


if __name__ == "__main__":
    main()
