"""Create and verify portable G-VISION release directories."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

MANIFEST = "release-manifest.json"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def files(root):
    result = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symlink is not allowed {path}")
        if path.is_file():
            result.append(path)
        elif not path.is_dir():
            raise ValueError(f"Unsupported file {path}")
    return result


def pack(binary, assets, output, version):
    binary, assets, output = Path(binary), Path(assets), Path(output)
    if binary.is_symlink() or not binary.is_file() or assets.is_symlink() or not assets.is_dir():
        raise ValueError("Expected a regular binary and asset directory")
    if output.exists() or not version.strip():
        raise ValueError("Output must be new and version must be nonempty")
    if output.resolve().is_relative_to(assets.resolve()):
        raise ValueError("Output cannot be inside the asset directory")
    sources = files(assets)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "package"
        stage.mkdir()
        shutil.copy2(binary, stage / binary.name)
        for source in sources:
            target = stage / "assets" / source.relative_to(assets)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        entries = {p.relative_to(stage).as_posix(): digest(p) for p in files(stage)}
        if MANIFEST in entries:
            raise ValueError("Binary name conflicts with manifest")
        (stage / MANIFEST).write_text(json.dumps(
            {"schema": 1, "version": version, "executable": binary.name, "sha256": entries},
            indent=2, sort_keys=True) + "\n", encoding="utf-8")
        verify(stage)
        stage.rename(output)


def verify(root):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a package directory")
    actual = files(root)
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("schema") != 1 or not isinstance(manifest.get("version"), str):
        raise ValueError("Unsupported release manifest")
    hashes = manifest.get("sha256")
    if not isinstance(hashes, dict) or manifest.get("executable") not in hashes:
        raise ValueError("Invalid release file list")
    found = {p.relative_to(root).as_posix(): digest(p) for p in actual if p != root / MANIFEST}
    if found != hashes:
        raise ValueError("Package contents or SHA-256 checksums differ from manifest")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("pack")
    for name in ("binary", "assets", "output", "version"):
        create.add_argument("--" + name, required=True)
    check = commands.add_parser("verify")
    check.add_argument("directory")
    args = parser.parse_args()
    try:
        if args.command == "pack":
            pack(args.binary, args.assets, args.output, args.version)
        else:
            verify(args.directory)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"Release error: {error}\n")


if __name__ == "__main__":
    main()
