#!/usr/bin/env python3
"""Validate and fetch the island benchmark's CC0 Poly Haven source assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "assets" / "manifests" / "polyhaven_assets.json"
API = "https://api.polyhaven.com"
USER_AGENT = "G-VISION/0.1 (https://github.com/gvrx404/G-VISION-Engine-Official; island benchmark asset acquisition)"
RESOLUTIONS = ("16k", "8k", "4k", "2k", "1k")
RETRY_DELAYS = (1.0, 2.0, 4.0)


def request(url: str, *, range_start: int | None = None) -> Any:
    headers = {"User-Agent": USER_AGENT}
    if range_start is not None:
        headers["Range"] = f"bytes={range_start}-"
    req = urllib.request.Request(url, headers=headers)
    last_error: Exception | None = None
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            return urllib.request.urlopen(req, timeout=60)
        except (OSError, urllib.error.URLError) as error:
            last_error = error
            if attempt < len(RETRY_DELAYS):
                time.sleep(RETRY_DELAYS[attempt])
    raise RuntimeError(f"request failed for {url}: {last_error}")


def get_json(url: str) -> Any:
    with request(url) as response:
        return json.load(response)


def load_manifest(path: Path) -> dict[str, Any]:
    return load_manifest_data(json.loads(path.read_text(encoding="utf-8")))


def load_manifest_data(value: dict[str, Any]) -> dict[str, Any]:
    if value.get("schema_version") != 1 or not isinstance(value.get("assets"), list):
        raise ValueError("unsupported or malformed Poly Haven manifest")
    seen: set[str] = set()
    for asset in value["assets"]:
        asset_id = asset.get("id", "")
        if not re.fullmatch(r"[a-z0-9_]+", asset_id) or asset_id in seen:
            raise ValueError(f"invalid or duplicate asset ID: {asset_id!r}")
        if asset.get("kind") not in {"texture", "model", "hdri"}:
            raise ValueError(f"invalid asset kind for {asset_id}")
        seen.add(asset_id)
    return value


def validate(manifest: dict[str, Any], selected: set[str] | None = None) -> list[dict[str, Any]]:
    catalog = get_json(f"{API}/assets")
    results = []
    for asset in manifest["assets"]:
        if selected and asset["id"] not in selected:
            continue
        asset_id = asset["id"]
        metadata = catalog.get(asset_id)
        expected_type = {"hdri": 0, "texture": 1, "model": 2}[asset["kind"]]
        if metadata is None:
            results.append({"id": asset_id, "ok": False, "error": "ID not present in catalog"})
        elif metadata.get("type") != expected_type:
            results.append({"id": asset_id, "ok": False, "error": f"expected type {expected_type}, API returned {metadata.get('type')}"})
        else:
            results.append({"id": asset_id, "name": metadata.get("name"), "kind": asset["kind"], "ok": True})
        time.sleep(0.15)
    return results


def iter_leaves(value: Any, path: tuple[str, ...] = ()):
    if isinstance(value, dict):
        if isinstance(value.get("url"), str):
            yield path, value
        for key, child in value.items():
            if key != "url":
                yield from iter_leaves(child, path + (str(key),))


def choose_resolution(files: dict[str, Any], requested: str) -> str | None:
    try:
        start = RESOLUTIONS.index(requested.lower())
    except ValueError as error:
        raise ValueError(f"unsupported resolution {requested!r}") from error
    available = {part for path, _ in iter_leaves(files) for part in path if part in RESOLUTIONS}
    return next((candidate for candidate in RESOLUTIONS[start:] if candidate in available), None)


def selected_files(asset: dict[str, Any], files: dict[str, Any], resolution: str) -> list[tuple[str, dict[str, Any]]]:
    chosen = choose_resolution(files, resolution)
    if chosen is None:
        raise ValueError(f"no downloadable files at or below {resolution}")
    leaves = list(iter_leaves(files))
    result: list[tuple[str, dict[str, Any]]] = []
    if asset["kind"] == "hdri":
        candidates = [(path, leaf) for path, leaf in leaves if chosen in path and path[-1] == "hdr"]
        if not candidates:
            candidates = [(path, leaf) for path, leaf in leaves if chosen in path and path[-1] == "exr"]
        result.extend(candidates[:1])
    elif asset["kind"] == "model":
        candidates = [(path, leaf) for path, leaf in leaves if chosen in path and path[-1] in {"gltf", "glb"}]
        result.extend(candidates[:1])
        # Some model formats expose dependent resources alongside the main file.
        for path, leaf in leaves:
            if "include" in path and chosen in path:
                result.append((path, leaf))
    else:
        # Keep all physically based maps, preferring lossless PNG, then EXR/JPG.
        maps: dict[tuple[str, ...], tuple[tuple[str, ...], dict[str, Any]]] = {}
        priority = {"png": 0, "exr": 1, "jpg": 2}
        for path, leaf in leaves:
            if chosen not in path or path[-1] not in priority:
                continue
            normal_maps = {part for part in path if part in {"nor_gl", "nor_dx"}}
            if normal_maps and asset.get("normal_map", "nor_gl") not in normal_maps:
                continue
            key = path[:-1]
            current = maps.get(key)
            if current is None or priority[path[-1]] < priority[current[0][-1]]:
                maps[key] = (path, leaf)
        result.extend(maps.values())
    if not result:
        raise ValueError(f"no compatible files selected for {asset['id']}")
    return [("/".join(path), leaf) for path, leaf in result]


def digest(path: Path) -> str:
    checksum = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def download_file(url: str, destination: Path, size: int | None, md5: str | None) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and (size is None or destination.stat().st_size == size) and (md5 is None or digest(destination) == md5):
        return "cached"
    partial = destination.with_name(destination.name + ".part")
    for attempt in range(len(RETRY_DELAYS) + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        try:
            with request(url, range_start=offset if offset else None) as response:
                append = offset > 0 and getattr(response, "status", None) == 206
                if offset and not append:
                    partial.unlink(missing_ok=True)
                with partial.open("ab" if append else "wb") as output:
                    while block := response.read(1024 * 1024):
                        output.write(block)
            if size is not None and partial.stat().st_size != size:
                raise ValueError(f"size mismatch: expected {size}, got {partial.stat().st_size}")
            if md5 is not None and digest(partial) != md5:
                raise ValueError("MD5 mismatch")
            os.replace(partial, destination)
            return "downloaded"
        except Exception:
            if attempt == len(RETRY_DELAYS):
                raise
            time.sleep(RETRY_DELAYS[attempt])
    raise RuntimeError("unreachable download retry state")


def fetch(manifest: dict[str, Any], selected: set[str] | None, resolution: str, root: Path) -> list[dict[str, Any]]:
    report = []
    for asset in manifest["assets"]:
        if selected and asset["id"] not in selected:
            continue
        asset_id = asset["id"]
        result: dict[str, Any] = {"id": asset_id, "source": f"https://polyhaven.com/a/{asset_id}", "ok": False}
        try:
            info = get_json(f"{API}/info/{urllib.parse.quote(asset_id)}")
            files = get_json(f"{API}/files/{urllib.parse.quote(asset_id)}")
            asset_options = {**asset, "normal_map": manifest.get("normal_map", "nor_gl")}
            result["name"] = info.get("name", asset_id)
            result["authors"] = info.get("authors", {})
            result["license"] = "CC0 1.0"
            result["files"] = []
            for relative, metadata in selected_files(asset_options, files, resolution):
                filename = Path(urllib.parse.urlparse(metadata["url"]).path).name
                parts = relative.split("/")
                if asset["kind"] == "model" and "include" in parts:
                    include_index = parts.index("include")
                    relative_file = Path(*parts[include_index + 1 :])
                else:
                    relative_file = Path(filename)
                destination = root / asset["group"] / asset_id / relative_file
                state = download_file(metadata["url"], destination, metadata.get("size"), metadata.get("md5"))
                result["files"].append({"path": str(destination.relative_to(ROOT)), "state": state, "size": metadata.get("size"), "md5": metadata.get("md5")})
                time.sleep(0.1)
            result["ok"] = True
        except Exception as error:
            result["error"] = str(error)
        report.append(result)
        print(f"{'OK' if result['ok'] else 'FAIL'} {asset_id}: {result.get('name', result.get('error'))}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--asset", action="append", help="restrict operation to one or more asset IDs")
    parser.add_argument("--resolution", choices=RESOLUTIONS, default=None)
    parser.add_argument("--validate-only", action="store_true", help="check IDs and asset types without downloading")
    parser.add_argument("--output", type=Path, default=ROOT / "assets" / "source" / "polyhaven")
    args = parser.parse_args()
    try:
        manifest = load_manifest(args.manifest)
        selected = set(args.asset) if args.asset else None
        known = {asset["id"] for asset in manifest["assets"]}
        if selected and not selected <= known:
            raise ValueError(f"unknown manifest IDs: {', '.join(sorted(selected - known))}")
        if args.validate_only:
            report = validate(manifest, selected)
        else:
            report = fetch(manifest, selected, args.resolution or manifest.get("default_resolution", "4k"), args.output.resolve())
        report_path = ROOT / "target" / "polyhaven-import-report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        failed = [item for item in report if not item.get("ok")]
        print(f"Validated {len(report) - len(failed)}/{len(report)} assets; report: {report_path}")
        return 1 if failed else 0
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        print(f"asset acquisition failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
