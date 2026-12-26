"""One reviewed set of engine integration checks for the dashboard and README."""
import json
from pathlib import Path

from roadmap import ROOT

MANIFEST = Path(__file__).with_name("integration.json")
TRACKED = MANIFEST.relative_to(ROOT).as_posix()


def validate(data):
    if not data.get("series") or not data.get("groups"):
        raise ValueError("Missing integration series or groups")
    ids, areas = set(), set()
    for group in data["groups"]:
        if not group["area"] or group["area"] in areas or not group["name"] or not group["items"]:
            raise ValueError(f"Invalid integration group {group['area']}")
        areas.add(group["area"])
        for item in group["items"]:
            key = item["id"]
            if not key or key in ids or not item["name"].strip() or item["status"] not in ("done", "partial", "planned"):
                raise ValueError(f"Invalid integration check {key}")
            ids.add(key)
            if item["status"] != "planned":
                if not item.get("verification", "").strip() or not item.get("paths"):
                    raise ValueError(f"Missing verification for {key}")
            for path in item.get("paths", []):
                source = (ROOT / path).resolve()
                if Path(path).is_absolute() or not source.is_relative_to(ROOT) or not source.is_file():
                    raise ValueError(f"Invalid evidence for {key} at {path}")


def load():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    validate(data)
    return data


def counts(groups):
    items = [item for group in groups for item in group["items"]]
    return {"total": len(items), "done": sum(item["status"] == "done" for item in items),
            "partial": sum(item["status"] == "partial" for item in items)}
