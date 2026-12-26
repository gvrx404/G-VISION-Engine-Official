"""Fail progress publication when milestone evidence or status is invalid."""
import json
from pathlib import Path
import integration

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("milestones.json")
STATUSES = {"done", "partial", "planned"}


def main() -> int:
    checks = integration.counts(integration.load()["groups"])
    print(f"Validated {checks['total']} integration checks and evidence paths.")
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    failures = []
    names = set()
    for phase in data.get("phases", []):
        for item in phase.get("items", []):
            name = item.get("name")
            if not isinstance(name, str) or not name.strip():
                failures.append(f"{phase.get('name', '<unnamed phase>')}: milestone has no name")
                continue
            key = (phase.get("name"), name)
            if key in names:
                failures.append(f"duplicate milestone: {name}")
            names.add(key)
            if item.get("status") not in STATUSES:
                failures.append(f"{name}: invalid status {item.get('status')!r}")
            paths = item.get("paths")
            if not isinstance(paths, list) or not paths:
                if item.get("status") != "planned":
                    failures.append(f"{name}: non-planned milestone requires evidence paths")
                continue
            for relative in paths:
                path = (ROOT / relative).resolve()
                if not path.is_relative_to(ROOT) or not path.exists():
                    failures.append(f"{name}: missing or out-of-repository evidence {relative}")

    if failures:
        for failure in failures:
            print(f"ERROR: {failure}")
        return 1
    print(f"Validated {len(names)} milestones and their evidence paths.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
