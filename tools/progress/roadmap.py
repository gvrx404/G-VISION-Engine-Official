"""Read the reviewed prototype milestones and production backlog."""
import json
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def load():
    phases = json.loads((HERE / "milestones.json").read_text(encoding="utf-8"))["phases"]
    for phase in phases:
        for item in phase["items"]:
            item["evidencePresent"] = all((ROOT / p).exists() for p in item["paths"])
            if not item["evidencePresent"]:
                item["status"] = "planned"
    groups = parse_backlog((HERE / "backlog.txt").read_text(encoding="utf-8"))
    return phases, groups


def parse_backlog(text):
    groups = []
    current = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("## "):
            area, name = line[3:].split(" / ", 1)
            current = {"area": area, "name": name, "items": []}
            groups.append(current)
        elif line and not line.startswith("#"):
            if current is None:
                raise ValueError("Backlog task has no subsystem")
            for task in line.split("|"):
                task = task.strip()
                status = "planned"
                if task.startswith("[x] "):
                    status, task = "done", task[4:]
                elif task.startswith("[~] "):
                    status, task = "partial", task[4:]
                if task:
                    current["items"].append({"name": task, "status": status})
    return groups


def summary(phases, groups):
    areas = OrderedDict()
    for group in groups:
        area = areas.setdefault(group["area"], {"name": group["area"], "total": 0, "done": 0, "partial": 0, "groups": 0})
        area["groups"] += 1
        area["total"] += len(group["items"])
        area["done"] += sum(i["status"] == "done" for i in group["items"])
        area["partial"] += sum(i["status"] == "partial" for i in group["items"])
    items = [i for p in phases for i in p["items"]] + [i for g in groups for i in g["items"]]
    priority = ["Direct GPU texture sharing", "Mesh import", "Asset browser indexing", "Material editor canvas", "Terrain brush panel"]
    available = {i["name"]: i["status"] for i in items}
    return {
        "total": len(items), "done": sum(i["status"] == "done" for i in items),
        "partial": sum(i["status"] == "partial" for i in items),
        "productionTotal": sum(len(g["items"]) for g in groups),
        "areas": list(areas.values()),
        "next": [name for name in priority if available.get(name) != "done"],
    }


def markdown(phases, groups):
    lines = [
        "# G-VISION production roadmap", "",
        "This is a planning inventory, not a promise of commercial engine parity. Each checkbox is a scoped deliverable or verification task.",
        "Prototype milestones are tracked separately in [the milestone manifest](../tools/progress/milestones.json).",
        "Statuses are reviewed manually in [backlog.txt](../tools/progress/backlog.txt). A checked box requires implementation and verification.",
        "",
    ]
    for group in sorted(groups, key=lambda g: (g["area"], g["name"])):
        lines += [f'## {group["area"]} / {group["name"]}', ""]
        for item in group["items"]:
            mark = "x" if item["status"] == "done" else " "
            suffix = " (in progress)" if item["status"] == "partial" else ""
            lines.append(f'- [{mark}] {item["name"]}{suffix}')
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    phases, groups = load()
    (ROOT / "docs/PRODUCTION_ROADMAP.md").write_text(markdown(phases, groups), encoding="utf-8", newline="\n")
