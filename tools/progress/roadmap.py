"""Read the reviewed prototype milestones and production backlog."""
import json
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


def markdown(phases, groups):
    lines = [
        "# G-VISION subsystem inventory", "",
        "See the [production plan](ENGINE_INTEGRATION.md) for the active release sequence. This detailed inventory is separate from the public integration score.",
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
