"""Build daily progress history from the repository's first-parent snapshots."""
import html
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from roadmap import ROOT, parse_backlog, summary


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", check=True).stdout


def collect():
    days = {}
    for line in git("log", "--first-parent", "--format=%H %ct").splitlines():
        commit, stamp = line.split()
        day = datetime.fromtimestamp(int(stamp), timezone.utc).date().isoformat()
        days.setdefault(day, commit)
    points = []
    for day, commit in sorted(days.items()):
        try:
            phases = json.loads(git("show", f"{commit}:tools/progress/milestones.json"))["phases"]
            groups = parse_backlog(git("show", f"{commit}:tools/progress/backlog.txt"))
        except (subprocess.CalledProcessError, KeyError, ValueError):
            continue
        paths = set(git("ls-tree", "-r", "-t", "--name-only", commit).splitlines())
        for phase in phases:
            for item in phase["items"]:
                if not all(path.rstrip("/") in paths for path in item["paths"]):
                    item["status"] = "planned"
        prototype = [i for p in phases for i in p["items"]]
        production = [i for g in groups for i in g["items"]]
        def counts(items):
            return {"done": sum(i["status"] == "done" for i in items),
                    "partial": sum(i["status"] == "partial" for i in items), "total": len(items)}
        points.append({"date": day, "prototype": counts(prototype), "production": counts(production),
                       "overall": counts(prototype + production)})
    return points


def chart(points, key, title):
    values = [p[key] for p in points]
    maximum = max((v["total"] for v in values), default=1) or 1
    dates = [datetime.fromisoformat(p["date"]).toordinal() for p in points]
    def x(i):
        return 54 + 808 * (dates[i] - dates[0]) / max(1, dates[-1] - dates[0])
    def y(value):
        return 180 - 150 * value / maximum
    lines = ['<svg viewBox="0 0 900 220" role="img" aria-label="Daily counts">']
    for i in range(5):
        value = maximum * i / 4
        lines.append(f'<path d="M54 {y(value):.2f} H862" stroke="#303030"/>'
                     f'<text x="46" y="{y(value)+4:.2f}" text-anchor="end" fill="#aaa" font-size="12">{value:,.0f}</text>')
    for field, color, dash in [("total", "#999", ' stroke-dasharray="6 5"'), ("done", "#30c96b", "")]:
        coords = " ".join(f'{x(i):.2f},{y(v[field]):.2f}' for i, v in enumerate(values))
        lines.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"{dash}/>')
    for i, value in enumerate(values):
        tip = html.escape(f'{points[i]["date"]} · {value["done"]}/{value["total"]} complete · {value["partial"]} in progress')
        lines.append(f'<circle cx="{x(i):.2f}" cy="{y(value["done"]):.2f}" r="4" fill="#30c96b" tabindex="0"><title>{tip}</title></circle>')
    if points:
        lines.append(f'<text x="54" y="207" fill="#aaa" font-size="12">{points[0]["date"]}</text>'
                     f'<text x="862" y="207" text-anchor="end" fill="#aaa" font-size="12">{points[-1]["date"]}</text>')
    lines.append('</svg>')
    return f'<section><h2>{title}</h2>' + "".join(lines) + '</section>'


def page(points):
    charts = "".join(chart(points, key, title) for key, title in [
        ("overall", "All tracked deliverables"), ("production", "Production roadmap"), ("prototype", "Prototype milestones")])
    rows = []
    for i in range(len(points)-1, -1, -1):
        point = points[i]
        value = point["overall"]
        delta = f'{value["done"] - points[i-1]["overall"]["done"]:+d}' if i else "—"
        pct = 100 * value["done"] / value["total"] if value["total"] else 0
        rows.append(f'<tr><td>{point["date"]}</td><td>{value["done"]}/{value["total"]}</td>'
                    f'<td>{pct:.1f}%</td><td>{value["partial"]}</td><td>{delta}</td></tr>')
    return '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>G-VISION | Progress history</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#000;color:#eee;font:15px/1.55 system-ui,Segoe UI,sans-serif}
main{max-width:1000px;margin:auto;padding:28px 22px 48px}a{color:#8fc6ff}h1{font-size:clamp(32px,6vw,52px);letter-spacing:-.05em;margin:10px 0}
h2{font-size:20px;margin:0 0 8px}p{color:#aaa}section{background:#080808;border:1px solid #303030;border-radius:8px;padding:16px;margin:16px 0}
svg{display:block;width:100%;height:auto}.legend{color:#aaa}.complete{color:#30c96b}.progress{color:#e9bd42}
table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}td,th{padding:8px;border-bottom:1px solid #292929}
td:first-child,th:first-child{text-align:left}.scroll{overflow:auto}small{color:#aaa}
</style></head><body><main>
<a href="./progress.html">← Current progress</a><h1>Progress history</h1>
<p>Daily UTC snapshots from the last first-parent commit of each day. Each panel uses its own count scale. Hover over a point for details.</p>
<p class="legend"><span class="complete">━ Complete</span> · <span>┄ Tracked total</span> · <span class="progress">In progress shown in table</span></p>
''' + charts + '''<section><h2>Daily totals</h2><div class="scroll"><table>
<thead><tr><th>Date</th><th>Complete / total</th><th>Percent</th><th>In progress</th><th>Change</th></tr></thead><tbody>
''' + "\n".join(rows) + '''</tbody></table></div></section>
<small>Counts follow the milestone manifest and production backlog at each snapshot. Changes in scope can change percentages.</small>
</main></body></html>
'''


if __name__ == "__main__":
    points = collect()
    (ROOT / "history.html").write_text(page(points), encoding="utf-8", newline="\n")
    (ROOT / "history.json").write_text(json.dumps(points, indent=2) + "\n", encoding="utf-8", newline="\n")
