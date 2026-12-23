"""Generate the GitHub README progress panel from the milestone manifest."""
import html
import json
import subprocess
import unicodedata
from pathlib import Path
from roadmap import load, summary, markdown

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("milestones.json")
OUTPUT = ROOT / "docs/progress-status.svg"
OVERVIEW = ROOT / "docs/progress-overview.svg"
COLORS = {"done": "#30c96b", "partial": "#e9bd42", "planned": "#101010"}


def revision():
    result = subprocess.run(
        ["git", "log", "-1", "--format=%h", "--", ".",
         ":(exclude)docs/progress-status.svg", ":(exclude)docs/progress-overview.svg",
         ":(exclude)docs/PRODUCTION_ROADMAP.md", ":(exclude)progress.html",
         ":(exclude)progress-data.json", ":(exclude)history.html", ":(exclude)history.json"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    return result.stdout.strip() or "uncommitted"


def wrap(name, width=32):
    # Conservative width estimates keep labels inside their cards with common
    # sans-serif fonts, including long unbroken identifiers.
    limit = width * 7

    def measure(text):
        return sum(14 if unicodedata.east_asian_width(c) in ("W", "F") else
                   11 if c in "MW@%" else 5 if c in " il.,:;!|'”" else 8 for c in text)

    lines, line = [], ""
    for word in str(name).split():
        candidate = f"{line} {word}" if line else word
        if measure(candidate) <= limit:
            line = candidate
            continue
        if line:
            lines.append(line)
            line = ""
        for char in word:
            if line and measure(line + char) > limit:
                lines.append(line)
                line = ""
            line += char
    return lines + ([line] if line else []) or [""]


def render_map():
    phases, groups = load()
    stats = summary(phases, groups)
    areas = [{"name": "Prototype", "items": [i for p in phases for i in p["items"]]}]
    for area in stats["areas"]:
        areas.append({"name": area["name"], "items": [
            i for group in groups if group["area"] == area["name"] for i in group["items"]
        ]})
    areas = sorted((a for a in areas if a["items"]), key=lambda a: -len(a["items"]))
    parts = []
    esc = html.escape

    def label(x, y, text, size=14, color="#dddddd"):
        parts.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}">{esc(str(text))}</text>')

    def rect(x, y, w, h, fill, stroke="none"):
        parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
                     f'fill="{fill}" stroke="{stroke}" stroke-width="0.7"/>')

    def draw(nodes, x, y, w, h):
        if len(nodes) > 1:
            total = sum(len(a["items"]) for a in nodes)
            split = min(range(1, len(nodes)), key=lambda n: abs(total / 2 - sum(len(a["items"]) for a in nodes[:n])))
            ratio = sum(len(a["items"]) for a in nodes[:split]) / total
            if w >= h:
                draw(nodes[:split], x, y, w * ratio, h)
                draw(nodes[split:], x + w * ratio, y, w * (1-ratio), h)
            else:
                draw(nodes[:split], x, y, w, h * ratio)
                draw(nodes[split:], x, y + h * ratio, w, h * (1-ratio))
            return
        area = nodes[0]
        rect(x+2, y+2, w-4, h-4, "#080808", "#383838")
        label(x+8, y+17, area["name"], 13, "#eeeeee")
        items = area["items"]
        iw, ih = w-14, h-28
        cols = max(range(1, len(items)+1), key=lambda c: min(iw/c, ih/((len(items)+c-1)//c)))
        rows = (len(items)+cols-1)//cols
        cell = min(iw/cols, ih/rows)
        for n, item in enumerate(items):
            cx, cy = x+7+(n % cols)*cell, y+23+(n // cols)*cell
            status = item["status"]
            parts.append(f'<g><title>{esc(item["name"])} · {status}</title>')
            rect(cx, cy, max(0.5, cell-1), max(0.5, cell-1), COLORS[status], "#404040" if status == "planned" else "none")
            parts.append('</g>')

    pct = 100 * stats["done"] / stats["total"]
    label(24, 34, "G-VISION / ENGINE STATUS", 15, "#ffffff")
    label(24, 65, f"{pct:.1f}% complete · {stats['done']}/{stats['total']} tracked", 23, "#ffffff")
    for x, status in [(610, "done"), (730, "partial"), (860, "planned")]:
        rect(x, 43, 12, 12, COLORS[status], "#555555")
        label(x+18, 54, {"done": "Complete", "partial": "In progress", "planned": "Remaining"}[status], 12)
    draw(areas, 20, 82, 960, 510)
    label(24, 615, f"Each square is a tracked deliverable · Source {revision()}", 11, "#aaaaaa")
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="630" viewBox="0 0 1000 630" '
            'role="img" aria-label="G-VISION engine status map"><rect width="1000" height="630" fill="#000000"/>'
            '<g font-family="Segoe UI,Arial,sans-serif">' + "\n".join(parts) + '</g></svg>\n')


def render_overview():
    phases, groups = load()
    stats = summary(phases, groups)
    pct = 100 * stats["done"] / stats["total"]
    parts = []

    def label(x, y, text, size=14, color="#dddddd", weight=400):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                     f'font-weight="{weight}">{html.escape(str(text))}</text>')

    def card(x, y, width, height, title, done, total):
        parts.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="8" '
                     'fill="#0b0b0b" stroke="#303030"/>')
        lines = wrap(title, 45)
        for i, line in enumerate(lines):
            label(x + 16, y + 23 + i * 16, line, 14)
        bottom = y + height - 14
        label(x + 16, bottom - 10, f"{done}/{total} complete", 11, "#aaaaaa")
        parts.append(f'<rect x="{x+16}" y="{bottom}" width="{width-32}" height="4" rx="2" fill="#303030"/>')
        parts.append(f'<rect x="{x+16}" y="{bottom}" width="{(width-32)*done/total:.1f}" height="4" rx="2" fill="#30c96b"/>')

    label(28, 34, "G-VISION / ENGINE PROGRESS", 12, "#aaaaaa", 700)
    label(28, 72, "Development status", 31, "#ffffff", 700)
    parts.append(f'<text x="972" y="72" text-anchor="end" font-size="32" '
                 f'fill="#ffffff" font-weight="700">{pct:.1f}%</text>')
    parts.append('<rect x="28" y="90" width="944" height="8" rx="4" fill="#292929"/>')
    parts.append(f'<rect x="28" y="90" width="{944*pct/100:.1f}" height="8" rx="4" fill="#30c96b"/>')
    label(28, 125, f"{stats['done']}/{stats['total']} complete · {stats['partial']} partial", 14)
    y = 162
    label(28, y, "Prototype milestones", 19, "#ffffff", 700)
    y += 14
    for start in range(0, len(phases), 2):
        row = phases[start:start+2]
        h = 78 + 16 * (max(len(wrap(p["name"], 45)) for p in row) - 1)
        for col, phase in enumerate(row):
            card(28 + col * 480, y, 464, h, phase["name"],
                 sum(i["status"] == "done" for i in phase["items"]), len(phase["items"]))
        y += h + 10
    y += 24
    label(28, y, "Production roadmap", 19, "#ffffff", 700)
    y += 14
    for start in range(0, len(stats["areas"]), 2):
        row = stats["areas"][start:start+2]
        h = 78 + 16 * (max(len(wrap(a["name"], 45)) for a in row) - 1)
        for col, area in enumerate(row):
            card(28 + col * 480, y, 464, h, area["name"], area["done"], area["total"])
        y += h + 10
    label(28, y + 20, f"Source revision {revision()} · Detailed milestones below", 11, "#aaaaaa")
    height = y + 36
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" viewBox="0 0 1000 {height}" '
            'role="img" aria-label="G-VISION progress overview">'
            f'<rect width="1000" height="{height}" rx="14" fill="#000000"/>'
            '<g font-family="Segoe UI,Arial,sans-serif">' + "\n".join(parts) + '</g></svg>\n')


def render():
    phases, groups = load()
    stats = summary(phases, groups)
    done, partial, total = stats["done"], stats["partial"], stats["total"]
    percent = round(100 * done / total, 1)
    esc = html.escape
    svg = []

    def label(x, y, text, size=13, color="#dddddd", weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{esc(str(text))}</text>')

    def box(x, y, w, h):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" '
                   'fill="#0b0b0b" stroke="#303030"/>')

    def dot(x, y, status):
        svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{COLORS[status]}" stroke="#666666" stroke-width="1"/>')

    label(28, 34, "G-VISION / ENGINE PROGRESS", 12, "#a8a8a8", 700)
    label(28, 72, "Development status", 31, "#ffffff", 700)
    label(972, 72, f"{percent}%", 34, "#ffffff", 700, "end")
    svg.append('<rect x="28" y="90" width="944" height="8" rx="4" fill="#292929"/>')
    svg.append(f'<rect x="28" y="90" width="{944 * percent / 100:.1f}" height="8" rx="4" fill="#30c96b"/>')
    label(28, 125, f"{done}/{total} complete · {partial} partial · {total-done-partial} planned", 14)
    label(28, 164, "Prototype milestones", 19, "#ffffff", 700)
    for x, status in [(720, "done"), (798, "partial"), (890, "planned")]:
        dot(x, 159, status)
        label(x + 10, 164, status.title(), 12)

    y = 182
    # Each row shares a height calculated from its actual wrapped labels.
    for start in range(0, len(phases), 3):
        row = phases[start:start + 3]
        cards = []
        for phase in row:
            entries = [(wrap(item["name"]), item["status"]) for item in phase["items"]]
            heading = wrap(phase["name"], 29)
            height = 24 + 18 * len(heading) + 22 + sum(12 + 16 * len(lines) for lines, _ in entries) + 12
            cards.append((phase, heading, entries, height))
        row_height = max(card[3] for card in cards)
        for col, (phase, heading, entries, _) in enumerate(cards):
            x = 28 + col * 320
            box(x, y, 304, row_height)
            for line, name in enumerate(heading):
                label(x + 14, y + 23 + line * 18, name, 15, "#ffffff", 700)
            count = sum(status == "done" for _, status in entries)
            cursor = y + 30 + len(heading) * 18
            label(x + 14, cursor, f"{count}/{len(entries)} complete", 12, "#aaaaaa")
            cursor += 14
            for lines, status in entries:
                dot(x + 18, cursor + 7, status)
                for line, name in enumerate(lines):
                    label(x + 30, cursor + 11 + line * 16, name, 12)
                cursor += 12 + 16 * len(lines)
        y += row_height + 16

    label(28, y + 18, f"Production roadmap · {stats['productionTotal']} deliverables", 19, "#ffffff", 700)
    y += 34
    for start in range(0, len(stats["areas"]), 3):
        row = stats["areas"][start:start + 3]
        names = [wrap(area["name"], 35) for area in row]
        h = 48 + 16 * max(map(len, names))
        for col, (area, lines) in enumerate(zip(row, names)):
            x = 28 + col * 320
            box(x, y, 304, h)
            for line, name in enumerate(lines):
                label(x + 14, y + 20 + line * 16, name, 12)
            bottom = y + h - 12
            label(x + 14, bottom - 9, f"{area['done']}/{area['total']} complete", 11, "#aaaaaa")
            svg.append(f'<rect x="{x+14}" y="{bottom}" width="276" height="4" rx="2" fill="#303030"/>')
            svg.append(f'<rect x="{x+14}" y="{bottom}" width="{276*area["done"]/area["total"]:.1f}" height="4" rx="2" fill="#30c96b"/>')
        y += h + 10

    for filename, title in [
        ("cowt_lighting.json", "COWT · Pillar 3 lighting"),
        ("cowt_atmosphere.json", "COWT · Pillar 4 atmosphere"),
        ("cowt_world.json", "COWT · Pillar 5 world"),
    ]:
        items = json.loads((MANIFEST.parent / filename).read_text(encoding="utf-8"))
        y += 12
        label(28, y + 18, title, 19, "#ffffff", 700)
        y += 32
        for start in range(0, len(items), 3):
            row = items[start:start + 3]
            names = [wrap(item["name"], 32) for item in row]
            h = 18 + 16 * max(map(len, names))
            for col, (item, lines) in enumerate(zip(row, names)):
                x = 28 + col * 320
                box(x, y, 304, h)
                dot(x + 18, y + 15, item["status"])
                for line, name in enumerate(lines):
                    label(x + 30, y + 19 + line * 16, name, 12)
            y += h + 8
    label(28, y + 20, f"Source revision {revision()} · Repository milestones", 11, "#aaaaaa")
    height = y + 36
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" '
            f'viewBox="0 0 1000 {height}" role="img" aria-label="G-VISION milestone progress">'
            f'<rect width="1000" height="{height}" rx="14" fill="#000000"/>'
            '<g font-family="Segoe UI,Arial,sans-serif">\n' + "\n".join(svg) + '\n</g></svg>\n')


if __name__ == "__main__":
    OUTPUT.write_text(render(), encoding="utf-8", newline="\n")
    OVERVIEW.write_text(render_map(), encoding="utf-8", newline="\n")
    phases, groups = load()
    (ROOT / "docs/PRODUCTION_ROADMAP.md").write_text(markdown(phases, groups), encoding="utf-8", newline="\n")
