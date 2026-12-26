"""Generate the GitHub README progress panel from the integration checklist."""
import html
import subprocess
import unicodedata
from pathlib import Path
from integration import counts, load
from roadmap import load as inventory, markdown

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/progress-status.svg"
OVERVIEW = ROOT / "docs/progress-overview.svg"
COLORS = {"done": "#30c96b", "partial": "#e9bd42", "planned": "#555d68"}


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
    areas = load()["groups"]
    stats = counts(areas)
    parts = []
    esc = html.escape

    def label(x, y, text, size=14, color="#dddddd"):
        parts.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}">{esc(str(text))}</text>')

    def rect(x, y, w, h, fill, stroke="none"):
        parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
                     f'fill="{fill}" stroke="{stroke}" stroke-width="0.7"/>')

    def draw(area, x, y, w, h):
        rect(x+2, y+2, w-4, h-4, "#080808", "#383838")
        label(x+16, y+29, area["area"], 17, "#eeeeee")
        label(x+w-57, y+29, f'{counts([area])["done"]}/{len(area["items"])}', 14, "#aaaaaa")
        items = area["items"]
        cell = min((w - 32) / len(items), h - 56)
        for n, item in enumerate(items):
            cx, cy = x+16+n*cell, y+44
            status = item["status"]
            parts.append(f'<g><title>{esc(item["name"])} · {status}</title>')
            rect(cx, cy, max(0.5, cell-6), max(0.5, cell-6), COLORS[status], "#404040" if status == "planned" else "none")
            parts.append('</g>')

    pct = 100 * stats["done"] / stats["total"]
    label(24, 34, "G-VISION / PRODUCTION INTEGRATION", 15, "#ffffff")
    label(24, 65, f"{pct:.1f}% complete · {stats['done']}/{stats['total']} tracked", 23, "#ffffff")
    for x, status in [(610, "done"), (730, "partial"), (860, "planned")]:
        rect(x, 43, 12, 12, COLORS[status], "#555555")
        label(x+18, 54, {"done": "Complete", "partial": "In progress", "planned": "Remaining"}[status], 12)
    rows = (len(areas) + 2) // 3
    for index, area in enumerate(areas):
        draw(area, 20 + (index % 3) * 320, 82 + (index // 3) * 510 / rows, 320, 510 / rows)
    label(24, 615, f"Each square is one integration check · Source {revision()}", 11, "#aaaaaa")
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="630" viewBox="0 0 1000 630" '
            'role="img" aria-label="G-VISION engine status map"><rect width="1000" height="630" fill="#000000"/>'
            '<g font-family="Segoe UI,Arial,sans-serif">' + "\n".join(parts) + '</g></svg>\n')


def render():
    groups = load()["groups"]
    stats = counts(groups)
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
    label(28, 164, "Integrated workflows", 19, "#ffffff", 700)
    for x, status in [(720, "done"), (798, "partial"), (890, "planned")]:
        dot(x, 159, status)
        label(x + 10, 164, status.title(), 12)

    y = 182
    # Each row shares a height calculated from its actual wrapped labels.
    for start in range(0, len(groups), 3):
        row = groups[start:start + 3]
        cards = []
        for phase in row:
            entries = [(wrap(item["name"]), item["status"]) for item in phase["items"]]
            heading = wrap(phase["area"], 29)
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

    label(28, y + 20, f"Source revision {revision()} · Production integration checks", 11, "#aaaaaa")
    height = y + 36
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" '
            f'viewBox="0 0 1000 {height}" role="img" aria-label="G-VISION production integration">'
            f'<rect width="1000" height="{height}" rx="14" fill="#000000"/>'
            '<g font-family="Segoe UI,Arial,sans-serif">\n' + "\n".join(svg) + '\n</g></svg>\n')


if __name__ == "__main__":
    OUTPUT.write_text(render(), encoding="utf-8", newline="\n")
    OVERVIEW.write_text(render_map(), encoding="utf-8", newline="\n")
    phases, groups = inventory()
    (ROOT / "docs/PRODUCTION_ROADMAP.md").write_text(markdown(phases, groups), encoding="utf-8", newline="\n")
