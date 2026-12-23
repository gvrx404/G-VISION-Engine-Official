"""Build the static GitHub Pages dashboard and its repository copy."""
import json
import shutil
from pathlib import Path
from server import snapshot

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SITE = ROOT / ".pages"


def main():
    page = (HERE / "index.html").read_text(encoding="utf-8")
    page = page.replace('href="/dashboard.css"', 'href="./tools/progress/dashboard.css"')
    page = page.replace('src="/dashboard.js"', 'src="./tools/progress/dashboard.js"')
    page = page.replace('src="/g-vision-logo.png"', 'src="./assets/g-vision-logo.png"')
    page = page.replace("A live view of the engine's development milestones.",
                        "Published progress from the latest repository update.")
    page = page.replace("Local read-only dashboard · Refreshes every 10 seconds",
                        "Repository dashboard · Updated after pushes to main")
    page = page.replace("</head>", "<script>window.GVISION_STATIC = true;</script>\n</head>")
    data = snapshot(published=True)
    data["dirty"] = False
    encoded = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    # Embed a published snapshot so the repository HTML changes with each
    # engine revision and can render even if the JSON request fails.
    embedded = json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace("<", chr(92) + "u003c")
    page = page.replace("</head>", f'<script id="published-snapshot" type="application/json">{embedded}</script>\n</head>')
    (ROOT / "progress.html").write_text(page, encoding="utf-8", newline="\n")
    (ROOT / "progress-data.json").write_text(encoded, encoding="utf-8", newline="\n")
    SITE.mkdir(exist_ok=True)
    for name in ("progress.html", "progress-data.json", "history.html", "history.json", "tools/progress/dashboard.css",
                 "tools/progress/dashboard.js", "assets/g-vision-logo.png"):
        dest = SITE / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    (SITE / "index.html").write_text(
        '<!doctype html><meta http-equiv="refresh" content="0;url=progress.html">'
        '<a href="progress.html">Open G-VISION progress</a>', encoding="utf-8"
    )


if __name__ == "__main__":
    main()
