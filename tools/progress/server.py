"""Local read-only G-VISION progress dashboard. Run with Python 3."""
import argparse
import json
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from roadmap import load, summary

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

# Display names for older revisions whose subjects reference asset sources.
DISPLAY_SUBJECTS = {
    "7cb84ac": "Add simplified grass with PBR maps",
    "ba482ff": "Integrate sky and island lighting",
    "a167583": "Add wind animated island foliage and ferns",
}


def git(*args):
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=4, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def load_milestones(filename):
    items = json.loads((HERE / filename).read_text(encoding="utf-8"))
    for item in items:
        name = item.get("name")
        if not isinstance(name, str) or not 1 <= len(name) <= 200:
            raise ValueError(f"Invalid milestone name in {filename}")
    return items


GENERATED_PATHS = (
    "docs/progress-status.svg", "docs/progress-overview.svg", "docs/PRODUCTION_ROADMAP.md",
    "progress.html", "progress-data.json", "history.html", "history.json",
)


def snapshot(published=False):
    phases, groups = load()
    commits = []
    log_args = ["log", "-8", "--format=%h%x1f%s%x1f%aI"]
    if published:
        log_args += ["--", ".", *[f":(exclude){path}" for path in GENERATED_PATHS]]
    for line in git(*log_args).splitlines():
        parts = line.split("\x1f")
        if len(parts) == 3:
            parts[1] = DISPLAY_SUBJECTS.get(parts[0], parts[1])
            commits.append(dict(zip(("hash", "subject", "date"), parts)))
    return {
        "cowtLighting": load_milestones("cowt_lighting.json"),
        "cowtAtmosphere": load_milestones("cowt_atmosphere.json"),
        "cowtWorld": load_milestones("cowt_world.json"),
        "phases": phases, "roadmap": summary(phases, groups), "commits": commits,
        "groups": groups,
        "branch": git("branch", "--show-current") or "unknown",
        "dirty": bool(git("status", "--porcelain")),
        "head": (commits[0]["hash"] if published and commits else git("rev-parse", "--short", "HEAD")) or "no commits",
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        try:
            if path == "/api/progress":
                data, mime = json.dumps(snapshot()).encode(), "application/json"
            elif path == "/history.html":
                data, mime = (ROOT / "history.html").read_bytes(), "text/html; charset=utf-8"
            elif path == "/g-vision-logo.png":
                data, mime = (ROOT / "assets/g-vision-logo.png").read_bytes(), "image/png"
            elif path in ("/", "/dashboard.css", "/dashboard.js"):
                filename, mime = {
                    "/": ("index.html", "text/html; charset=utf-8"),
                    "/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
                    "/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8"),
                }[path]
                data = (HERE / filename).read_bytes()
            else:
                self.send_error(404)
                return
        except (OSError, ValueError, KeyError):
            self.send_error(500, "Unable to read progress data")
            return
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=4173)
    args = parser.parse_args()
    print(f"G-VISION progress dashboard at http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
