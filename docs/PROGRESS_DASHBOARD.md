# Engine Observatory

The GitHub README displays [the generated progress panel](progress-status.svg). The Progress publisher workflow updates it after pushes to `main`. Run `python tools/progress/render_status.py` to regenerate it locally. The workflow needs permission to write repository contents and may require an exception if branch protection blocks bot pushes.

Run from the workspace root with Python 3 and Git installed.

```powershell
python tools/progress/server.py
```

Open [the local dashboard](http://127.0.0.1:4173/). Use `--port 4180` to choose another port. Stop the server with Ctrl+C.

The dashboard polls every ten seconds for the current Git branch, working tree state, recent commits and milestone data. Edit `tools/progress/milestones.json` for prototype milestones and `tools/progress/backlog.txt` for production tasks. Prefix reviewed tasks with `[x]` for done or `[~]` for partial. A missing prototype evidence file downgrades its milestone to planned. File presence alone does not verify functionality.

The completion percentage counts completed prototype milestones and production tasks divided by all tracked items. Partial work is displayed separately. The inventory mixes milestone sizes and does not measure parity with Unreal Engine. The publisher regenerates the detailed production roadmap alongside the SVG panel.

The server binds to loopback and exposes read-only data. GitHub Actions updates the repository dashboard after pushes to `main` and uploads a downloadable dashboard artifact. The page refreshes its snapshot every ten seconds when served over HTTP. Neither dashboard executes builds.
