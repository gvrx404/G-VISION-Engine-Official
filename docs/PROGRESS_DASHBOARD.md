# Engine Observatory

The GitHub README displays [the generated progress panel](progress-status.svg). The Progress publisher workflow updates it after pushes to `main`. Run `python tools/progress/render_status.py` to regenerate it locally. The workflow needs permission to write repository contents and may require an exception if branch protection blocks bot pushes.

Run from the workspace root with Python 3 and Git installed.

```powershell
python tools/progress/server.py
```

Open [the local dashboard](http://127.0.0.1:4173/). Use `--port 4180` to choose another port. Stop the server with Ctrl+C.

The dashboard refreshes every ten seconds. The README, dashboard and history use [integration.json](../tools/progress/integration.json). Each stable ID represents an observable acceptance check in the [engine plan](ENGINE_INTEGRATION.md). Gray means unverified or pending, yellow means partly integrated and green means the stated check passed. The percentage divides passed checks by total checks. It measures the scope of the first integrated build. It cannot predict delivery dates or overall engine quality.

Each active entry requires a verification note and repository evidence paths. Review the test output before changing its status. The publisher checks the manifest structure and file presence only. Reopen a check if its workflow regresses. The subsystem inventory, earlier milestones and research records remain engineering references outside the score.

The first commit of a new integration series starts a new history. The generator follows first-parent changes to the integration manifest and stops at the prior series. The history page keeps the final revision on each UTC day that changed the manifest. Regenerating the page or pushing unrelated code cannot repopulate the prior series. Keep the series identifier stable during normal development.

Run `python -m unittest discover -s tools/progress` and `python tools/progress/validate_milestones.py` before publishing. The workflow runs `render_status.py`, `history.py` and `build_site.py` in that order. The local dashboard shows working changes. History reflects committed checks.

The server binds to loopback and exposes read-only data. GitHub Actions updates the repository dashboard after pushes to `main` and uploads a downloadable dashboard artifact. The page refreshes its snapshot every ten seconds when served over HTTP. Neither dashboard executes builds.
