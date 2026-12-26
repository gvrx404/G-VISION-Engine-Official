# Development handover

Checkpoint: 2026-12-26 21:26 UTC

## Active release milestone

Phase 5, shared runtime. `gv-core` now owns renderer-independent scene documents, bounded GVSC encoding/decoding, shared hierarchy validation, and UI-independent visual-script playback. `gv-project` owns descriptor parsing, project creation, bounded startup-scene loading, guarded legacy descriptor migration, and returns the exact decoded startup document with its project root. Studio still owns renderer/backend checks, camera-count policy, asset validation, scene-file replacement, editor sessions, and the fixed-clock Play controller. There is no standalone player or complete export package yet.

## Repository and remote state

- Work is isolated in `C:\Users\0PercentHS\Desktop\G-VISION-shared-runtime` on `dev/shared-runtime-next`, based on `origin/main` at `2294aea3`.
- `cdeee115` is pushed. PR #8 is open at that commit: https://github.com/gvrx404/G-VISION-Engine-Official/pull/8 . It has not been merged. The latest hosted CPU and macOS/Linux/Windows checks for that head passed; local work described below has not been pushed or checked by hosted CI yet.
- The current local changes include shared scene codec/playback extraction and the new `gv-project` crate. These changes are uncommitted. Continue the established hourly commit cadence; do not merge PR #8.
- The original `Desktop/G-VISION` worktree remains untouched, including its user files. Keep working only in the shared-runtime worktree.
- No remotes, credentials, repository permissions, or system settings were changed.

## Completed in this local batch

- Moved project descriptor, creation, open, and migration logic from the editor module into `crates/gv-project` and made Studio depend on it.
- Added shared bounded scene loading and validation before GVPJ1 migration. Invalid startup scenes now block project creation/open and cannot cause a migration backup or descriptor rewrite. Canonical path checks reject a startup scene that resolves outside the project root.
- Added `open_document`, so Studio consumes the exact scene document validated by `gv-project` without reopening the scene file.
- Added a headless integration regression that creates and reopens a project, then executes its startup `Start` emission action through the shared `gv-core` playback API. This confirms the project-to-runtime document seam; a standalone player window and renderer parity are still absent.
- Added core hierarchy validation for missing parents, cycles, duplicate IDs and invalid/composed transforms. Project creation/open now rejects malformed hierarchies before writing or migrating descriptors, and Studio applies the same check before installing a document.
- Moved the migration/open unit tests with the service and added a regression for invalid scene creation and invalid legacy migration.
- Updated `docs/ENGINE_INTEGRATION.md`, `tools/progress/integration.json`, and regenerated `progress-data.json` and `progress.html`.

## Verification on Windows

- `cargo fmt --all -- --check` passed.
- `git diff --check` passed.
- Progress publisher Python suite: 9 passed.
- `cargo check --locked --workspace --all-targets` passed.
- `cargo clippy --locked --workspace --all-targets -- -D warnings` passed.
- `cargo test --locked --workspace --all-targets` passed after project validation, shared hierarchy validation, and Studio’s `open_document` integration.
- Focused `gv-core` hierarchy regression: passed; `gv-project`: 6 passed; Studio: 90 passed, 2 GPU-only ignored; fresh-process project reopen: 3 passed.
- `cargo doc --locked -p gv-project --no-deps` and release Studio `--smoke` passed.
- GPU-only tests were not exercised because no adapter is available locally. Hosted platform checks apply only to the pushed commit, not this local head.

## Next work, in order

1. Inspect and finish the shared runtime boundary: have one host load a validated project document and execute the same shared playback path without Studio widget state.
2. Define a minimal standalone player host that reuses project loading, scene decoding, asset-root rules, and runtime playback; add parity tests against Studio before claiming player readiness.
3. Move only session policy that can be shared cleanly; retain backend-specific and editor-only responsibilities in Studio.
4. Add reproducible cooking/export packaging and clean-process tests after the player host exists.
5. At the next hourly commit checkpoint, commit the validated local work to `dev/shared-runtime-next`, push to update PR #8, then check its fresh hosted CI. Do not merge.

Release blockers: no independent player, complete deterministic export, Studio/player parity evidence, or release qualification. The native Jolt source directories are not configured locally (`JOLT_SOURCE_DIR` and `RECAST_SOURCE_DIR`); do not fetch external engine sources to work around that. Native contact callbacks for visual-script contacts also remain unintegrated.
