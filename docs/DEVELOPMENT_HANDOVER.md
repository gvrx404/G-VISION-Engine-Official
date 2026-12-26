# Development handover

Checkpoint: 2026-12-26 23:23 UTC

## Active milestone

Phase 5, shared runtime integration. The default Studio play path and `gv-player` now use `gv_runtime::PlaySession` for scene scripts, fixed-step box physics, input/contact events, pose synchronization, and visual-script debug state. This is integration progress, not a release-ready engine. Native Jolt is still editor-owned and not parity-tested. GPU-adapter rendering, package cooking, install validation, and release qualification remain open.

## Repository state

- Worktree: `C:\Users\0PercentHS\Desktop\G-VISION-shared-runtime`, branch `dev/shared-runtime-next`. The original `Desktop\G-VISION` worktree remains untouched.
- Existing remote: `https://github.com/gvrx404/G-VISION-Engine-Official.git`. PR #8 remains open and unmerged: https://github.com/gvrx404/G-VISION-Engine-Official/pull/8 . Latest pushed commit is `05f32b1d` by `gvrx404`; all current work is local and uncommitted.
- Hosted checks for that pushed commit: CPU, Ubuntu, and Windows jobs passed. Both macOS jobs were cancelled at 15 minutes before executing steps; benchmark was skipped by workflow policy. No fresh hosted CI has run for current local changes.
- Keep existing remotes, identity and PR. Commit as `gvrx404`, follow the agreed roughly hourly cadence, and do not merge.

## Completed in the current local batch

- Added `gv-runtime::PlaySession` breakpoint inspection and controls (set/query breakpoint, pause location, node step, hit counts, variables, branch result, resume and tick count). Runtime regression coverage verifies a breakpoint does not advance physics and node stepping resumes the same script tick.
- Migrated default Studio Play, fixed-step updates, Space/contact dispatch, physics and pose synchronization to `PlaySession`. The visual-script editor now accepts runtime playback state, so graph breakpoint and step controls inspect the same session that advances the scene.
- Kept the native Jolt Studio path on its previous implementation behind its feature flag; it does not use the shared session yet.
- Moved invalid impulse-target rejection into runtime session startup. Static and mesh bodies cannot accidentally begin a session that will fail on its first impulse.
- Added an ignored adapter-backed player test that opens a temporary project, initializes the player viewport and submits a frame. It passed on the local GPU adapter. This covers offscreen rendering, not interactive window input.
- Added a dependency-free PlaySession CPU benchmark: 128 primitive bodies, each with one bounded `FixedUpdate` emission, over 4,096 fixed ticks. Latest host measurement: about 14.5 µs/tick. It is a smoke baseline, not a release performance claim.
- Added a deterministic replay regression: two identical scripted PlaySessions receive the same queued input and 128 fixed steps, then compare object transforms and body state exactly.
- Updated integration documentation and the partial runtime progress evidence. No release-completion claim was added.

## Verification

- `cargo fmt --all -- --check` passed.
- Full `cargo test --locked --workspace --all-targets --quiet` passed after the player project-to-runtime integration. Studio: 90 passed; runtime now has 7 passing tests; 74 tests elsewhere were intentionally ignored by their suites. The deterministic runtime test was run separately after that full pass and passed.
- `cargo clippy --locked -p gv-runtime -p gv-player -p gv-core -p gv-viewport -p gv-editor --all-targets -- -D warnings` passed.
- Progress publisher tests passed: 9 passed. Progress pages were regenerated from `tools/progress/integration.json`; `git diff --check` passes. Git emitted only line-ending conversion notices.
- `cargo build --locked --release -p gv-editor --bin gv-studio -p gv-player --bins` passed, and release `gv-studio.exe --smoke` exited successfully. The separate adapter-backed test verifies offscreen player rendering, not the interactive window.
- `cargo test --locked -p gv-viewport -- --ignored` passed both viewport GPU tests; the player-specific ignored GPU frame test also passed. The player window itself was not opened or input-tested.
- `cargo bench --locked -p gv-runtime --bench play_session` passed: 4,096 ticks / 128 primitive bodies with one `FixedUpdate` action each, 59.5 ms total (about 14.5 µs/tick). This is not representative of a full game.
- `cargo check --locked -p gv-editor --bin gv-studio --features native` is blocked because required external Jolt and Recast source directories are not present/configured. The build scripts report invalid directory paths. No sources were downloaded or system settings changed.
- No adapter-backed `gv-player` window render has been verified.

## Next steps

1. Implement native Jolt behind the shared PlaySession while preserving its collision/contact semantics. Native feature compilation is currently blocked by absent Jolt and Recast source directories.
2. Verify player camera controls and actual rendering on an available WGPU adapter; add focused Studio/player parity evidence.
3. Continue into animation/audio runtime integration and deterministic cooking/export.
4. Inspect the full diff for accidental unrelated edits. Around the hourly checkpoint, commit with the configured `gvrx404` identity, push the existing branch to update PR #8, then inspect fresh hosted checks. Do not merge.

Meshes remain static in the player's current box-backend path. The engine is not release-qualified.
