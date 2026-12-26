# Development handover

Checkpoint: 2026-12-26 22:27 UTC

## Active release milestone

Phase 5, shared runtime. `gv-core` now owns renderer-independent scene documents, bounded GVSC encoding/decoding, shared hierarchy validation, and UI-independent visual-script playback. `gv-project` owns descriptor parsing, project creation, bounded startup-scene loading, guarded legacy descriptor migration, and returns the exact decoded startup document with its project root. Studio still owns renderer/backend checks, camera-count policy, asset validation, scene-file replacement, editor sessions, and the fixed-clock Play controller. There is no standalone player or complete export package yet.

## Repository and remote state

- Work is isolated in `C:\Users\0PercentHS\Desktop\G-VISION-shared-runtime` on `dev/shared-runtime-next`, based on `origin/main` at `2294aea3`.
- `fb5f0c0c` is pushed. PR #8 is open at that head: https://github.com/gvrx404/G-VISION-Engine-Official/pull/8 . It has not been merged. The latest check now has hosted CPU, both Ubuntu runs, both Windows runs, and one macOS run passing. The duplicate macOS run was cancelled at 15 minutes with no failed step; benchmark is skipped by workflow policy. These checks predate the local unpushed changes.
- Local follow-ups are uncommitted: an end-to-end invalid-hierarchy project regression, viewport extraction and scene/mesh batch conversion, common bounded mesh source decoding in `gv-assets`, project-contained asset resolution in `gv-project`, shared GVC cell decoding/mesh preparation in `gv-terrain`, and matching progress and handover records. The pushed commit contains the shared hierarchy validator and project-to-playback seam. This batch has completed local validation and is ready for the established hourly commit cadence; do not merge PR #8.
- The original `Desktop/G-VISION` worktree remains untouched, including its user files. Keep working only in the shared-runtime worktree.
- No remotes, credentials, repository permissions, or system settings were changed.

## Completed in this local batch

- Moved project descriptor, creation, open, and migration logic from the editor module into `crates/gv-project` and made Studio depend on it.
- Added shared bounded scene loading and validation before GVPJ1 migration. Invalid startup scenes now block project creation/open and cannot cause a migration backup or descriptor rewrite. Canonical path checks reject a startup scene that resolves outside the project root.
- Added `open_document`, so Studio consumes the exact scene document validated by `gv-project` without reopening the scene file.
- Added a headless integration regression that creates and reopens a project, then executes its startup `Start` emission action through the shared `gv-core` playback API. This confirms the project-to-runtime document seam; a standalone player window and renderer parity are still absent.
- Added core hierarchy validation for missing parents, cycles, duplicate IDs and invalid/composed transforms. Project creation/open now rejects malformed hierarchies before writing or migrating descriptors, and Studio applies the same check before installing a document.
- Added a project-level regression proving an orphaned startup object blocks both project creation and GVPJ1 migration without creating a project folder or descriptor backup.
- Extracted the self-contained offscreen GPU viewport into `crates/gv-viewport`; Studio now imports it as a workspace library, and its timestamp and GPU tests moved with it. This gives a future player a renderer-facing dependency without copying the Studio module.
- Exposed validated `SceneTransform` output from `gv-core::scene::scene_world_transforms` for shared editor/runtime scene preparation.
- Added `gv-viewport::document_box_instances` and `scene_box_instances`, converting validated scene hierarchy to renderer primitive instances and skipping mesh objects that require the mesh batch. Tests cover parent composition, material passthrough, mesh filtering, invalid parents/materials, and document input.
- Added `gv-viewport::append_mesh_instance` for bounded, validated mesh batch assembly. Studio's `MeshLibrary` now uses it, so runtime hosts can share vertex transform, object tint, PBR override, texture section range and index-offset logic rather than carrying another implementation.
- Added `gv-assets::mesh_loader` for bounded OBJ, glTF/GLB and GVM source reads plus common decoding and validation. Studio delegates these source meshes to it; GVC terrain cells now use the `gv-terrain::cell` codec and mesh builder. Unit tests cover all source families and malformed data.
- Added `gv-project::resolve_asset` for existing relative project assets, rejecting traversal and canonical paths outside the root; startup scene loading now uses the same path guard. Project tests cover a valid asset and traversal rejection.
- Added an editor/runtime hierarchy parity test using translated, rotated, non-uniformly scaled parent and child objects; the editor and `gv-core::scene_world_transforms` match position, rotation and scale.
- Replaced Studio export preflight's duplicate project-root canonicalization with `gv-project::resolve_asset`; its existing referenced/invalid/outside-project fixture still passes.
- Added a project integration test that opens a descriptor-selected scene, resolves and loads its OBJ through shared crates, and builds/asserts the resulting viewport mesh batch with authored transforms and PBR values.
- Added `gv-viewport::prepare_project_scene`, a reusable complete CPU render-preparation entry point for primitive and supported mesh references. It validates scene transforms, resolves through `gv-project`, decodes through `gv-assets`, caches at most 128 MiB/256 entries, and returns world-space primitive/mesh batches. The project integration test now exercises this API with duplicate mesh instances and section/index ranges.
- Expanded the project render-data integration test to combine a primitive with two mesh instances, assert transformed primitive/mesh data and reject a missing referenced asset with a diagnostic.
- Extended `gv-assets::mesh_loader` coverage to decode glTF and cooked GVM as well as OBJ; focused loader tests now report 3 passed.
- Moved the GVC codec and terrain/voxel mesh construction into `gv-terrain::cell`; Studio keeps its `Cell` API as a wrapper over that shared engine implementation. `prepare_project_scene` now decodes GVC references too, verified alongside OBJ instances in the project integration test.
- Moved the migration/open unit tests with the service and added a regression for invalid scene creation and invalid legacy migration.
- Updated `docs/ENGINE_INTEGRATION.md`, `tools/progress/integration.json`, and regenerated `progress-data.json` and `progress.html`.

## Verification on Windows

- `cargo fmt --all -- --check` passed.
- `git diff --check` passed.
- Progress publisher Python suite: 9 passed.
- `cargo check --locked --workspace --all-targets` passed.
- `cargo clippy --locked --workspace --all-targets -- -D warnings` passed.
- `cargo test --locked --workspace --all-targets --quiet` passed after shared GVC decoding and project render preparation; GPU-adapter and platform-conditional cases were ignored by their conditions.
- After viewport extraction: workspace all-target check, Clippy and tests passed; `gv-viewport`: 1 passed, 2 GPU-only ignored; Studio: 89 passed; `gv-project`: 7 passed; fresh-process project reopen: 3 passed.
- `cargo doc --locked -p gv-project --no-deps` and release Studio `--smoke` passed.
- Shared viewport tests: 7 passed, 2 GPU-adapter tests ignored. `gv-assets::mesh_loader` focused tests: 3 passed. `gv-project`: 7 passed. Studio unit tests: 90 passed. Project reopen/render-data integration tests: 4 passed. Workspace all-target tests passed; two viewport GPU-adapter tests and platform-conditional tests were ignored by their conditions. Formatting and Clippy with warnings denied passed. Release Studio `--smoke` passed after the shared GVC changes. Progress publisher suite: 9 passed. `git diff --check` passed; only line-ending notices were emitted.
- GPU-only tests were not exercised because no adapter is available locally. Hosted platform checks apply only to the pushed commit, not this local head.

## Next work, in order

1. Add a standalone host that consumes `OpenedProject`, calls shared project render preparation, and executes shared playback without Studio widget state.
2. Add clean-process parity tests against Studio before claiming player readiness.
3. Add reproducible cooking/export packaging and clean-process tests after the player host exists.
4. Commit the validated local work to `dev/shared-runtime-next`, push to update PR #8, then check its fresh hosted CI. Do not merge.

Release blockers: no independent player, complete deterministic export, Studio/player parity evidence, or release qualification. The native Jolt source directories are not configured locally (`JOLT_SOURCE_DIR` and `RECAST_SOURCE_DIR`); do not fetch external engine sources to work around that. Native contact callbacks for visual-script contacts also remain unintegrated.
