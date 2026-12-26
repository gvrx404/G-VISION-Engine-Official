# Development handover

Checkpoint: 2026-12-26 20:25 UTC

## Active release milestone

Phase 5, shared runtime. `gv-core` now owns a shared `SceneDocument` with objects, cameras, programs, and renderer-independent lighting settings; the bounded GVSC object-record codec is shared too. Studio still owns outer scene-file encoding/validation, project persistence, hierarchy validation, and the Play session controller. There is no independent player or complete game export yet.

## Repository state

- `main` is at `2294aea3` (`Update engine progress panel [skip ci]`).
- PR #5, missing project mesh repair, merged at `b273e609`.
- PR #6, safe GVPJ1-to-GVPJ2 project descriptor migration, merged at `1a85c720`. One full macOS/Linux/Windows CI run passed; a duplicate macOS run was canceled.
- PR #7, shared scene runtime data and object records, merged at `07310591`. Main CI run `52003122999` is still in progress; Windows and macOS are running the renderer feature suites, Linux is at the same stage. Earlier CI steps passed on all three platforms.
- Current branch: `dev/shared-runtime-next`, based on `origin/main` at `2294aea3`; SceneDocument changes are local and uncommitted.
- The original `Desktop/G-VISION` worktree remains untouched and has user changes/untracked scene and camera files. Continue in the isolated runtime worktree.

## Verified locally on Windows

- `cargo fmt --all -- --check`
- `cargo check --locked --workspace --all-targets`
- `cargo test --locked --workspace --all-targets`: 1,114 passed, 80 ignored, 0 failed with the current SceneDocument data-model change
- `cargo clippy --locked --workspace --all-targets -- -D warnings`
- `cargo test --locked -p gv-core` (71 passed), Studio tests (94 passed, 2 GPU-only ignored), and project reopen (3 passed)
- Workspace all-target check and workspace Clippy passed
- Release Studio build and `--smoke` launch passed; smoke process exited successfully
- `cargo test --locked -p gv-editor --test project_reopen`: 3 passed
- Progress Python suite: 9 passed
- Renderer `world-partition`: 90 passed, 75 GPU-dependent ignored
- Renderer `gameplay-lod`: 73 passed, 75 GPU-dependent ignored; feature clippy passed
- Gameplay `streamed-collision`: 81 passed
- Gameplay `async-streamed-collision`: 81 passed; feature clippy passed

GPU-dependent tests were not exercised because this environment has no GPU adapter. Hosted Linux/macOS/Windows jobs remain the platform verification source.

## Next steps

1. Commit and push the shared SceneDocument data-model change with updated progress evidence.
2. Move outer scene document encoding/validation into `gv-core` while retaining Studio hierarchy checks at the host boundary; preserve legacy scene compatibility.
3. Add an independent Windows player and compare its scene execution with Studio before claiming export readiness.

## Remaining release blockers

Outer scene document codec and session controller remain editor-owned; there is no independent player, deterministic complete export, or Studio-versus-player parity evidence. Native Jolt contact callbacks are also not integrated for script contacts.
