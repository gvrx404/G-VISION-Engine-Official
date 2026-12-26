# Development handover

Checkpoint: 2026-12-26 20:15 UTC

## Active release milestone

Phase 5, shared runtime. Studio has shared scene object, camera, and script-program data in `gv-core`; the bounded GVSC object-record codec is shared too. Studio still owns outer scene/light document parsing, project persistence, hierarchy validation, and the Play session controller. There is no independent player or complete game export yet.

## Repository state

- `main` is at `0c0cefd7` (`Update engine progress panel [skip ci]`).
- PR #5, missing project mesh repair, merged at `b273e609`.
- PR #6, safe GVPJ1-to-GVPJ2 project descriptor migration, merged at `1a85c720`. One full macOS/Linux/Windows CI run passed; a duplicate macOS run was canceled.
- PR #7, shared scene runtime data and object records, is open on `dev/shared-scene-runtime` at `177f5b2d` before syncing PR #6. Its hosted platform checks are running.
- The original `Desktop/G-VISION` worktree remains untouched and has user changes/untracked scene and camera files. Continue in the isolated PR worktrees.

## Verified locally on Windows

- `cargo fmt --all -- --check`
- `cargo check --locked --workspace --all-targets`
- `cargo test --locked --workspace --all-targets`: 1,109 passed, 80 ignored, 0 failed
- `cargo clippy --locked --workspace --all-targets -- -D warnings`
- Studio tests: 91 passed, 2 GPU-only ignored on PR #7's integrated source; 94 passed, 2 GPU-only ignored on PR #6's source
- `cargo test --locked -p gv-editor --test project_reopen`: 3 passed
- Progress Python suite: 9 passed
- Renderer `world-partition`: 90 passed, 75 GPU-dependent ignored
- Renderer `gameplay-lod`: 73 passed, 75 GPU-dependent ignored; feature clippy passed
- Gameplay `streamed-collision`: 81 passed
- Gameplay `async-streamed-collision`: 81 passed; feature clippy passed

GPU-dependent tests were not exercised because this environment has no GPU adapter. Hosted Linux/macOS/Windows jobs remain the platform verification source.

## Next steps

1. Finish syncing PR #7 with merged descriptor migration and the latest main; preserve migration, mesh-repair, and shared-scene evidence together.
2. Rerun the integrated workspace validation and refresh PR #7 CI; merge only after its current checks pass.
3. Continue Phase 5 by extracting the outer scene document and persistence/runtime boundary from Studio into shared runtime-facing services; retain Studio hierarchy checks at the host boundary.
4. Add an independent Windows player and compare its scene execution with Studio before claiming export readiness.

## Remaining release blockers

Outer scene document codec and session controller remain editor-owned; there is no independent player, deterministic complete export, or Studio-versus-player parity evidence. Native Jolt contact callbacks are also not integrated for script contacts.
