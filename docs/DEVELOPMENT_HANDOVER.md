# Development handover

Checkpoint: 2026-12-27 00:27 UTC

## Active milestone

Phase 5, shared runtime and first project package. Default Studio Play and `gv-player` use `gv_runtime::PlaySession` for script execution, fixed-step box physics, input/contact events, pose synchronization, and visual-script debug state. A first same-host project-plus-player directory package is implemented and tested. This is progress toward an integrated build, not a release-ready engine. Studio native Jolt remains separate; interactive player window validation, full backend parity, deterministic cooking, clean-machine install validation and release qualification remain open.

## Repository state

- Worktree: `C:\Users\0PercentHS\Desktop\G-VISION-shared-runtime`, branch `dev/shared-runtime-next`. The original `Desktop\G-VISION` worktree remains untouched.
- Existing remote and PR #8 remain unchanged: `https://github.com/gvrx404/G-VISION-Engine-Official.git`, https://github.com/gvrx404/G-VISION-Engine-Official/pull/8 . Latest pushed commit `ac5fdce1` was created and pushed as `gvrx404`; PR remains open and unmerged. Shared asset validation and package work below are local and uncommitted.
- CI run `52024844340` for `ac5fdce1`: Ubuntu and Windows passed; its first macOS attempt was cancelled at the 15-minute job limit. A separate run `52024848809` for the same head passed all three OS jobs. The failed macOS job from `52024844340` is being rerun (`queued`) to clear the stale failed PR check. The local package changes are not included in those runs.
- Keep the existing remote, identity and PR. Preserve the roughly hourly commit cadence; no new commit is due before about 00:27 UTC. Do not merge.

## Completed in this local batch

- Added shared `gv-project::validate_scene_assets`, which validates each unique referenced mesh using project-contained resolution and bounded shared mesh/terrain decoders, checks local glTF buffer/image sidecars, then returns stable aggregated issues. Player open, `--check-project`, and package startup use this check.
- Extended the same preflight to identify missing and out-of-project glTF buffer/image sidecars before package publication. A regression test uses an external-buffer glTF with a missing local dependency.
- Made shared OBJ/glTF/GLB/GVM loader extension matching case-insensitive and covered both decoder and file-loading paths, avoiding platform-dependent project mesh failures.
- Added `gv-project::open_document_readonly` and switched Player validation/package paths to it, preventing inspection and packaging from migrating a source project descriptor. Regression coverage confirms a valid legacy descriptor and backup state remain untouched.
- Added `gv-player --package <project-folder> <new-output-folder>`. It validates the project and render preparation, bounds project copy size, rejects symlinks/special files and destinations inside the source project, stages a complete project plus current player executable, validates the staged project again, and publishes to a previously unused destination by same-parent directory rename.
- Added sorted `PACKAGE.json` inventory generation to the staged package. Every shipped file records its relative path, byte count and SHA-256 digest. `gv-player --verify-package <package-folder>` validates schema, bounded inventory size, exact file set, sizes and digests; both modified and unlisted files are rejected. The copied player verifies its own package in the clean-process integration test.
- Package tests cover success, existing-output preservation, invalid mesh rejection, nested-output rejection, strict CLI argument count, and a clean child process launching the copied executable against a copied legacy project containing valid OBJ geometry, with an empty inherited environment. The original legacy descriptor remains untouched.
- Documented the current package boundary and updated the roadmap evidence. It is not deterministic asset cooking, dependency-minimized, installer-backed or clean-machine-qualified.
- The production tracker now records 13 complete, 8 partial and 15 planned checks (previously 13 complete, 5 partial and 18 planned); the three moved checks are runtime asset validation, initial packaging/cooking, and clean-process portability evidence. The latter two remain partial by design.

## Verification

- `cargo fmt --all -- --check` passed.
- `cargo test --locked --workspace --all-targets --quiet` passed after package inventory support. GPU-specific ignored tests remain ignored by this command; the workspace output included 74 ignored editor/GPU cases. All five package unit tests passed after the final bounded-read review.
- `cargo clippy --locked --workspace --all-targets -- -D warnings` passed after package inventory support; focused Player clippy passed after the final bounded-read review. Release builds passed for both `gv-player` and `gv-studio`; `target/release/gv-studio.exe --smoke` exited successfully.
- Progress publisher tests passed (9); `python tools/progress/build_site.py` regenerated the progress page; `git diff --check` passed.
- Focused `gv-project`/`gv-player` suites passed. `gv-project`: 10 passed; Player unit tests: 6 passed, 1 GPU test ignored; Player startup integration tests: 3 passed, including running the copied executable against a legacy project with `--check-project` under an empty environment.
- Focused Player run after package inventory support: 7 unit tests passed, 1 GPU test ignored; all 3 startup integration tests passed, including `--verify-package` on the copied executable. The new malformed traversal-path regression passed separately.
- Native-feature Studio build remains blocked by absent/invalid configured Jolt/Recast source directories. No sources, remotes, credentials or system settings were changed.

## Ordered next work

1. Inspect the remaining native Jolt integration path and identify whether shared backend extraction can be done independently of unavailable native source. Preserve the current backend and contact limitations in the meantime.
2. Exercise a real interactive player window and compare scene, input, script and physics behavior with Studio; the existing adapter test submits an offscreen frame only.
3. Extend export validation to report the full referenced-asset dependency set, then define deterministic cooked output; the SHA-256 package inventory now verifies copied file integrity but does not provide deterministic cooking.
4. Add animation/audio runtime integration, then validate a copied package on a clean Windows install before claiming portability.
5. At the agreed commit interval, review the complete diff, commit as `gvrx404`, push the existing branch to update PR #8, and inspect fresh checks. Never merge.

Meshes remain static in the player's current box-backend path. The engine is not release-qualified.
