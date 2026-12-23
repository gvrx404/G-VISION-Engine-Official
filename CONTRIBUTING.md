# Contributing to G-VISION

Use stable Rust, Git and the host linker. Start with [the README](README.md). Keep application dependencies out of the simulation crates. The headless executable must build with `cargo build --locked -p gv-net --bin gv-server` and only simulation dependencies.

## Before submitting

1. Run `cargo fmt --all -- --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings` and `cargo test --locked --workspace --all-targets`.
2. For native code, follow [the pinned build guide](docs/NATIVE_INTEGRATIONS.md), then rerun with `--all-features`. Review generated declarations against the C headers. Document ownership, input length bounds and failure handling at each unsafe call.
3. For renderer changes, run the GPU readback test, then run the Switchyard smoke check. Compare the menu and gameplay captures. Check resizing, minimizing, focus changes and input release on an interactive machine.
4. For gameplay changes, keep movement and hit tests independent of frame rate. Add a fixed input sequence that demonstrates the expected result. Update the round completion tests when changing cover or spawn positions.
5. For performance changes, attach the command, platform, configuration and sample size. Report frame or tick percentiles and missed deadlines. Separate short loopback results from complete gameplay measurements.

## Repository boundaries

- Change the renderer in `gv-render-wgpu` and the backend contract in `gv-render`. Keep sample HUD and example-specific assets under `examples/switchyard`.
- Keep numerical geometry and data layout in `gv-terrain` and `gv-voxel`. Use the editor for interaction and history.
- The generated `target` files and local third-party checkouts are disposable. Keep hand-authored assets and editor saves elsewhere.
- Never commit sign-in data or private replay files. Preserve upstream copyright and licensing notices. Document changes to native revisions, including any extra test assets.
- Describe the user-visible change, checks run, platform limitations and any file format migrations in your review request.
