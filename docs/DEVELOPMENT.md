# Development standards

- Rust 2021, stable toolchain, `rustfmt`, `clippy -D warnings` in CI.
- No unsafe code outside `*-sys` and the smallest wrapper module that documents invariants.
- No per-frame allocation in simulation hot paths; use fixed-capacity queues after profiling.
- Headless server builds must not depend on windowing, GPU, audio, or editor crates.
- Tests cover deterministic state transitions, snapshot restore, serialization, and failure paths.
- Native dependencies are pinned by commit, not floating branches.

