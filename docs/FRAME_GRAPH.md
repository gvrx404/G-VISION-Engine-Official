# Frame graph compilation

The compiler accepts single-assignment resources and passes with explicit read and write sets. It validates resource references, rejects multiple writers and cycles, orders producers before consumers and assigns compatible transient resources to reusable slots when their lifetimes do not overlap.

Run `cargo run --locked --release -p gv-render --example frame_graph` for the 32-pass compilation benchmark. Run `cargo test --locked -p gv-render` for validation tests.

Imported resources remain externally owned. Resource classes must encode backend compatibility, including format and usage. The forward renderer executes its built-in passes in the compiled dependency order. Its schedule uses logical resource tokens and is cached after compilation. The GPU API manages resource transitions. The forward renderer allocates its HDR and depth attachments through the texture pool when creating or resizing targets.

## Transient buffers

`TransientBuffers::prepare` allocates GPU buffers for compiled slots and reuses them when descriptors and usages match on the same device. Resource lookup maps disjoint lifetimes to the same buffer. Imported resources remain caller-owned. The pool supports buffers and excludes mapped usages.

Run `cargo test --locked -p gv-render-wgpu --lib aliases_disjoint_buffers_and_reuses_allocations -- --ignored` for GPU copy and alias validation. Run `cargo run --locked --release -p gv-render-wgpu --example transient_buffers` for the reuse benchmark.

## Transient textures

`TransientTextures` maps compatible single-sample 2D texture classes to graph slots. The forward renderer uses the pool for HDR and depth targets. The current attachment graph tracks the lifetime of the HDR attachment across the sprite pass, which loads and updates it in place.

Run `cargo test --locked -p gv-render-wgpu --lib aliases_disjoint_textures -- --ignored` for GPU alias validation. Run `cargo run --locked --release -p gv-render-wgpu --example transient_textures` for the reuse benchmark.

Asynchronous queues remain outside the pool. The GPU API exposes a single submission queue here.
