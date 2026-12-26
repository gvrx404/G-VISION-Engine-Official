# Frame graph compilation

The compiler accepts single-assignment resources and passes with explicit read and write sets. It validates resource references, rejects multiple writers and cycles, orders producers before consumers and assigns compatible transient resources to reusable slots when their lifetimes do not overlap.

Run `cargo run --locked --release -p gv-render --example frame_graph` for the 32-pass compilation benchmark. Run `cargo test --locked -p gv-render` for validation tests.

Imported resources remain externally owned. Resource classes must encode backend compatibility, including format and usage. The forward renderer executes its built-in passes in the compiled dependency order. Its schedule uses logical resource tokens and is cached after compilation. The GPU API manages resource transitions. The forward renderer allocates its HDR and depth attachments through the texture pool when creating or resizing targets.

## Transient buffers

`TransientBuffers::prepare` allocates GPU buffers for compiled slots and reuses them when descriptors and usages match on the same device. Resource lookup maps disjoint lifetimes to the same buffer. Imported resources remain caller-owned. The pool supports buffers and excludes mapped usages. A local RTX 3050 run reused 2 slots over 10,000 prepares in 7.119 ms; this measures descriptor reuse and excludes frame rendering and driver allocation overhead ([result](../benchmarks/results/transient-buffers-rtx3050.json)).

Run `cargo test --locked -p gv-render-wgpu --lib aliases_disjoint_buffers_and_reuses_allocations -- --ignored` for GPU copy and alias validation. Run `cargo run --locked --release -p gv-render-wgpu --example transient_buffers` for the reuse benchmark.

## Transient textures

`TransientTextures` maps compatible single-sample 2D texture classes to graph slots. The forward renderer uses the pool for HDR and depth targets. The current attachment graph tracks the lifetime of the HDR attachment across the sprite pass, which loads and updates it in place.

Attachment byte estimates come from each texture format's block dimensions and copy size. `ForwardRenderer::screen_attachment_memory` reports a checked per-group estimate for HDR, depth, encoded surface, motion, half-resolution bloom, AO, reflections, and temporal history and resolve; `screen_attachment_memory_for_resolution` estimates another size without allocating it. Disabled screen effects keep 1×1 fallback targets; enabling an effect allocates its full-resolution targets, and disabling it releases them. `attachment_pool_bytes` reports the same total and retains its legacy name for API compatibility. `attachment_budget_remaining` reports headroom against this live screen-target estimate, and the optional budget rejects a resize or effect enable before replacing targets. Estimates exclude backend padding, allocator overhead, swapchain storage, and non-screen-sized resources such as shadow maps.

Studio exposes HD and Full HD viewport presets, with Full HD as the maximum, plus an optional persistent screen-target cap in Settings (64–512 MiB or Unlimited). It displays each preset's memory estimate and remaining headroom. The cap applies only to screen targets, not total GPU memory. A resolution change that exceeds the cap is rejected while the current viewport and its allocations remain active; Studio reports the rejection and lets the user choose HD or a larger cap.

The Tracked viewport resources panel can explicitly trim retained water index buffers and CPU diff scratch after a large shoreline footprint or scene has been reduced. Normal water updates keep reusable capacity to avoid repeated allocation churn. Run `cargo run --locked --release -p gv-render-wgpu --example water_capacity_benchmark` to measure the release; a local RTX 3050 run released 387,084 GPU bytes and 454,204 CPU bytes ([result](../benchmarks/results/water-capacity-rtx3050.json)).

Run `cargo test --locked -p gv-render-wgpu --lib aliases_disjoint_textures -- --ignored` for GPU alias validation. Run `cargo run --locked --release -p gv-render-wgpu --example transient_textures` for the reuse benchmark. A local RTX 3050 run reused 2 slots over 10,000 prepares in 6.681 ms; this measures descriptor reuse and excludes frame rendering and driver allocation overhead ([result](../benchmarks/results/transient-textures-rtx3050.json)).

## Combined transient budget

`transient_budget::check_budget` totals aligned buffer slots and format-sized texture slots before either pool changes. `prepare_with_budget` stages both pools and publishes them together only after both preparations succeed. `current_usage` reports bytes held by both pools and `TransientUsage::remaining` reports headroom; the estimate excludes driver padding and resources outside these two transient pools.

Asynchronous queues remain outside the pool. The GPU API exposes a single submission queue here.
