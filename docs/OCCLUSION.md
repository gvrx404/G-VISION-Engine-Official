# GPU occlusion filtering

The filter consumes GPU frustum candidates and a selected depth-pyramid level. It projects each AABB and rejects it only when the nearest bound depth exceeds the maximum depth over the covered rectangle plus a tolerance. Invalid bounds, near-plane crossings, off-screen bounds and rectangles larger than 64 texels remain visible.

Depth must use the same camera, frame and conventional depth range as the bounds. The caller selects the pyramid level. Filtering produces unordered indices and indirect arguments. Submit the frustum pass and pyramid build before the filter in the same command stream.

Run `cargo run --locked --release -p gv-render-wgpu --example occlusion_benchmark` for the synthetic 100,000-bound workload. Run `cargo test --locked -p gv-render-wgpu --lib filters_only_fully_occluded_bounds -- --ignored` for GPU readback validation.

The forward renderer supports `set_gpu_culling(true)` followed by `set_gpu_occlusion(true)`. It renders current-frame box depth, builds the pyramid, filters candidates and gathers the surviving boxes for the indirect opaque draw. Meshes remain unfiltered. Resizing rebuilds the pyramid. The prepass currently uses the full opaque shader and adds rendering cost.

Set `GV_GPU_OCCLUSION=1` when running the GPU benchmark with the visual reference. The GPU render timestamp excludes the prepass and compute work. Wall time includes submission, GPU synchronization and readback.

Run `cargo test --locked -p gv-render-wgpu --lib occlusion_preserves_render_and_rebuilds_on_resize -- --ignored` for the integrated render and resize test.
