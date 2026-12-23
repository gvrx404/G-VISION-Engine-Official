# Depth pyramid

The GPU builds a conservative maximum-depth hierarchy from a single-sample depth texture using conventional depth with near at 0 and far at 1. Each level has ceiling-divided dimensions, preserving odd-sized edges. Level zero is half resolution.

Run `cargo run --locked --release -p gv-render-wgpu --example depth_pyramid` for the 1080p submit-and-wait benchmark. Run `cargo test --locked -p gv-render-wgpu --lib odd_dimensions_preserve_farthest_depth -- --ignored` for GPU readback validation.

The builder requires a depth texture with texture-binding usage and matching dimensions. It creates separate R32Float textures for levels. Occlusion tests, temporal invalidation and reverse-depth support are pending. The forward renderer does not yet use the pyramid for culling.
