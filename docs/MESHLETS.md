# Meshlet construction

The offline builder groups consecutive triangles under configurable vertex and triangle limits. Each cluster stores original vertex indices, local triangle indices and a world-space AABB. It preserves winding and validates referenced positions and indices.

Run `cargo test --locked -p gv-render` for construction tests. Run `cargo run --locked --release -p gv-render --example meshlet_benchmark` for the fixed grid benchmark.

The greedy builder preserves input order. It does not optimize cluster locality or generate normal cones.

The standalone `MeshletDraw` path uploads geometry, culls cluster bounds on the GPU and draws visible clusters indirectly using vertex pulling. It currently renders unlit geometry and pads shorter clusters with degenerate triangles. Material integration, depth testing and asset serialization remain open.

Run `cargo run --locked --release -p gv-render-wgpu --example meshlet_render` for the GPU rendering benchmark and pixel readback check.
