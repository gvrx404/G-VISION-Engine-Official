# Directional shadow cascades

The CPU projection builder fits up to four directional-shadow cascades to a finite camera frustum. It blends uniform and logarithmic split distances and snaps light-space XY centers to a world-aligned texel grid.

## Usage

Call `build_cascades` with a rigid right-handed view, a finite projection using the 0 to 1 clip-depth convention, and a direction pointing toward the sun. The near and far values are positive view-space distances. The result contains each split's bounds, light view-projection matrix and world units per texel.

Caster padding expands the light-space depth range to include potential off-camera casters. Choose it for the scene's caster distances. The fitted XY extent is quantized and includes room for the texel snap.

## Limits and verification

The GPU module `CascadeShadowMap` owns a depth array, per-layer views and matrix buffers. Update it with the CPU projections, then begin a depth pass for each layer and bind its matrix layout at group 0. The array view is available for sampling.

The GPU module also provides `CascadeReceiver` and `RECEIVER_SHADER` for depth sampling, PCF and blending across split boundaries. The shader uses group 0 bindings 0 and 1. Upload the view and cascade projections with the desired blend fraction, depth bias and PCF radius.

Enable cascades with `ForwardRenderer::set_cascaded_shadows(Some(config), blend)`. Set the configuration's near and far distances to match the camera's intended shadow range. The renderer renders box and mesh casters into each layer and samples the receiver for both shading paths. The existing shadow bias and filter-radius controls also apply to cascades. Pass `None` to restore the single shadow map.

The forward path culls box bounds and mesh draw bounds against each cascade's light frustum. The fitted depth range includes caster padding. Use `cascade_visibility_counts` to inspect the last update. `set_cascade_culling(false)` restores the uncullled reference path for comparison.

GPU readback compared culled and unculled images in a scene with off-frustum casters. Submit encoded passes before updating standalone matrix buffers again.

Run `cargo test --locked -p gv-render shadow_cascades` for coverage, stability and validation tests. Run `cargo run --locked --release -q -p gv-render --example shadow_cascades` for the projection benchmark.

Run `cargo run --locked --release -q -p gv-render-wgpu --example directional_shadow_gpu` for the GPU depth-array sample. It checks depth and lit versus occluded receiver results through GPU readback.

The integrated path is exercised by the GPU test `indexed_mesh_materials_render_and_update`. Set `GV_CASCADES=1` when running the `gpu_benchmark` example to measure the forward cascade path.

Run `python tools/benchmarks/cascade_visual.py --baseline benchmarks/reference/cascades --output target/cascade-visual-report.json` on the reference GPU. The test compares three camera views and checks eight consecutive fixed-camera frames for exact stability. Reference captures were made on the RTX 3050. Review visual changes before replacing references. The dedicated GPU CI job runs this comparison when enabled.
