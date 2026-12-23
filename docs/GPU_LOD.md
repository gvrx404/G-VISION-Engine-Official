# GPU LOD selection

The selector partitions frustum-visible indices into two distance levels. Near and far thresholds form a hysteresis band that retains the previous selection. Invalid bounds use the near level. Reset history when instance indices are reassigned.

The index buffer has two capacity-sized partitions. The indirect argument records begin at byte offsets 0 and 16. The caller supplies the vertex counts for each level. Submit each selection before changing its parameters.

Run `cargo run --locked --release -p gv-render-wgpu --example lod_benchmark` for the 100,000-bound benchmark. Run `cargo test --locked -p gv-render-wgpu --lib lod_hysteresis_and_indirect_counts -- --ignored` for GPU readback validation.

The forward renderer consumes both partitions through `set_gpu_lod(Some((near, far)))` after enabling GPU culling. Near boxes use full geometry and far boxes use camera-facing billboards. Shadows retain full box geometry. Box LOD and box occlusion are mutually exclusive in the forward renderer. Shader reload rebuilds the billboard pipeline from the supplied source.

Set `GV_GPU_LOD=1` to run the 256-box GPU scene with LOD enabled. Billboard images differ from full geometry. Distance thresholds are in world units. Alternatively, call `set_gpu_lod_screen_space(Some((far_pixels, near_pixels)))`.
The thresholds are projected sphere radii in vertical pixels. Below the
first threshold the billboard is selected, above the second the box is
selected, and the band retains the previous selection. The estimate uses
the current projection and viewport height. Bounds crossing the near plane
use full geometry. Distance mode remains the default.

After enabling box LOD, call `set_gpu_lod_crossfade(true)` for a screen-door
transition between the near and far thresholds in either mode. The GPU submits both levels
inside the band and the fragment shader uses complementary 4-by-4 masks.
Shadows retain full box geometry. GPU culling uses conservative bounds that
include the camera-facing billboard corners while LOD is enabled. Disabling
LOD restores the box bounds. The extra draw coverage increases work in
the transition band. Disable crossfade to restore hysteresis selection.

Run the GPU test `crossfade_emits_both_levels_only_inside_band` to check the
overlap and its endpoints.

Set `GV_GPU_LOD_BAND=1` for the integrated benchmark with thresholds
15 and 22, which place boxes inside the transition band. Set
`GV_GPU_LOD_CROSSFADE=1` for the same workload with crossfade enabled.
The output workload name identifies both modes. Render timestamps exclude
selection and gathering, while wall time includes them.


The projected radius uses the box's bounding sphere and accounts for
off-axis perspective and viewport height. The sphere remains a conservative
shape approximation of the box. The GPU tests
`screen_space_uses_pixel_radius_and_keeps_near_plane_bounds` and
`box_crossfade_covers_pixels_from_both_levels` exercise selection and
rendered coverage.

Changing thresholds in place retains the crossfade setting and LOD history.
Switching between distance and screen-space metrics resets the selection
history. Viewport resizing updates the pixel scale on the next frame.
