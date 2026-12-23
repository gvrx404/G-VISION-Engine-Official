# Temporal antialiasing and motion

Enable `ForwardRenderer::set_temporal_aa(Some(TemporalConfig::default()))`.
The renderer applies an eight-sample Halton projection jitter, reprojects
history using the surface motion buffer, rejects depth mismatches and clips
history to the current 3 by 3 color neighborhood. Passing `None` disables it.
Call `reset_temporal_history` after a camera cut or a discontinuous scene change.
Resizing also resets history.

Static geometry uses camera motion. For a mesh with unchanged topology,
`update_mesh_vertices` updates the vertex buffer and retains the previous
positions for the next submitted frame. Bounds and shadow caches are updated.
Alternatively, `set_mesh_previous_positions` supplies previous world-space
positions for the current mesh batch. Positions must match the current vertex
order and are consumed for one submitted frame.

## Limits

Box instances use camera-only motion. Animated boxes need previous transforms
for correct reprojection. The current temporal resolve handles opaque color.
The sky and transparent sprites do not have motion history. The surface and
motion attachments and temporal textures are allocated even when the effects
are disabled.

## Verification

The ignored GPU test
`cargo test --locked -p gv-render-wgpu indexed_mesh_materials_render_and_update -- --ignored`
checks deterministic history reset, mesh motion readback, vertex updates and
disabling the resolve.
