# Terrain rendering

Select tiles with `gv_terrain::quadtree::select` and build a
`gv_render_wgpu::terrain_mesh::TerrainBatch` using a shared floating origin.
The height callback samples the world field. The material callback receives
world position and the surface normal and supplies linear color and PBR values.
Normals use a common finite difference step across all LODs.

`TerrainBatch::upload` replaces the forward renderer's current mesh batch.
Each tile has its own draw range for camera and shadow culling. Default material
bindings are shared across the draws. Skirts cover gaps at LOD boundaries.
Fine edges next to a coarser tile are constrained to its linear segments.
Stitched boundaries require an odd sample resolution and a balanced 2:1 LOD.

`TerrainMeshCache` reuses sampled tiles across selections, evicts inactive
tiles within a bounded capacity and invalidates tiles overlapping edited
regions, including the normal sampling margin. Callers must invalidate after
height or material changes. `update_into` rebuilds a selected batch in
caller-owned storage and retains its vertex, index and tile-range capacities;
`TerrainBatch::capacity_bytes` reports those retained array capacities. GPU
uploads currently replace the full batch. A rejected update clears the output
but keeps its allocated capacity for a later retry.
Neighbor LOD changes also invalidate affected cached tiles.

Region streaming reservations accept caller-owned ticket output. The planner
retains its nearest-candidate vector and bounded selection heap between updates;
it also reuses cancellation and unload output buffers when the camera crosses a
region boundary. `WorldStream::update_scratch_capacity_bytes` reports those
capacities together with ticket output storage. Resident and pending hash tables
are accounted separately from that scratch figure.

`cargo run --release --locked -p gv-terrain --example streaming_benchmark`
prints paired timings for the allocating convenience APIs and reused-output
APIs over the same 256-step CPU planning workload, plus retained output
capacity. It excludes disk and GPU work; use its output for local comparisons
rather than cross-machine claims.

The forward renderer supports `update_mesh_vertex_range` for contiguous
vertices in an existing mesh with unchanged indices and draw ranges. It updates
affected draw bounds and preserves previous positions for temporal rendering.
Terrain batches currently replace buffers when tile topology changes.

The GPU test `terrain_upload_changes_forward_pixels` renders terrain and checks
that changing its material changes the output. Incremental GPU tile updates,
streamed virtual materials in the forward shader and runtime world integration
remain open.

The optional base-color texture uses world-anchored UVs with a configurable
repeat distance. `upload_with_texture` shares the material binding across tiles.
The forward renderer exposes a distance fog coefficient for large scenes.

Run `cargo run --locked -p gv-render-wgpu --example streamed_terrain -- target/streamed-terrain.png`
to render the packed world preview. The example uses a headless GPU and writes a PNG.

The interactive `world_view` example uses the same streamed terrain systems.
Run `cargo run --locked -p gv-render-wgpu --example world_view` and use WASD
and the arrow keys to navigate. Press B to raise terrain under the camera aim,
Z to undo and Y to redo a stroke. `-- --smoke` presents four frames and exits.
F6 saves the current height edits to `target/world-view-edits.gvhe` and F9
loads that file, clearing the undo history.

### Two-sided foliage

Instanced foliage flips the bent normal on back-facing fragments and adds
a small diffuse transmission term for light arriving through leaves.
The normal stored for screen-space effects follows the visible side.
Alpha cutouts remain shared with the shadow and motion passes.

The GPU test `foliage_lighting_distinguishes_front_and_back_faces` verifies
the lighting difference by readback. The existing forward motion and shadow
test also passed locally. Forward foliage uses directional scene lighting, rough dielectric GGX and
single-map or cascaded directional shadow receiving. The single point light
and spot light use the forward scene's distance attenuation and spot cone.
Spot shadow receiving uses the scene atlas with PCF and normal bias.
Foliage also samples clustered point lights and their selected point-shadow atlas
faces, including PCF taps across face boundaries. GPU readback checks lighting,
shadowing and restoration after caster removal. Foliage also uses baked environment
lighting and box-projected local reflection probes with the scene's BRDF table.
GPU readback verifies both lighting sources and probe removal.

`InstancedMesh::set_pbr_maps` accepts equal-sized linear RGBA normal and ORM
textures. Normal RGB encodes tangent-space XYZ and ORM RGB encodes occlusion,
roughness and metallic. Both maps have mip chains. The shader derives a tangent
frame from world position and UV gradients, falling back to the bent normal for
degenerate UVs. `clear_pbr_maps` restores the default rough dielectric material.
The forward surface buffer, direct lighting and environment lighting use the
authored material values. GPU readback checks normal and metallic changes.

The GPU readback test `foliage_receives_directional_shadows` verifies that a
caster darkens foliage and that removal restores lighting, including a
cascaded shadow case. The renderer reuses the foliage lighting binding until
cascade resources change.

### World View detail texture

The interactive world view generates a 512 x 512 repeating detail texture from periodic soil, gravel and grain noise. Mip filtering reduces distant aliasing. This procedural preview does not include photographic material scans or vegetation.

## Terrain bounds and culling

`TerrainRegion::surface_bounds` computes world-space bounds of visible quads.
`surface_bounds_in` accepts a half-open rectangle of quad coordinates.
Fully holed or invalid rectangles return no bounds.

For optional renderer culling, call `PartitionScene::set_terrain_frustum`
with six inward-facing world-space planes. Inside means
`dot(normal, point) + d >= 0`. Refresh the planes when the camera changes.
Pass None to disable culling. Bounds are cached by terrain fingerprint and
expanded downward for LOD skirts. The planes use world coordinates even
when the renderer uses a floating origin.
