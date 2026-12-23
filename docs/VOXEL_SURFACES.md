# Voxel surfaces

`gv_voxel::surface::mesh` extracts a signed-distance surface using six
consistent tetrahedra per cell. The field callback samples world coordinates
and vertices are relative to the supplied origin. Equal-resolution adjacent
chunks share border samples and face diagonals.

Stride controls the sampled resolution. `mesh_stitched` constrains selected
fine faces to the coarse neighbor's triangular interpolation. It requires
aligned origins, an even cell count and a 2:1 stride ratio. The seam test
checks fine boundary vertices against coarse contour segments.

This is a limited boundary technique. General transition tables remain to be implemented. The block
voxel path remains separate.

Use `mesh_indexed` to share bit-identical vertices during extraction.
`SurfaceMesh::into_welded` can share vertices in an existing mesh, including
stitched output. Triangle order and winding are preserved. Welding normalizes
signed zero and does not merge nearby positions. The lookup table adds memory
during extraction; savings depend on the field and vertex reuse.

`stitch_plan` accepts up to 1,024 aligned `LodChunk` bounds with a shared
even cell count. It returns fine-face boundaries in input order for use with
`mesh_stitched_indexed` or `mesh_stitched`. It rejects overlaps and face
neighbors differing by more than one level. Uncovered faces are left open.
The planner compares chunk pairs, so cache the result until the set changes.


`select_lod` selects distance-based octree leaves inside one aligned root.
A level is the log2 sampling stride. The selector refines near the camera,
balances face neighbors to 2:1 and returns deterministic leaves. Pass the
result to `stitch_plan` and use each chunk's level to calculate its stride.
The root must align to its extent. Invalid input or a chunk budget overrun
returns None. Selection and balancing are CPU operations and should run
when the camera or desired detail changes. Hysteresis remains future work.

`SurfaceQueue` schedules synchronous indexed, stitched mesh extraction.
Call `update` with the desired chunks, field revision and camera. It returns
previously emitted chunks whose meshes must be removed. Call `process`
with a per-update mesh count budget and the matching field callback. Failed
meshes are reported and retried on later calls. Updating the desired set
replaces pending work and prioritizes chunks near the camera. Increment the
revision whenever the entire field changes. Mesh extraction runs on the calling
thread and the budget counts meshes, so individual mesh time can vary.

`AsyncSurfaceQueue` provides background extraction with 1–4 workers and
a capacity of 1–256 outstanding jobs. Call `update` with the desired chunks,
revision and camera, then `submit` with a budget and an immutable
`SurfaceField` snapshot. Poll bounded completions with `poll`. Unchanged
jobs survive camera updates. Changed revisions or seams invalidate jobs;
stale completions release capacity when polled. Failed jobs can be retried.
Previously emitted meshes returned by `update` must be removed by the caller.
Use the same field contents for every submission within a revision.
Cancellation skips queued work where possible. An extraction already running
finishes before its result is discarded. Dropping the queue joins workers.
GPU upload remains the caller's responsibility.

## Forward renderer

Enable `gv-render-wgpu`'s `voxel-surfaces` feature. Pass completed
`(LodChunk, SurfaceMesh)` pairs to `voxel_surface::VoxelBatch::build` with
a floating render origin and `VoxelMaterial`. The batch calculates
area-weighted per-chunk normals, rebases positions and creates draw ranges.
Call `upload` to replace the forward renderer's current mesh batch.
The headless GPU upload test can be run with
`cargo test --locked -p gv-render-wgpu --features voxel-surfaces voxel_surface::tests --lib -- --include-ignored`.


With both `world-partition` and `voxel-surfaces` enabled, use
`PartitionScene::sync_with_voxels` to combine voxel draws with streamed ECS
meshes and optional partition terrain. Build the voxel batch using the same
floating origin as the ECS and terrain. Scene signatures include voxel
vertices, indices and draw ranges. Unchanged batches reuse the scene;
compatible changes use vertex range updates. This entry point uses fixed-stride
terrain and does not expose terrain LOD options.

For distance-based terrain with voxel draws, call
`PartitionScene::sync_with_voxels_and_terrain_detail` with a
`SceneTerrainDetail` containing the camera, LOD settings, hysteresis and an
optional horizontal visibility radius. The same terrain LOD update cadence
and range hysteresis apply as in the terrain-only scene API.

`VoxelBatch::build_smoothed` averages area-weighted triangle normals at
exactly coincident world-space positions across chunks. This is opt-in because
coincident surfaces may require hard edges. It adds a temporary position map
and does not weld nearly coincident seam vertices.

`VoxelBatch::build_with_field_normals` samples the signed-distance gradient
using central differences in world space. This can align normals across LODs
even where their vertex layouts differ. Supply a positive sample step and a
finite field callback. Zero gradients retain the mesh normal. Six field
samples per distinct position add CPU cost, and the field must match the mesh revision.
An exact world-position cache reuses gradients across coincident vertices in the batch.
The callback must be deterministic for the duration of the build.

Both queues support `invalidate_region(min, max)` for inclusive integer
world-space edits. It returns previously emitted chunks to remove and requeues
affected chunks with a conservative sampling halo. The async queue cancels
affected in-flight jobs. To preserve unaffected meshes, keep the current
revision for a local edit and invalidate every changed region before submitting
the new field snapshot. Samples outside those regions must remain unchanged.
Changing the revision in `update` still invalidates the entire desired set.

Scene snapshots can update triangle index ranges in place when vertex count,
index count, draw ranges and material bindings remain compatible. Changed
draw bounds are refreshed. `SceneUpdate::index_update` reports index writes.
Changes to buffer lengths or draw ranges still use the full upload path.
