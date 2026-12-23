# Terrain corridors

`gv_terrain::corridor::Corridor` samples a cubic horizontal path with four
elevation control values and variable width. `Grade` blends heights toward
the path elevation. `Cut` only lowers heights. A smooth shoulder blends into
the original terrain outside the corridor.

Reuse one corridor when stamping adjacent regions. `stamp` modifies the
region's unit-spaced height samples and returns the number changed. Invalid
input leaves the region unchanged. Persist edits through the terrain
deformation system and refresh dependent collision and render data as needed.

The path is approximated by 1–1,024 straight segments. At self-intersections
the nearest segment wins. Channel cutting does not simulate water flow.

For persistent edits, pass unmodified base regions to
`Corridor::apply_persistent` with a `HeightEdits` store. It incorporates
existing deltas and returns one undo transaction. Apply the store to freshly
loaded base regions, and use `HeightEdits::affected` to identify regions
requiring collision and rendering refresh. All bases must share a resolution
and consistent border samples. A transaction accepts up to four million
input samples. Undo in reverse application order.

## Rendering ribbons

Build a `PathMesh` with `spline::ribbon` using the edited terrain height
sampler and the scene's floating origin. `path_mesh::PathBatch::build` creates
lit forward vertices with distance-based UVs. Use `upload` for a standalone
batch or `PartitionScene::sync_with_paths` with `world-partition` to combine
ribbons with streamed ECS meshes and optional fixed-stride terrain. The
path-only entry point uses fixed-stride terrain.
Water shading and flow require the separate water system.

With `world-partition` and `voxel-surfaces` enabled,
`PartitionScene::sync_with_paths_voxels_and_terrain_detail` combines ribbons,
voxel surfaces, streamed ECS meshes and terrain LOD in one scene. Supply the
same floating origin to all geometry builders and the terrain scene.

For static path and voxel batches, construct
`partition_scene::PreparedSceneGeometry` from borrowed vertices, indices and
draw ranges once. Pass the prepared batches to
`sync_with_prepared_geometry` with terrain detail settings. This reuses
content fingerprints across frames without rescanning vertex and index
payloads. Recreate the prepared geometry after modifying a batch. Terrain
selection and scene signature checks still run each sync.

## Geometry fingerprint benchmark

Run `cargo run --locked --release -q -p gv-render-wgpu --features world-partition --example scene_geometry_benchmark`.
The [local results](../benchmarks/results/scene-geometry-fingerprint.json)
compare full content hashing with a cached fingerprint lookup. At roughly one
million vertices the local full scan took about 15 ms. Lookup timings are a
tight synthetic loop. Preparation, scene assembly and GPU uploads are excluded
from the lookup measurement.

## Combined scene benchmark

Run `cargo run --locked --release -q -p gv-render-wgpu --features world-partition,voxel-surfaces --example combined_scene_benchmark`.
The [RTX 3050 result](../benchmarks/results/combined-scene-rtx3050.json) uses
two terrain regions, a spline ribbon and a 16,641-vertex surface. The ECS
world is empty. It measures 20 frames per phase after three warmup frames.
Preparation and CPU scene sync are reported separately. Wall time covers
scene sync, rendering, submission and GPU synchronization, excluding
preparation. The edited phase changes one vertex and prepares both batches
each frame. The static phase reuses prepared geometry.
These headless measurements do not represent a production open-world scene.

The [ECS workload result](../benchmarks/results/combined-scene-ecs-rtx3050.json)
also includes 256 streamed entities sharing one triangle mesh. Entity
activation occurs before timing. The workload exercises scene instance
assembly and rendering with a single shared asset.

## Geometry-only scene updates

When ECS transforms, terrain signatures and geometry layouts remain unchanged,
the scene updates changed geometry spans directly. Unchanged ECS and terrain
geometry is not assembled again. Changes to geometry lengths or draw ranges
fall back to normal scene assembly. The
[updated RTX 3050 run](../benchmarks/results/combined-scene-geometry-updates-rtx3050.json)
also reuses the prepared path fingerprint during edits. Preparation remains
separate from sync and wall timings.

Prepared geometry also caches an index fingerprint. Vertex-only edits skip
index rebasing and index comparisons, and snapshot copies cover changed
ranges only. See the
[index fingerprint run](../benchmarks/results/combined-scene-index-fingerprints-rtx3050.json)
for the same synthetic RTX 3050 workload. Preparation includes computing
the additional fingerprint.
