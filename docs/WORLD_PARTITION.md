# World partition manifests

`gv_world::partition::WorldPartition` maps world XZ positions to half-open
square cells using a configurable origin and cell size. Negative coordinates use
floor division. Each cell lists flat pack entry names and dependent cells.

The GWP1 binary format stores little-endian origin XZ and cell size as f64,
followed by the cell count as u32. Each cell stores i32 XZ coordinates, u32
dependency and asset counts, dependency coordinates, and length-prefixed ASCII
asset names. Encoding sorts cells, dependencies and names. Decoding rejects
truncation, trailing bytes, invalid names, duplicate entries and missing
dependencies. Size and item limits bound decoding.

`required_cells` returns the transitive dependency set in stable coordinate
order. Cycles are allowed and visited once. Unknown roots return no result.
`PartitionStream` connects a partition to an asynchronous pack loader. Call
`update` with root cells and submission/completion budgets. It loads the
transitive asset set, deduplicates shared names, releases unused bytes and
cancels obsolete reads. Resident payloads are limited by `max_bytes`; individual
reads are limited by `max_asset`. In-flight buffers and pack indexes consume
additional memory. Missing entries remain suppressed until no longer wanted.
IO failures retry with a frame-based delay. Budget-blocked entries retry after
the desired asset set changes.

The stream exposes raw bytes through `asset`. `PartitionEntities::sync`
activates resident GVE1 entity batches in a `gv_ecs::World`. Other payloads
are ignored. Batches contain stable world IDs,
f64 positions, rotations, scales and optional mesh entry names. The codec
validates records and rejects duplicate IDs. A batch with a conflicting world
ID is rejected before spawning any of its entities. Mesh names become
`MeshAsset` components and should also be listed in the cell's asset manifest.

Call sync after updating the stream, with the current world origin and a batch
budget. It despawns entities when their payload is released and shifts existing
transforms when the origin changes. The budget counts batches of up to 4096
entities. Keep the coordinator bound to one ECS world, and call `clear` before
discarding it. Rejected batches can be retried with `retry_rejected`.

`PartitionEntities::capture_changes` snapshots edited transforms and mesh names
in world coordinates. `overrides` returns the captured records with their source
asset names. `encode_batch_with_overrides` merges matching edits into a cell
payload and validates it before writing updated pack data. Overrides are also
applied automatically when a cell is streamed back in, so unloading or replacing
a stream coordinator does not discard edits during the current session. Call
`clear_overrides` only after all affected payloads are persisted and updated
stream data is current; it advances the active comparison baseline.
Externally despawned entities can be reconciled with `forget_despawned` before
capturing edits.

Enable `gv-render-wgpu/world-partition` to use `PartitionScene`. After
streaming and ECS synchronization, call `PartitionScene::sync` with the renderer,
stream and ECS world. It decodes resident OBJ, embedded glTF/GLB and cooked GVM meshes,
uploads material textures, and builds the forward mesh batch from transforms.
Unchanged scenes skip rebuilding. Call `clear` to release the batch and cache. `PartitionScene::mesh_cache_cpu_bytes` and
`SceneUpdate::mesh_cache_cpu_bytes` report retained CPU payload capacity for
decoded vertices, indices, section records and unique material pixels.
`PartitionScene::memory_usage` also reports estimated retained GPU material
texture texels, including mip chains, in `cached_mesh_gpu_texture_bytes`; GPU
buffer allocation and driver alignment are excluded. Cache budget accounting
excludes renderer-held bind-group references.
Use `PartitionScene::set_mesh_cache_budget` to bound retained CPU mesh and
material payload capacity. Least recently used decoded meshes are evicted
when the limit is exceeded; the uploaded GPU batch remains valid. A zero
budget drops all decoded mesh cache entries.
Use `PartitionScene::set_mesh_cache_gpu_texture_budget` to trim by estimated
mip-inclusive GPU texture bytes. Active batch references can remain alive until
a later batch upload. `clear_mesh_cache_gpu_texture_budget` removes the limit.
`PartitionScene::mesh_cache_evictions` reports the cumulative number of entries
removed by budget trimming.
The budget covers retained decoded CPU payload capacity, not pending decode
results or temporary scene-build allocations; a rebuild can temporarily
exceed it before least recently used entries are released.
`PartitionScene::memory_usage` summarizes decoded assets, meshes waiting for
GPU upload, transformed instances, terrain meshes and scene snapshots. It
excludes in-flight worker allocations and allocator overhead; cached streamed GPU texture estimates are reported separately.
The snapshot reports configured CPU mesh and GPU texture cache budgets, plus effective instance, terrain
and scene snapshot budgets, including defaults.
It also reports cumulative LRU evictions for mesh, transformed-instance and
terrain caches.
The scene reuses one scratch instance vector across syncs rather than allocating
a new list on each rebuild. Active asset membership keeps borrowed names from the
instance list, avoiding a duplicate owned string for each resident mesh. Its retained capacity is limited to 1 MiB by default;
`set_scene_instance_scratch_budget` can change the limit, and zero drops scratch
capacity after use. Memory snapshots include both instance-list capacities and the retained asset-name cache storage estimate.
`ForwardRenderer::mesh_buffer_memory` reports the active geometry vertex,
previous-position and index buffer allocation sizes. Its total excludes material
textures, transient render attachments and driver allocations.
`set_background_mesh_upload_byte_budget` limits estimated vertex, previous-
position, index and unique material texel payload bytes admitted per sync. One mesh
may exceed the limit to guarantee forward progress; this estimate does not count
GPU alignment or driver overhead.

`PartitionScene::sync_with_camera_range` optionally culls streamed mesh entity
origins by horizontal distance before building the forward batch. Pass the same
floating origin used for ECS transforms and the camera in world coordinates.
The hysteresis margin retains previously included entities through
`radius * (1 + hysteresis)`. This filters render submission only; streaming and
collision residency remain independent. Large meshes are classified by their
entity origins. `SceneUpdate::culled_instances` reports how many mesh entities
were omitted by the range.

Use `sync_with_terrain_and_mesh_range` to render terrain and streamed meshes in
the same scene with independent terrain and mesh radii. Terrain uses region
bounds while mesh range tests use entity origins.

Background mesh decoding is opt in through
`PartitionScene::enable_background_mesh_decoding(workers, queued_jobs)`. The
bounded G-VISION worker pool decodes resident OBJ, embedded glTF/GLB and cooked GVM payloads
off the renderer thread; texture creation and GPU uploads stay on the renderer
thread. Assets outside the current visible entity set cancel their task. Queue
pressure leaves assets pending so later sync calls can retry submission.
`SceneUpdate::pending_mesh_decodes` reports resident visible assets not ready
for upload; `deferred_mesh_decodes` is the subset waiting for a free task slot.
With background decoding enabled, at most two completed meshes upload per sync
by default; configure this with
`set_background_mesh_upload_budget`. `SceneUpdate::mesh_uploads` reports actual
GPU uploads during that call. The optional set_background_mesh_upload_byte_budget
limits estimated geometry plus unique material texture residency per sync;
mipmapped textures include their full mip chain. A single mesh may exceed this
limit so it can still make progress. Decoded meshes waiting for upload remain bounded by
the worker and queue task limit. `set_background_mesh_staging_budget` adds a
byte limit for completed meshes waiting on the renderer thread. One completed
mesh may push staging over the limit because payloads cannot be split; worker
allocations and running tasks are outside this staging budget.
Completed tasks are inspected in sorted asset-name order for repeatable upload
selection. Tasks for assets that leave residency or the visible range receive a
cooperative cancellation request. OBJ, glTF and cooked GVM geometry
loops check cancellation periodically. Bounded JSON, base64 and image decode steps can
finish before releasing their buffers.
Cancelled results are discarded. Call `disable_background_mesh_decoding` to
return to synchronous loading. Worker and queue capacities also bound decoded
meshes waiting for their per-sync GPU upload budget.

This adapter owns the renderer's single mesh batch. Before a rebuild, it
resolves resident mesh cache entries and reserves vertex, index and draw
arrays from exact scene counts to avoid repeated vector growth. The plain mesh
path skips entity traversal when ECS component revisions and stream residency are
unchanged. Terrain, voxel, exclusion and camera-range
syncs continue to evaluate their inputs. Transform or residency changes
rebuild the batch and reset mesh motion history. It currently duplicates
geometry per instance and is suited to small scenes. Optional foliage batches
can share geometry as described below. Streamed terrain rendering is described
below. Keep the pack immutable for the lifetime of the stream.

### Optional streamed foliage instancing

PartitionFoliage groups eligible resident MeshAsset entities by asset name and
uploads one instance buffer per group. Use Rgba16Float and Depth32Float for
the forward renderer. The foliage shader uses simple directional lighting and
accepts opaque vertex-colored meshes without material sections and positive
uniform scales. The sync result lists unsupported entities in fallback and
unavailable entities in pending.

After a successful foliage sync, pass its instanced entity set to
PartitionScene::sync_excluding to omit those entities from the forward batch.
Before begin_frame, call Frame::set_foliage with PartitionFoliage::batches.
The opaque pass writes HDR color, encoded surface normals and motion.
Directional, cascaded, spot and point shadow maps include foliage.
Shadow maps refresh while foliage is scheduled and once more when it is
removed. If either sync fails, do not render the partially updated frame. Keep
the pack immutable during streaming. Foliage instance buffers grow by powers
of two and shrink when utilization falls to one quarter or less. Sync skips unchanged instance data and writes
coalesced ranges for sparse transform edits. `FoliageUpdate::uploaded_instances`
and `capacity_instances` expose per-sync upload volume and retained instance
capacity for runtime diagnostics.

### Camera-driven streaming

Call `PartitionStream::update_camera` with the camera's world XZ position,
a load radius and a keep radius in cells, followed by the submission and
completion budgets. The radii use Chebyshev distance. Existing roots remain
selected within the keep radius, reducing boundary churn. The keep radius must
be at least the load radius. Invalid coordinates and radii leave state intact.

Roots are ordered by squared cell distance, with coordinate order breaking
ties. Small camera windows use bounded two-axis map ranges, avoiding scans of
unrelated cells in the same columns. Asset requests follow root order before
dependency assets, with shared names submitted once. Already submitted reads
and resident assets are retained when priorities change. The byte budget can
still block loads. `roots` exposes the current selection. Explicit `update`
calls replace that selection.

Benchmark the bounded camera query against the previous X-column scan with:

```powershell
cargo run --locked --release -q -p gv-world --example partition_camera_benchmark
```

The benchmark verifies selection equivalence on a 100,000-cell grid. Each
release run measures 128 samples of 64 queries after 512 warmup queries. Across
two local Ryzen 5 7600X runs, median p50 was 3.647 microseconds for the column
scan and 1.680 microseconds for bounded lookup. The recorded p95 ranges were
3.856-6.203 and 1.743-1.762 microseconds respectively; host scheduling affected
the column-scan tail. See [the recorded results](../benchmarks/results/partition-camera-ryzen7600x.json).

### Streamed terrain activation

Create a PartitionTerrain with the square sample side (2–1025). After
updating the stream, call sync with a region activation budget. GVT1 payloads
are decoded into owned TerrainRegion values, accessible by RegionId or through
regions(). Releases happen even with a zero budget. Duplicate region IDs and
invalid payloads are rejected until released or retry_rejected is called.
The caller can use activated and released IDs to update terrain rendering or
collision resources. This coordinator does not create those GPU or physics
resources. The decoded regions consume memory in addition to stream payloads.

With the physics feature enabled, pass each TerrainChanges result to
WorldPhysics::update_partition. Released colliders are removed immediately,
while activations are queued and installed within the provided budget.
Failed installations remain queued for retry. Call the method each frame
to drain the queue, and clear the bridge before discarding it.

### Forward terrain rendering

Enable world-partition on gv-render-wgpu and call
PartitionScene::sync_with_terrain after entity and terrain synchronization.
Pass the same floating origin used for ECS transforms and the set of entities
drawn separately by foliage. The scene combines terrain and mesh draws in the
forward batch. Terrain holes follow the collision mesh triangles. Terrain
currently uses a fixed material and full-resolution region geometry.
Changes rebuild the combined batch, subject to renderer vertex and index limits.
The separate quadtree terrain pipeline provides LOD, which is not yet connected
to this partition adapter.

### Distance-based partition terrain LOD

Call PartitionScene::sync_with_terrain_lod with the camera in world coordinates
and PartitionTerrainLod settings. Horizontal distance to each region determines
its power-of-two sample stride. first_distance sets the first threshold in
meters, and thresholds double for each subsequent stride. The stride must
divide the region's sample span. Positive skirt_depth adds boundary skirts.

Coarse quads containing any hole are omitted. This can enlarge holes at distance.
Skirts conceal boundary cracks where adjacent height data agrees. LOD changes
rebuild the combined batch. The camera can move within a stride band without
triggering a rebuild. The basic mode uses distance bands without hysteresis.
Use sync_with_terrain_lod_hysteresis with a margin in [0, 1) to delay
coarsening until distance exceeds the threshold times (1 + margin), and
refinement until distance falls below the threshold times (1 - margin).
The scene retains each resident region's last successful stride.

### CPU terrain geometry benchmark

Run `cargo run --locked --release -q -p gv-render-wgpu --features world-partition --example partition_terrain_benchmark -- 64`.
The argument selects 1–256 deterministic 65×65 regions. Each stride uses two
warmups and five measured iterations. The JSON lines report generated geometry
and wall-clock median and maximum time. This measures CPU mesh construction,
including allocation and skirts. GPU upload, rendering and streaming IO are
outside the measurement.

The local Ryzen 5 7600X release run recorded 20.9758 ms at stride 1,
5.2682 ms at stride 2, 0.6777 ms at stride 4 and 0.3623 ms at stride 8.
See [the recorded results](../benchmarks/results/partition-terrain-ryzen7600x.json).
Timings depend on hardware and system load.

### Asynchronous pack IO benchmark

Run `cargo run --locked --release -q -p gv-assets --example pack_io_benchmark`.
The benchmark creates 1,024 entries of 16 KiB each and reads them in a
deterministic shuffled order with up to 64 outstanding requests. It compares
one and four workers with raw and compressible payloads. Every payload is
verified. Latencies include queue time and polling. Throughput uses logical
bytes and includes verification. Pack generation is outside the timed interval.

The local Windows Ryzen 5 7600X run used the normal OS file cache, with no
cold-cache control. See [recorded results](../benchmarks/results/pack-io-ryzen7600x.json).
These figures do not establish storage-device throughput or in-game frame time.

A separate [index buffering comparison](../benchmarks/results/pack-index-buffering-ryzen7600x.json)
used five release runs per version on the same machine. The median of the
per-run p95 latencies for four workers reading compressible data fell from
6.915 ms to 0.509 ms. The one-worker raw-data median p50 rose from 0.404 ms
to 0.418 ms. The benchmark includes the first index read in each run.

### Offscreen terrain rendering benchmark

Run `cargo run --locked --release -q -p gv-render-wgpu --features world-partition --example partition_terrain_gpu`.
The benchmark renders four regions at 512×512 with three warmup frames and
twelve measured frames per stride. Wall time includes frame encoding,
submission and device synchronization. Mesh generation and upload occur before
timing. This is a synchronized wall-time measurement, not a GPU timestamp.

The local RTX 3050 run recorded p50 values of 0.319, 0.229, 0.204 and 0.190 ms
for strides 1, 2, 4 and 8 respectively. See
[the recorded results](../benchmarks/results/partition-terrain-rtx3050.json).

### Resident terrain signatures

PartitionTerrain caches each immutable payload's content hash at activation.
The scene uses these hashes to detect changes without scanning height samples
every frame. Releasing a region removes its cached hash.

Run `cargo run --locked --release -q -p gv-world --example terrain_signature_benchmark`
to compare a full content scan with the cached fingerprint across 64 regions.
A local Ryzen 5 7600X run averaged 0.654303 ms for the scan and 0.000603 ms
for the cached fingerprint over 100 iterations. This comparison excludes
activation, per-region LOD selection and GPU work.

The forward partition scene also retains CPU terrain meshes per resident region.
A content, origin, stride or skirt change regenerates the affected mesh.
Unrelated entity changes reuse the cached terrain geometry. The combined forward
batch is still uploaded when the scene changes. Removing a region releases its
cached geometry on the next scene rebuild.

Unchanged index and draw topology permits vertex-range updates in existing GPU
buffers when ordered mesh identities and residency remain unchanged. Transform
changes can use this path in mesh-only and mixed terrain scenes. SceneUpdate::vertex_update reports this
path. Topology, mesh identity or residency changes use a full upload. The scene retains
a CPU snapshot to compare vertices, increasing memory use.

PartitionScene caches transformed vertices by entity, mesh name and transform.
Unchanged instances reuse their CPU geometry when other instances move.
The cache is released as entities leave the scene and uses additional CPU memory.
The combined vertex arrays are still assembled for comparison and upload.

The transformed-instance cache defaults to a 64 MiB vertex-payload budget.
Use PartitionScene::set_instance_cache_budget to change it or pass zero to
disable caching. Least recently used entries are evicted as needed. Oversized
instances are transformed without caching. instance_cache_bytes reports vertex
payload bytes and excludes map overhead, terrain meshes and GPU allocations.

The CPU terrain geometry cache defaults to 128 MiB of vertex and index payload.
Use set_terrain_cache_budget to change the limit or disable caching with zero.
Least recently used regions are evicted as needed. Regions larger than the budget
are generated without caching. terrain_cache_bytes excludes map overhead,
terrain source samples, scene snapshots and GPU allocations.

Scene snapshots default to a 128 MiB retained allocation budget. Configure it
with set_scene_snapshot_budget. Zero disables snapshots, causing full uploads
when the scene changes. Oversized snapshots are discarded. scene_snapshot_bytes
reports retained vertex, index and draw-range capacity. Temporary build buffers,
other caches and GPU allocations are outside this budget.

### Streaming latency diagnostics

`PartitionStream::latency()` reports nearest-rank p50, p95 and maximum request-to-poll latency for the latest 256 successfully admitted reads. It includes queue and polling delay. Failed, cancelled and budget-blocked reads are excluded. The rolling window is bounded and returns `None` before the first admitted read.

`PartitionStream::pending_ages(limit)` lists the oldest in-flight reads and indicates whether each asset is still wanted. Cancelled requests remain visible until their completion is polled. Ages include time waiting for a worker or completion polling. The diagnostic does not cancel requests.

The `partition_inspect` example prints streaming diagnostics on completion. In `--watch` mode it refreshes the summary once per second, including the five oldest pending reads and latency percentiles when available.

### Sample world and inspector

Generate a 25-cell terrain sample in a new directory under `target`. The generator refuses an existing directory.

```powershell
cargo run --locked -p gv-world --example generate_partition_sample -- target/partition-sample
cargo run --locked -p gv-world --example partition_inspect -- target/partition-sample/world.gwp target/partition-sample/world.pack 0 0 --map 2
cargo run --locked -p gv-world --example partition_inspect -- target/partition-sample/world.gwp target/partition-sample/world.pack 0 0 --watch 2
```

In watch mode, enter `w`, `a`, `s` or `d` to move between cells and `q` to quit. This sample contains encoded terrain payloads and a partition manifest. The inspector shows residency, without rendering the terrain.

### Render the sample

After generating `target/partition-sample`, run the GPU preview with a new output filename. A working graphics adapter is required.

```powershell
cargo run --locked -p gv-render-wgpu --features world-partition --example partition_sample_render -- target/partition-sample/world.gwp target/partition-sample/world.pack target/partition-preview.png
```

![Rendered partition sample](partition-sample.png)

The preview loads terrain from the pack, activates the regions and renders a fixed camera to a PNG. The output path must not exist.

### Interactive partition viewport

After generating the sample, run

```powershell
cargo run --locked -p gv-render-wgpu --features world-partition --example partition_sample_view -- target/partition-sample/world.gwp target/partition-sample/world.pack
```

Use WASD to move, arrow keys to turn and Escape to exit. Press G to toggle ground follow. In free flight, Space and left Ctrl change altitude. The sample streams terrain around the camera and rebuilds the GPU batch when resident terrain changes. Movement is bounded to the sample area. Add `--smoke` after the pack path to test a camera move and target-region activation.

`PartitionTerrain::content_revision` advances when resident region membership or
committed region content changes. The renderer uses it to skip unchanged
plain terrain scene traversal when the world, stream and origin also match.

`PartitionTerrain::height_at` samples resident mesh triangles in world coordinates. Missing tiles and holes return `None`. Ground follow keeps the last altitude while a sample is unavailable. It provides camera positioning and does not implement physical collision.
