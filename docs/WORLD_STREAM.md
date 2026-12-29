# World streaming runtime

`gv_world::WorldStream` coordinates region requests, bounded activation,
resident terrain data and persistent height edits. Call `update` with a camera
position and submission and activation budgets. The returned changes identify
regions to install or release in rendering and physics systems.

`update_with_prefetch` accepts an optional predicted camera position. Current
camera requests take priority and predictions are clamped to the keep radius.
When the camera or prediction changes, the loader updates the priority of
waiting reads. Already dispatched reads continue. The current region comes
first, followed by the predicted load area and then nearby regions. Entries
with equal priority run in submission order. Partition streaming also updates
queued reads when the order of selected cells or dependencies changes.
`stats` reports resident, pending and retrying counts. The interactive viewport
shows these counts in its window title.

`update_with_activation_budget_into` writes change events into caller-owned
vectors. Reuse one `WorldChanges` value across updates to retain event storage.
`update_scratch_capacity_bytes` reports retained ticket, cancellation, unload
and nearest-region planning buffers; it excludes allocator overhead and the
resident and pending hash tables. World View includes this scratch estimate in
its live title diagnostics.

`surface` samples height and the upward component of the rendered triangle
normal. `scatter_region` uses those samples for deterministic vegetation
placement with species rules and a caller-supplied density mask. Load the
neighboring terrain before scattering to preserve spacing across boundaries.
Holes and nonresident regions reject candidates. Regenerate affected scatter
after terrain edits or changes to neighboring residency.

`vegetation::VegetationCache` tracks these changes and rebuilds a configurable
number of regions per update. Pass all load, unload and edit notifications.
Cached instances remain available while dirty, so callers can check `is_dirty`
before displaying them. Call `invalidate_all` when the density mask changes.

`draw_batches` groups clean instances by asset variant and distance LOD. It
returns origin-relative positions, rotations and scales for renderer upload.
Thresholds must increase and remain below the maximum draw distance. This
CPU grouping does not perform frustum culling or issue GPU draws.

`gv_render_wgpu::instanced_mesh::InstancedMesh` draws indexed geometry with
per-instance transforms. Create one mesh per variant and LOD, then map each
`DrawInstance` to `MeshInstance` using its position, rotation and scale.
Upload the instances, set the origin-relative camera matrix and call `draw`
inside a pass with matching color and depth formats. The local GPU test checks
two distinct instance positions by reading back the rendered texture.

`set_texture` accepts an sRGB RGBA texture and alpha cutoff. Both the color
pass and `draw_shadow` discard pixels below the cutoff. Set the shadow camera
separately and call `draw_shadow` inside a depth-only pass. The GPU test checks
opaque and transparent shadow depth readbacks.

This standalone path uses vertex colors and simple directional lighting.
Forward PBR, shadow receiving and temporal AA integration remain open.
Foliage textures generate a full mip chain with alpha-weighted linear color
and approximate cutout coverage preservation. Coverage can only be approximated
at small mip sizes. Texture uploads are limited to 16 megapixels and 8,192
pixels per dimension.

`set_wind` enables height-based foliage bending in both color and shadow
passes. Strength ranges from 0 to 2 and local mesh Y=0 is the ground plane.
Use the same wind time and origin for both passes. Origin rebasing can shift
the spatial phase. Lighting normals follow the bend using its local Jacobian.
`set_motion_history` supplies the previous view-projection, view and wind.
`draw_motion` writes previous-minus-current UV, previous view depth and
validity to an RGBA16Float attachment. It tests against the current depth
buffer without writing depth. Use `upload_with_history` to supply previous
instance transforms in the same order as the current transforms. Plain `upload`
assumes stationary instances. Match instance identities across frames and use
a common origin for both matrices. Newly spawned instances and LOD changes
can be marked invalid with `upload_with_validity`. Invalid instances write
zero motion validity so temporal reprojection can reject their history.
`VegetationHistory::update` tracks visible instances by world XZ, variant and
LOD, and produces current and previous transforms with validity flags.
It converts both transforms to the current origin. Reset history after camera
cuts or changes to the scatter seed or asset definitions.
Enable `gv-render-wgpu/world-vegetation` and pass each history batch to
`InstancedMesh::upload_vegetation` for GPU upload with validity flags.
The `streamed_vegetation_reaches_gpu_motion_pass` test loads a terrain pack,
builds vegetation history and verifies motion output through GPU readback.

Regions use square unit-spaced samples with shared border rows. Pack entries
use `region_entry` names and contain GVT1 payloads. Missing entries are remembered
until they leave the keep radius. Invalid payloads and IO failures can be retried.

`height` samples the terrain's triangle diagonal and returns no value for holes
or nonresident regions. `brush` and `undo` return resident regions requiring
render and collision refresh. Apply undo records in reverse order.

The runtime test loads a real pack, checks shared-border edits and undo, and
verifies unloading. Height edits can be encoded through `HeightEdits` for
external persistence. The full world traversal gate remains open.
`save_edits` writes via a temporary file and rename. `load_edits` limits the
number of samples and refreshes resident regions only after validation.

The optional `physics` feature provides `WorldPhysics`, which queues loaded
and edited regions for native collision installation under a per-update budget.
Unloaded regions release their colliders immediately. Failed installs retain
the previous collider and are retried in round-robin key order. The queue uses
an ordered set and visits at most the requested number of entries per update,
avoiding a full queue sort each frame. Individual native installs can still
exceed a frame budget. Call `clear` before discarding
the bridge. The native integration test verifies edited ray hits and unload.

Invalid payloads and IO failures use exponential retry delays measured in
updates. Missing entries remain suppressed until they leave the keep radius.

Run the square traversal stress test with
`cargo run --locked --release -p gv-world --example traverse_world`.
The default generates 63,504 regions and traverses a 16 km square in a
continuous serpentine route at one 64 m region per 16.67 ms frame. This takes
about 17 minutes after pack generation. Use `-- --side 8` for a small check.
The [RTX 3050 integrated smoke result](../benchmarks/results/integrated-traversal-smoke-rtx3050.json)
completed 64 frames across 512 m with zero terrain gaps, collision misses or
hitches; p95 wall time was 3.352 ms.
`--fast` disables pacing and changes the IO workload. The report measures
world streaming update work and missing center regions. It excludes GPU
rendering, collision cooking and allocator overhead. It cannot establish the
complete production world gate on its own.

Progress messages include cumulative missing centers, hitches and peak
resident regions. Set `GV_TRAVERSAL_LOG` to append these messages to a file.
Unpaced traversal can outrun asynchronous IO, so use paced runs to evaluate
the specified movement rate.

Add `-- --prefetch --laps 3` to exercise predicted loading and repeated routes.
Alternate laps reverse direction to keep the route continuous. The Windows
soak runner builds the release example and writes a report and progress log
under `target/soak/`.

```powershell
.\tools\bench\run_world_soak.ps1 -Laps 35
```

At the default size and frame pacing, 35 laps take approximately 10 hours and
7 minutes after generation. This is a CPU streaming soak. GPU and collision
costs require separate tests. Results are only available after the run ends.

See [world partition manifests](WORLD_PARTITION.md) for cell indexing and dependency queries.

### Paced traversal acceptance check

Run `python tools/benchmarks/world_stream_gate.py --output target/world-stream-gate.json`.
The default check traverses a 24 x 24 region square twice with prefetch enabled.
It requires zero missing center regions and hitches, at most 25 resident
regions and p95 update work at or below 4 ms. Limits can be configured with
`--side`, `--laps`, `--max-p95-ms` and `--max-regions`. The script exits
nonzero when a check fails.

The [local Windows result](../benchmarks/results/world-stream-ryzen7600x.json)
passed with p95 0.179 ms, zero missing centers, zero hitches and 16 peak
resident regions. This is a paced CPU streaming check over 1.536 km per side.
It excludes rendering, physics and total process memory. The full 16 km CPU traversal result is recorded below.

Two additional local Windows 11 release gates ran on 2026-12-29. The default
24 x 24 route completed 1,152 frames over 1.536 km with p95 update work of
0.116 ms and maximum work of 0.331 ms. The 32 x 32 route completed 2,048
frames over 2.048 km with p95 work of 0.079 ms and maximum work of 0.193 ms.
Both used prefetch, had zero missing centers and hitches, and peaked at 16
resident regions against limits of 25 regions and 4 ms p95. Elapsed times were
19.489 s and 34.664 s. These are CPU streaming measurements; they exclude
rendering, physics and total process memory. Raw reports were written under
`target/world-stream-gate-20261229.json` and
`target/world-stream-gate-32x32-20261229.json`.

The [16 km CPU traversal](../benchmarks/results/world-stream-16km-ryzen7600x.json)
passed on Windows with 62,500 paced frames, zero missing centers, zero hitches,
16 peak resident regions and p95 update work of 0.085 ms. Maximum update work
was 5.923 ms. Elapsed traversal time was about 17.7 minutes after generation.
This covers one lap with prefetch. Integrated rendering, physics and total
process memory still require production validation.

A second one-lap release soak completed locally on Windows 11 on 2026-12-29.
It traversed the same 16 km route in 62,500 paced frames with prefetch, zero
missing centers, zero hitches and 16 peak resident regions. P95 update work was
0.082 ms, maximum work was 2.429 ms, and elapsed traversal time was 17.624
minutes after generation. Its raw report is at
`target/soak/20261229-143932/report.json`. This remains a CPU streaming result;
it does not cover GPU, collision, or repeated Studio project-switch stability.

### Integrated streaming smoke benchmark

Run `cargo run --locked --release -q -p gv-render-wgpu --features world-physics --example integrated_world_benchmark`.
This combines partition IO, terrain activation, native collision installation,
ray queries, forward rendering and GPU synchronization in a 4 x 4 region scene.
Pass `-- --mesh-cache-budget BYTES` to cap retained decoded mesh CPU payload.
The benchmark also reports peak retained asset-name cache storage, including
map slots and owned key/value strings.
Pass `-- --mesh-gpu-texture-cache-budget BYTES` to trim the decoded mesh cache
by estimated mip-inclusive GPU material texture bytes; active batch references
can remain alive until a later upload.
Pass `-- --background-decode` to enable bounded worker decoding.
Decode staging and upload byte budgets enable background decoding automatically.
Pass `-- --decode-staging-budget BYTES` to cap completed decodes waiting for upload; a single mesh may push the staging total over the limit.
Pass `-- --mesh-upload-byte-budget BYTES` to cap estimated per-sync geometry and texture residency admitted for upload.
Pass `-- --instance-scratch-budget BYTES` to bound retained sync scratch; zero releases it.
Pass `-- --mesh-variants COUNT` (1 to 16) to include distinct glTF assets in the decode queue workload.
The integrated workload includes 16 instances of the embedded-texture glTF mesh.
The first five of 80 frames are warmup. Wall timing includes the update and
synchronized render. Process working set is sampled after each frame on Windows
and RSS on Linux. Other platforms report no process-memory value. The sampled
peak excludes GPU VRAM and does not capture allocations between samples.
The JSON report separates logical peak resident payload bytes, resident buffer
capacity, cached streamed material texture residency and the combined tracked
GPU estimate. The stream estimate includes manifest and retained evictions.

The [local RTX 3050 release result](../benchmarks/results/integrated-world-rtx3050.json)
was refreshed on 2026-12-26. The 80-frame default-settings run recorded wall p95 0.965 ms,
79 collision hits, and 16 streamed instances of an embedded-texture glTF mesh.
Tracked scene CPU payload peaked at 2,973,474 bytes. Terrain cache and upload
snapshot peaks were 1,723,392 and 1,298,528 bytes respectively; category peaks
are sampled independently and are not additive. The shared renderer accounting APIs reported
22,165,284 GPU bytes and 367,821 retained CPU bytes (including 33,867 bytes of retained renderer shader source and 24 bytes of cached bloom bind-group handles). The GPU total includes 1,310,720 mesh-buffer bytes and 20 fallback material texture bytes, 1,048,576 fixed draw and
visibility-buffer bytes, 1,835,076 screen-attachment bytes, 17,039,392
shadow-texture bytes, 919,016 shadow-buffer bytes, 9,232 environment/probe
bytes, 140 clustered-light bytes, 8 disabled-sky bytes, and 64 cached
mesh-texture bytes.
Disabled clouds and post effects now retain 1×1
fallback targets. At 256 × 256, enabling bloom, AO, reflections, and temporal
AA raises screen attachments to 3,932,184 bytes. At 1920 × 1080 the corresponding
estimates are 55.4 MiB with those effects disabled and 118.7 MiB with all four
enabled. Cloud history adds 31.6 MiB at 1080p while clouds are enabled; off, it
uses only 16 bytes. The all-effects benchmark also verified budget rejection rollback and
cycled effect targets off and on before rendering. The tracked GPU subtotal in
that run was 24,262,392 bytes. Sampled process memory peaked at 135,176,192 bytes; this working-set sample excludes GPU VRAM.

Two additional local RTX 3050 release samples ran on Windows 11 on 2026-12-29
at 256 x 256. The default 4-region run measured 75 frames after warmup, with
0.929 ms p95 wall time, 0.355 ms p95 render work, 79 collision hits, 22,165,220
peak renderer GPU bytes, and 144,609,280 peak process RSS bytes. The larger
8-region run used two water surfaces, four mesh variants, background decoding,
and all screen effects. It measured 155 frames, with 1.136 ms p95 wall time,
0.587 ms p95 render work, 159 collision hits, 24,787,944 peak renderer GPU
bytes, and 139,870,208 peak process RSS bytes. Both completed without an
allocation or device failure; the larger run also completed effect toggling and
budget-rejection rollback. These are single-run 256 x 256 smoke samples, not a
1080p frame-time baseline or a substitute for the recorded route gate.

The bounded-cache configuration was repeated twice on the same adapter with an
8-region route, two water surfaces, 16 mesh variants, 512-byte decoded-mesh and
GPU-texture cache caps, a 512-byte decode staging cap, a 500-byte mesh-upload
cap, and zero instance-scratch retention. Both runs completed 160 frames with
159 collision hits, 158 uploads and cache evictions, zero retained mesh-cache
bytes, and zero retained instance scratch. Staging peaked at 776 bytes and one
sync's upload payload at 616 bytes because each individual mesh is indivisible
and may exceed its configured limit. P95 wall times were 0.983 and 0.934 ms;
p95 render work was 0.499 and 0.473 ms. These are 256 x 256 bounded-resource
smoke runs, not a production memory or 1080p performance gate.

Studio's resolution menu now previews this screen-target estimate for each preset
and marks choices above the configured screen-target cap before they are selected.
A 512-byte cache budget evicted the 776-byte mesh after upload, leaving zero
decoded mesh-cache bytes, 20 LRU evictions and 20 uploads across 21 scene
rebuilds. Background decoding peaked at one pending mesh, deferred none and uploaded
once over 22 scene rebuilds. The single-mesh run captured 776 bytes before renderer upload. A 16-variant
run with a 512-byte staging budget peaked at 776 bytes (one indivisible mesh
over the limit), deferred one decode, and uploaded 22 meshes over 38 scene
rebuilds. A 500-byte upload-payload budget saw a largest indivisible per-sync
payload of 616 bytes. The unbudgeted 16-variant
run admitted 1,232 estimated bytes per sync and rebuilt 32 times; byte budgeting
kept this payload to one mesh per sync and rebuilt 38 times.
With a zero-byte scene-instance scratch budget, the 16-variant background
run retained 0 scratch bytes; the previous-scene list still used 1,280 bytes.
With a zero-byte mesh cache budget, background mode uploaded 16 times with 16
LRU evictions and peaked at one pending and one deferred decode. These are
small smoke workloads; a paced 16 km integrated run and production memory
limits remain to be validated.
These are small smoke workloads; a paced 16 km integrated run and production
memory limits remain to be validated.

### Integrated 16 km traversal

Run `cargo run --locked --release -q -p gv-render-wgpu --features world-physics --example integrated_world_traversal -- --side 250`.
The benchmark generates a 250 × 250 region pack and traverses region centers in
serpentine order at one region per frame. It streams terrain asynchronously,
cooks collision on workers, steps Jolt each frame for broadphase maintenance,
raycasts the current region, and synchronizes a 256 × 256 forward render.
Terrain rendering is limited to 64 m from the camera and uses a 16 m initial
LOD distance with a maximum stride of 8. The generated pack may require about
1 GB of temporary disk space. `--reuse-pack PATH` reads an existing immutable
pack and leaves it untouched. `--physics-only` omits rendering and
`--unpaced` disables pacing for diagnostics.

The [local 16 km integrated result](../benchmarks/results/integrated-traversal-16km-rtx3050.json)
passed 62,500 frames with zero missing centers, collision misses or work
times above 16.667 ms. P95 work was 6.601 ms and maximum work was 11.272 ms.
Peak resident terrain was 20 regions. Process working set was sampled every
60 frames, peaking at 165,031,936 bytes. This excludes GPU VRAM and may miss
short allocation spikes. Wall work includes synchronized rendering and
physics. This synthetic center-to-center traversal does not establish
production visual quality, continuous movement, console performance or
performance equivalence with commercial engines.

### Continuous camera traversal

Add `--steps-per-cell 64` to interpolate between adjacent region centers
at 1 m per frame. At the 60 Hz pacing target this is 60 m/s. The default
of 1 retains the center-to-center stress test. The path turns at row ends
and remains inside the generated terrain.
Use `--width WIDTH --height HEIGHT` to set the headless render target, within
64 to 4096 pixels per dimension. The default remains 256 x 256. The JSON report
records the chosen output dimensions.

The [local continuous result](../benchmarks/results/integrated-continuous-rtx3050.json)
covered an 8 × 8 region scene with 4,033 frames. It passed with zero
missing terrain, collision misses or work-budget overruns. P95 work was
8.819 ms, maximum 13.208 ms and sampled process working set peaked at
142,057,472 bytes. This measures synthetic terrain movement with the same
render and memory limits as the integrated traversal. Camera rotation,
production assets and console hardware remain untested.

### Guarded traversal

Add --guard-traversal to hold the camera at its last accepted position until
the segment assets and terrain colliders are ready. The benchmark reports
blocked steps and whether it reached the requested endpoint. While blocked,
streaming also retains the accepted position.

The [local guarded RTX 3050 result](../benchmarks/results/integrated-guarded-rtx3050.json)
used a paced release build, a 4 x 4 synthetic region grid and velocity prefetch.
All 121 frames passed with zero collision misses, blocked steps or work-budget
overruns. P95 work was 2.432 ms. This run did not exercise a blocked move.

The [continuous guarded result](../benchmarks/results/integrated-guarded-continuous-rtx3050.json)
covered 1,009 paced frames on an 8 x 8 synthetic grid with velocity prefetch.
P95 work was 9.855 ms, maximum 12.182 ms, with zero collision misses,
blocked steps or work-budget overruns. Blocked and unknown movement decisions
are covered by a separate deterministic unit test.

The [16 km guarded result](../benchmarks/results/integrated-guarded-16km-rtx3050.json)
passed 62,500 paced center-to-center frames on RTX 3050. P95 work was
7.093 ms and maximum work was 13.627 ms. The run recorded zero blocked steps,
missing terrain, collision misses or hitches, with 20 peak resident regions.
Sampled process memory peaked at 167,272,448 bytes, excluding GPU VRAM.
This synthetic test does not establish console performance or production quality.

### Camera heading traversal

Use --follow-heading to turn the view toward accepted movement, at up to
180 degrees per second. The benchmark logs stage timings for frames exceeding
16.667 ms. The [RTX 3050 heading run](../benchmarks/results/integrated-heading-rtx3050.json)
completed 1,009 frames with zero collision misses and 12 work-budget overruns.
P95 was 10.233 ms and maximum was 35.492 ms. The run failed the timing gate.
Scene synchronization and synchronized rendering both contributed to slow
frames. Further profiling is needed to separate GPU work from scheduling.

Terrain range selection retains previously visible regions through the
configured hysteresis margin. This reduces boundary toggling. The [follow-up
heading run](../benchmarks/results/integrated-heading-range-hysteresis-rtx3050.json)
still exceeded the timing gate on 9 of 1,009 frames, with p95 10.262 ms and
maximum 27.595 ms. Timing varies between runs, so the hitch count alone does
not establish a performance improvement. Collision checks passed.

Scene snapshot comparison now skips identical blocks of 64 vertices. The
[upload profile](../benchmarks/results/integrated-heading-upload-profile-rtx3050.json)
recorded 372 full uploads and 3 vertex updates in 1,009 frames. The run had
4 timing overruns, p95 9.310 ms and maximum 42.651 ms. The timing gate remains
failed. Full uploads are the next optimization target.

Mesh uploads reuse existing vertex, previous-position and index buffer
allocations when capacity permits. Buffers grow to a power-of-two capacity
within device limits. Full data writes still occur on topology changes.
The [buffer reuse run](../benchmarks/results/integrated-heading-buffer-reuse-rtx3050.json)
recorded 372 full uploads, 11 timing overruns and zero collision misses across
1,009 frames. P95 was 6.917 ms. The timing gate remains failed and allocation
reuse can retain extra GPU memory.

Two additional local RTX 3050 release routes ran on Windows 11 on 2026-12-29
with a 16 x 16 region grid, 16 steps per cell, corridor prefetch, and the
benchmark's 256 x 256 renderer. Both traversed 1.024 km, reached the endpoint
in 4,081 frames, and had zero missing terrain, collision misses, or hitches.
The plain corridor-prefetch route recorded 6.756 ms p95 wall work, 11.132 ms
maximum work, and 151,719,936 bytes peak sampled process RSS. The guarded route
with heading-follow enabled recorded 7.097 ms p95 and 10.147 ms maximum work,
with 151,777,280 bytes peak sampled RSS. Both installed 1,049 colliders and
peaked at 35 resident regions. These synthetic 256 x 256 runs exercise the
slice-scale route but do not establish production-asset or 1080p performance.

Three more release samples used the same 1.024 km route at 1920 x 1080. All
reached the endpoint with zero missing terrain or collision misses. The default
LOD interval had 7 hitches, 8.617 ms p95 wall work, and 19.564 ms maximum work.
LOD interval 8 reduced full scene uploads from 1,520 to 987 but still had 7
hitches, 8.537 ms p95, and 19.414 ms maximum work. The guarded heading-follow
sample had 16 hitches, 7.988 ms p95, and 55.033 ms maximum work. All three had
zero collision misses; these runs failed the 16.667 ms frame-time gate. The
logged slow frames are in the synchronized render stage, which combines CPU
submission and waiting; GPU execution time is not isolated by this benchmark.
The 1080p hitch samples were recorded on this local Windows 11 RTX 3050 and
need a profiling pass to separate GPU work, driver stalls and host scheduling.

An opt-in diagnostic run with `--gpu-timestamps` enabled timestamp queries for
the opaque-through-tonemap render passes. On the same 1.024 km guarded,
heading-follow route, it recorded 4,081 frames, zero terrain or collision
misses, 8 hitches, 8.619 ms p95 wall work, and 28.849 ms maximum work. GPU pass
time was 6.231 ms p95 and 23.369 ms maximum; sampled process RSS peaked at
229,515,264 bytes. Timestamp readback waits every frame and changes the timing
profile, so these are diagnostic measurements rather than a comparable normal
run. They show that most render passes fit the 16.667 ms target while rare
GPU-pass spikes and synchronous CPU-side work still exceed it. The integrated
benchmark now reports timestamp sample count, p95, and maximum when this flag
is enabled.

### Terrain LOD update cadence

The optional LOD interval reevaluates existing region strides every N scene
sync calls. New regions are evaluated immediately. The default is one call.
A larger interval can delay detail refinement by up to N - 1 calls.

Run the heading benchmark with --lod-interval 8. The [local result](../benchmarks/results/integrated-heading-lod-cadence-rtx3050.json)
recorded 235 full uploads versus 372 in the preceding interval-one run.
Three frames exceeded the timing budget, so the timing gate remains failed.
This single run does not establish a stable timing improvement.

### Cell map

Append --map 2 to the cell inspection command for a live 5 x 5 map.
Radius values range from 0 to 8. The map updates when asset states change
and exits when all selected cells are ready or a blocker is detected.

Use --watch 2 to keep the map open. Enter w, , s or d and press
Enter to move the selected cell. Enter q to quit. Movement outside the
manifest is ignored.

### Cell inspection

Inspect a cell and its dependencies with
cargo run --locked -p gv-world --example partition_inspect -- MANIFEST.gwp PACK.gvs CELL_X CELL_Z.
The command prints asset state changes and exits when ready, blocked or timed
out. The manifest uses GWP1 and the asset pack uses GVS1.

### Predicted partition prefetch

`PartitionStream::update_camera_with_prefetch` prioritizes current camera
cells, then adds cells around a caller-supplied predicted position. Invalid
predictions leave the stream unchanged. Prefetch can increase residency and
uses the existing IO and byte budgets.

Run the continuous benchmark with `--side 8 --steps-per-cell 16 --prefetch-frames 64`.
The [local result](../benchmarks/results/integrated-prefetch-rtx3050.json)
passed 1,009 frames with zero missing terrain, collision misses or budget
overruns. P95 work was 9.626 ms with 40 peak resident regions and
144,699,392 sampled process bytes. The benchmark uses a known path for
prediction. Real camera prediction errors and console budgets remain untested.

### Camera velocity prediction

`CameraPredictor` estimates horizontal velocity from timed samples and
supports exponential smoothing, a maximum lookahead distance and resets
after teleports or long sample gaps. Invalid samples leave history unchanged.
On discontinuity, pass no predicted position to partition streaming.
Call `reset` when switching cameras or rebasing coordinates.

The [local velocity prefetch result](../benchmarks/results/integrated-velocity-prefetch-rtx3050.json)
passed 1,009 frames with zero collision misses or budget overruns, p95
9.728 ms and 35 peak resident regions. Run with
`--side 8 --steps-per-cell 16 --velocity-prefetch`. The benchmark uses
fixed sample intervals and a synthetic path. Prediction accuracy under
real player input remains unmeasured.

### Measuring camera prediction error

Run `cargo run --locked --release -q -p gv-world --example camera_prediction_report`
for a synthetic turn, stop and teleport trajectory. Supply a CSV path as the
final argument to evaluate recorded camera positions. The CSV header is
`seconds,x,z`, with strictly increasing timestamps in seconds and horizontal
positions in meters. Use `-` to read standard input.

The report compares forecasts against interpolated future positions and skips
forecasts crossing discontinuities or the end of the recording. The
[synthetic result](../benchmarks/results/camera-prediction-synthetic.json)
has 539 evaluated forecasts and p95 error of 4.808326 m at a 0.5 s horizon.
Player recordings remain necessary to assess real input accuracy.

### Studio camera capture

In G-VISION Studio select **Capture camera**, orbit or zoom the viewport,
then select **Stop camera capture**. Studio writes a new CSV in its current
working directory and displays the saved path. The capture records horizontal
eye positions in meters with elapsed timestamps. Files are created locally
without overwriting existing recordings.

Evaluate the file using
`cargo run --locked --release -q -p gv-world --example camera_prediction_report -- PATH`.
Studio orbit capture provides real editor input. Gameplay camera recordings
and production prediction accuracy remain to be validated.

### Gameplay camera recording

The sandbox can export its ECS camera trajectory with
`cargo run --locked -p gv-sandbox -- --camera-recording camera.csv`.
The destination must be a new file. Pass it to the camera prediction report
described above. Sandbox timestamps use simulation ticks at 60 Hz.

The [sandbox result](../benchmarks/results/gameplay-camera-sandbox.json)
recorded 120 ticks and evaluated 89 forecasts with p95 error of 1.434383 m.
This uses scripted movement and a simulated camera. Live player-input
recordings and production camera behavior remain unvalidated.

### Interactive world camera

The World View example uses measured camera motion for prefetch. Run
`cargo run --locked -p gv-render-wgpu --example world_view`.
Move with WASD and turn with arrow keys. Press F10 to start or stop a
timestamped CSV capture. The terminal prints the file path under `target`.
Use that path with the camera prediction report command above.

The viewer smoke test passed locally. Manual player-input capture and
production gameplay accuracy remain unmeasured.

### Bounded request planning

The terrain planner retains only the requested nearest candidates in a bounded
heap. Zero-budget updates skip the load-area scan. Prefetch filters against
the camera keep radius before selecting candidates. Ordering remains squared
distance followed by coordinates.

Run `cargo run --locked --release -q -p gv-terrain --example stream_planner_benchmark`.
The [local result](../benchmarks/results/stream-planner-bounded.json) compared
an empty radius-64 stream with a simplified full-sort reference over 100
iterations. At budget 8 the measured mean was 0.030 ms versus 0.448 ms.
These timings cover planning only and depend on hardware and residency.

### Nearest-ring request search

The planner visits square rings around the request center and stops when
unvisited cells cannot outrank the current candidates. Distance ties retain
coordinate ordering. Tests compare the results with a full sort, including
filtered prefetch and world boundaries.

The [local radius-64 result](../benchmarks/results/stream-planner-rings.json)
measured 0.000264 ms per plan at budget 8 against 0.411530 ms for a simplified
full-sort reference. This empty-stream microbenchmark excludes IO and
resident-region workloads.

## Runtime resident budget

`WorldPartition::memory_bytes` reports manifest record storage, dependency
capacity, asset-name slots and string capacities. BTreeMap nodes and allocator
bookkeeping are excluded from this estimate. Partition construction also caps
the combined dependency and asset item count at 1,000,000 across all cells;
decoding enforces the same limit before allocating the remaining cell lists.

`PartitionStream::set_resident_budget` changes the resident payload limit at
runtime. Shrinking releases lower-priority assets first. Propagate the returned
`released` names to runtime resource owners. The limit must be at least the
configured maximum asset size. Growing the budget allows blocked assets to be
requested on subsequent updates. In-flight reads are outside this resident limit.
Evicted-payload weak-handle bookkeeping is collected once at the start of a
stream update or budget change, so unloading many assets does not rescan the
retired list for every release. `retained_evicted_bytes` uses saturating
accounting for payloads still held by consumers.
`payload_memory` reports partition manifest capacity, logical resident/evicted
payload bytes, and the retained `Vec` capacities for those buffers.
`accounted_upper_bound` combines tracked retained capacities with outstanding
read reservations and the retained weak-handle tracking vector; allocator
bookkeeping, worker scratch and decoded runtime resources are excluded. The
integrated world benchmark emits separate peak
fields for resident bytes, resident capacity, retained evictions, retained
eviction capacity, retired-handle storage, manifest storage and the combined
estimate.

### In-flight read reservations

Use `set_in_flight_budget` to bound outstanding decoded payload reservations.
Until a worker opens the pack, requests reserve the configured maximum asset
size. Once the validated index is available, new requests reserve their decoded
size up to that limit. Missing entries still occupy a request slot. Each
reservation stays charged through cancellation until the completion is polled.
Shrinking the budget lets existing reads drain. Each worker uses at most 64 KiB
of compressed input scratch in addition to decoder state and the output buffer.

### Camera corridor prefetch

Run the integrated traversal diagnostic with `--corridor-prefetch` to enable velocity prediction and request intermediate cells along the predicted path. The JSON report includes `corridor_prefetch`. This mode can be combined with `--guard-traversal`.

Example

```sh
cargo run --release --locked -p gv-render-wgpu --features world-physics --example integrated_world_traversal -- --side 8 --steps-per-cell 16 --corridor-prefetch
```

Validate guarded physics-only corridor traversal with the report gate. The default build is release; use `--debug` for a quick smoke check.

```sh
python tools/benchmarks/corridor_traversal_gate.py --output benchmarks/results/corridor-traversal.json
```
