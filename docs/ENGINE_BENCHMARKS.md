# Engine benchmark targets

## Mesh vertex update bandwidth

Run `cargo run --locked --release -p gv-render-wgpu --example mesh_update_benchmark`.
The local RTX 3050 run measured p95 wall time of 2.8044 ms for 99,999 vertices
and 0.2008 ms for a 256-vertex range. Each mode used 20 measured samples after
three warmups. The timer includes CPU bounds updates, buffer submission and GPU
synchronization. It excludes drawing and frame presentation. Full updates ran
first, so these figures are a local synthetic comparison.

A later run on the local RTX 3050 measured 4.3144 ms full-update p95 and
0.2033 ms for the 256-vertex range. The variation between full-update runs is
recorded here without claiming an improvement; partial-range results remained
near 0.2 ms.

## Dense ECS update and join

Run `cargo run --locked --release -p gv-ecs --example dense_benchmark`.
The local Windows release run updated 100,000 components and joined 25,000
matching entities per sample. Across 30 samples, p50 was 0.3943 ms and p95
was 0.4470 ms. Timing excludes entity creation. A background terrain soak was
running. This synthetic workload measures CPU iteration only.

A subsequent release run with capacity reservation measured p50 0.3993 ms
and p95 0.7950 ms. Individual runs show timing variability and do not establish
a speedup from reservation.

## COWT frame graph compiler

The local release run of `cargo run --locked --release -p gv-render --example frame_graph` measured 1000 compilations of a 32-pass chain in 2.5337 ms, using two transient slots. This measures CPU compilation only. See [frame graph limits](FRAME_GRAPH.md).

## COWT GPU frustum compute

Run `cargo run --locked --release -p gv-render-wgpu --example culling_benchmark -- 1000000`.
This compute-only workload submits one million AABBs and waits for completion. On an NVIDIA GeForce RTX 3050 the local ten measured submit-and-wait samples ranged from 0.3214 to 2.0351 ms. The first three runs were warmups. This includes CPU submission and synchronization. It excludes drawing and is not the 1M visible-instance render gate.

The GPU test `cargo test --locked -p gv-render-wgpu --lib matches_cpu_reference_and_resets_indirect_count -- --ignored` compares compacted indices with the CPU reference and verifies indirect count reset. Output order is unspecified.

The forward renderer supports opt-in GPU culling through `set_gpu_culling(true)`. The opaque box draw consumes GPU-generated indirect arguments and gathered instances. Shadow culling and Studio visibility counters still use the CPU. Set `GV_GPU_CULLING=1` when running the GPU scene benchmark to exercise this path.

On the local RTX 3050, the 256-box GPU-culling scene recorded opaque-through-tonemap p50 0.026624 ms, p95 0.029696 ms and p99 0.029696 ms over 297 samples. These timestamps exclude the preceding compute passes. The final capture passed visual comparison with zero differing pixels.

## COWT visible instance scene

Run `python tools/benchmarks/instance_gate.py --machine local-windows-cpu --output target/instance-gate.json`.
The synthetic scene places 1,001,000 single-triangle instances inside the clip volume and draws them indirectly into a 1024 by 1024 target. Every frame verifies the GPU-generated instance count. The wall time includes culling, rendering, submission, synchronization and count readback. GPU timestamps cover the render pass only. Three warmups precede twelve measured frames.

The local RTX 3050 report recorded wall p50 1.32055 ms and p95/p99 1.4944 ms. Render GPU p50 was 0.881664 ms and p95/p99 0.882688 ms. Raw samples are in `benchmarks/baselines/instance-gate-rtx3050.json`. This scene uses procedural triangles and a simple shader. It does not measure full material, shadow, foliage or world streaming costs.

## COWT depth pyramid

Run `cargo run --locked --release -p gv-render-wgpu --example depth_pyramid`.
The local RTX 3050 run measured 0.2564 to 0.2799 ms for depth clear, pyramid encoding, submission and synchronization over ten samples at 1920 by 1080. This is wall time for eleven levels. See [depth pyramid](DEPTH_PYRAMID.md) for limits.

## COWT occlusion filter

Run `cargo run --locked --release -p gv-render-wgpu --example occlusion_benchmark`.
The local RTX 3050 run measured 0.4026 to 0.4476 ms over ten samples for a synthetic 100,000-bound workload. This includes depth clear, frustum culling, pyramid construction, filtering, submission and synchronization. See [occlusion filtering](OCCLUSION.md) for limits.

The integrated 256-box Hi-Z scene recorded wall p50 0.3433 ms, p95 0.4515 ms and p99 1.8064 ms on the local RTX 3050 over 297 samples. Its final capture matched the visual reference. The wall metric includes the prepass, compute, render, timestamp readback and synchronization. Raw samples are in `benchmarks/baselines/hiz-boxes-rtx3050.json`.

## COWT GPU LOD selection

Run `cargo run --locked --release -p gv-render-wgpu --example lod_benchmark`.
The local RTX 3050 run measured 0.1473 to 0.1666 ms over ten samples for frustum and two-level LOD selection of 100,000 bounds, including submission and synchronization. This workload excludes drawing. See [GPU LOD limits](GPU_LOD.md).

The integrated 256-box LOD scene recorded wall p50 0.196 ms, p95 0.2443 ms and p99 0.4903 ms on the local RTX 3050 over 297 samples. Wall time includes selection, gathering, rendering and readback. The GPU render timestamp excludes selection and gathering.

### Box LOD crossfade

A local RTX 3050 run of the integrated 256-box scene used thresholds 15 and
22 and 297 measured frames per mode. Hard LOD wall p50 was 0.2141 ms and
p95 was 0.2337 ms. Crossfade wall p50 was 0.2315 ms and p95 was 0.2473 ms.
These single-run measurements include selection, gathering, rendering and
readback. They are sensitive to GPU and host load. Raw samples are in
[the baseline](../benchmarks/baselines/lod-crossfade-rtx3050.json).

Run with `GV_GPU_LOD_BAND=1` for hard LOD and
`GV_GPU_LOD_CROSSFADE=1` for crossfade using the same band.

## COWT meshlet construction

Run `cargo run --locked --release -p gv-render --example meshlet_benchmark`.
The local release run clustered 32,768 triangles into 533 meshlets. Ten build samples ranged from 1.9696 to 3.5717 ms. See [meshlet construction](MESHLETS.md) for limits.

The standalone GPU meshlet render benchmark `cargo run --locked --release -p gv-render-wgpu --example meshlet_render` measured 0.1379 to 0.1484 ms on the local RTX 3050 across ten submit-and-wait samples. The grid contains 533 clusters and 32,768 triangles. A pixel readback verifies rendered output.

## COWT transient buffer reuse

The local release run of `cargo run --locked --release -p gv-render-wgpu --example transient_buffers` measured 10,000 prepares in 1.5112 ms with two allocated slots for a 32-pass chain. This measures CPU reuse checks after initial allocation.

The corresponding texture reuse benchmark measured 10,000 prepares in 1.2600 ms with two slots. Forward HDR and depth target allocation now uses the texture pool. The benchmark measures CPU reuse checks.

G-VISION tracks rendering, streaming, simulation and editor performance. Comparative results require matching workloads and verified reference measurements.

## Test protocol

Use identical hardware, resolution, scene geometry, materials, lighting, quality settings and camera paths. Record engine versions, driver, OS, build flags and scene hashes. Run a warmup followed by at least five measured runs.

| Area | Measurements |
| --- | --- |
| Rendering | Median and 99th percentile frame time, GPU time, visual comparison |
| Streaming | Load time, peak memory, frame stalls during traversal |
| Simulation | CPU frame time and determinism at fixed entity counts |
| Editor | Scene load time, edit latency, shader compile time |

Archive raw measurements and images with each run. Compare only matching workloads and report failures and missing reference data. Passing requires meeting agreed quality and performance thresholds on the same hardware.

## CPU terrain workload

Run `python tools/benchmarks/run.py --machine <hardware-config-id> --output target/terrain.json` from the workspace root. The release workload generates 64 regions of 65 by 65 vertices, then extracts triangles. Heights follow a deterministic integer formula in `crates/gv-terrain/examples/benchmark.rs`. It uses two warmups and ten measured runs. This measures CPU generation and extraction only.

For a comparison, implement the same geometry and timing boundaries in the reference engine and export the same JSON fields. Use an identical machine identifier, OS, release build label, workload identifier and triangle count. Record the reference engine version and driver in the report metadata. Then run with `--reference reference.json --max-ratio 1.0`. The process exits with status 1 when median or p99 exceeds the allowed ratio. Matching metadata does not prove equivalent work. Review the reference implementation and raw samples before accepting results.

## Terrain streaming planning

Run `cargo run --locked --release -q -p gv-terrain --example streaming_benchmark`.
The workload follows 256 camera positions, plans requests, simulates successful completions and releases distant regions. It compares allocating convenience methods with reused output buffers over the same path and reports retained capacity for the reusable case. Two warmups precede ten measured runs for each path. It excludes disk access, decoding, rendering and actual resource lifetime costs. Use the same path, radii, budgets and completion policy for reference measurements.

## COWT CPU frame traversal

Run `python tools/benchmarks/cowt.py --machine local-windows-cpu --output target/cowt-report.json`.
The fixed 120-step terrain path includes region generation, geometry extraction and eviction. Each sample measures CPU work for one step. The report includes nearest-rank p95 and p99, median p50, maximum and hitches over the configured threshold. Peak payload bytes count owned terrain and geometry vector capacities. They exclude allocator overhead, hash tables, GPU memory and process memory.

For a regression check add `--baseline benchmarks/baselines/terrain-cpu-local.json --max-ratio 1.5`. This baseline was measured locally in a release build on Windows 11. Use it only on the same hardware and power profile. The machine identifier is supplied by the operator and does not independently verify hardware. The dedicated CI job requires the matching self-hosted runner and the repository variable `COWT_BENCHMARK_RUNNER=enabled`. Hosted runners execute metric unit tests. The dedicated benchmark gate remains unverified until that job runs successfully.

The stored baseline is CPU-only and does not establish GPU performance or visual quality.

## COWT GPU scene and visual regression

Run `python tools/benchmarks/cowt.py --machine local-windows-cpu --output target/cowt-report.json --gpu --baseline benchmarks/baselines/cowt-local-gpu.json --visual-baseline benchmarks/reference/boxes-256-path.rgba --max-ratio 1.5`.

The headless 256 by 256 scene renders 256 boxes along a fixed 33-position camera path. One cycle warms up the renderer and nine cycles provide 297 samples. CPU time covers frame encoding and submission. GPU timestamps cover opaque through tonemap and exclude shadows, readback and queue wait. Unsupported timestamp queries are reported as null and cannot pass a GPU baseline comparison. Readback is synchronous for measurement and affects throughput.

The visual reference is tightly packed RGBA8 from the last camera position. Comparison allows a difference of 3 per channel and at most 0.1 percent of pixels above that tolerance. Review visual changes before replacing the reference.

The stored GPU baseline was measured on an NVIDIA GeForce RTX 3050. It recorded GPU p50 0.028672 ms, p95 0.029696 ms and p99 0.031744 ms. CPU submission p50 was 0.0539 ms, p95 0.0844 ms and p99 0.1126 ms. These timings describe this small headless scene only. Matching adapter names alone cannot verify driver or power settings. Use the same machine and driver for comparisons.

Hosted Windows CI compares the CPU traversal against `benchmarks/baselines/terrain-cpu-windows-ci.json` with a 2.0 ratio limit. The baseline was collected on a hosted runner and runner hardware can vary. GPU and visual gates require the optional dedicated runner. Baseline updates require review of raw samples and runner configuration.

## Indexed material table

Run `cargo run --locked --release -q -p gv-render-wgpu --example material_table`.
The example uploads two material records and two 2 by 2 sRGB texture layers with generated mipmaps, draws two instances and checks their colors through GPU readback. It measures CPU encoding, submission and synchronous GPU completion for a 64 by 32 output after three warmups. Ten local RTX 3050 samples ranged from 0.0635 to 0.0677 ms. The timed loop excludes uploads and mip generation. The workload does not measure production shading.

The portable implementation indexes layers of a single texture array. Layers share dimensions and format. The table is also available through the indexed forward mesh path described below.

## Indexed forward mesh rendering

Run `cargo run --locked --release -q -p gv-render-wgpu --example indexed_forward`.
The 256-triangle, two-draw scene renders at 256 by 256. After three warmups, twenty samples measure frame encoding, submission and synchronous device completion with cached shadows. The JSON includes estimated material GPU payload bytes: 136 bytes for the two records and color array, or 296 bytes when all four PBR arrays are enabled. Local RTX 3050 samples ranged from 0.1310 to 0.1836 ms. This workload excludes initial uploads and shadow-map rebuilding.

Indexed color is multiplied by the existing per-draw base texture and vertex color. The same indexed alpha participates in shadow masking. Record and layer updates invalidate cached shadows. Array layers share dimensions and format. Record factors multiply metallic, roughness and emissive strength. Optional indexed PBR arrays are enabled with GV_INDEXED_PBR=1. In a local RTX 3050 run the indexed PBR samples ranged from 0.1160 to 0.1662 ms. This small run is not a reliable comparison of the two modes.

## Pillar 2 acceptance evidence

The local RTX 3050 instance gate passed with 1,001,000 visible triangle instances. Run `cargo run --locked --release -q -p gv-render-wgpu --example instance_gate`. The recorded run has twelve measured frames after three warmups. Nearest-rank wall p50 was 1.2828 ms, p95 1.3444 ms and p99 1.3444 ms. Render-pass GPU p50 was 0.891904 ms, p95 0.892928 ms and p99 0.892928 ms. Raw samples are in [the local result](../benchmarks/results/instance-gate-rtx3050.json).

Wall time includes culling, draw submission, synchronization and count readback. GPU timestamps cover the render pass only. The scene is synthetic and excludes production assets and lighting. Twelve samples provide limited tail estimates.

The separate mixed-visibility test compares the complete sorted GPU index list with the CPU reference over 1,001,000 bounds. Run `cargo test --locked -p gv-render-wgpu --lib million_bounds_match_cpu_reference -- --ignored` on a GPU machine. Both checks passed locally. Hosted GPU verification remains dependent on a GPU runner.

## CPU light clusters

Run `cargo run --locked --release -q -p gv-render --example light_clusters`.
The fixed 1920 by 1080 scene uses 1,024 point lights, 16-pixel tiles and 24 logarithmic depth slices. The local release run produced 1,630,448 light links. Ten samples after three warmups ranged from 3.5169 to 5.1729 ms. This measures CPU assignment and allocation. GPU upload and shading are excluded.

## Clustered forward mesh lighting

Run `cargo run --locked --release -q -p gv-render-wgpu --example clustered_forward`.
The 256 by 256 scene uses 1,024 point lights and 256 triangles. The camera changes each frame to force CPU grid rebuilding. Wall time includes assignment, uploads, rendering, submission and synchronous completion. On the local RTX 3050 the measured samples ranged from 2.83 to 4.12 ms. This synthetic scene uses a translated orthographic projection and cached shadows.

A GPU readback test compares clustered shading with the existing single-point-light path and checks a second light's contribution. Cluster assignment remains CPU-based. Box and spot lighting do not use the cluster grid.

## Directional cascade projections

Run `cargo run --locked --release -q -p gv-render --example shadow_cascades`.
The local release run built four cascade projections 10,000 times in 4.629 ms. This measures CPU projection construction only. It excludes shadow rendering and filtering.

The GPU depth-array sample runs with `cargo run --locked --release -q -p gv-render-wgpu --example directional_shadow_gpu`. On the RTX 3050, two 64 by 64 cascade passes took 0.0817 to 0.1075 ms over ten samples including submission and synchronous completion. GPU readback confirmed a center depth of 0.49806553. This sample excludes forward shadow sampling.

## Integrated directional cascades

Run `GV_CASCADES=1` with `cargo run --locked --release -q -p gv-render-wgpu --example gpu_benchmark` in a shell supporting that environment assignment. The workload uses 256 boxes, four 512 by 512 shadow layers and a moving camera. The local RTX 3050 run recorded 297 frames with wall p50 0.208 ms, p95 0.2779 ms and p99 0.3557 ms using nearest-rank percentiles. Wall time includes submission and synchronization. The GPU timestamp interval excludes the shadow pass.

All casters are drawn in each cascade. These measurements cover the synthetic box scene. Cascade-specific visual regression and larger scenes remain to be measured.

With per-cascade caster culling enabled, a repeat of the 256-box, four-layer benchmark recorded wall p50 0.2219 ms, p95 0.282 ms and p99 0.3549 ms over 297 frames on the RTX 3050. Timing variation prevents attributing the difference from the earlier run to culling. The GPU readback test compared culled and uncullled output with off-frustum box and mesh casters.

## Directional cascade visual regression

Run `python tools/benchmarks/cascade_visual.py --baseline benchmarks/reference/cascades --output target/cascade-visual-report.json`.
The scene captures three 256 by 256 views and eight consecutive frames at a fixed camera. Reference comparisons allow channel error up to 3 and 0.1 percent of pixels above tolerance. The fixed-camera sequence requires exact equality. The RTX 3050 reference run and repeat produced zero differing pixels across all views and fixed frames. This checks a synthetic scene on the reference adapter. The dedicated GPU CI job runs it when enabled.

## Local shadow atlas allocation

Run `cargo run --locked --release -q -p gv-render --example shadow_atlas`.
The CPU allocator reconciled 256 spot and point requests over 120 frames with one changing ID per frame. The local release run took 3.2904 ms total and allocated 375 light entries including the initial population. GPU rendering and atlas clears are excluded.

## Local shadow atlas GPU sample

Run `cargo run --locked --release -q -p gv-render-wgpu --example local_shadow_atlas`.
On the RTX 3050, ten synchronized two-tile passes took 0.0679 to 0.0726 ms each. GPU readback verified tile isolation, guard depth and filtered visibility. This sample excludes integrated scene lighting.

## Forward spot shadows

Set `GV_SPOT_SHADOW=static` or `GV_SPOT_SHADOW=dynamic` when running the release `gpu_benchmark` example. The 256-box scene uses a moving camera and a 256-pixel spot shadow tile. Dynamic mode moves the light every frame.

On the RTX 3050, 297 steady samples recorded static wall p50 0.1347 ms and p95 0.1566 ms. Dynamic wall p50 was 0.1623 ms and p95 0.1795 ms. CPU submission p50 was 0.0478 ms static and 0.0625 ms dynamic. Wall time includes synchronization. The GPU timestamp interval excludes shadow rendering.

## Clustered point shadows

Set `GV_POINT_SHADOW` to `unshadowed`, `static` or `dynamic` when running the release `gpu_benchmark` example. The scene has 256 boxes and two clustered point lights. Shadowed modes use twelve 128-pixel tiles in a 512-pixel atlas. Dynamic mode moves one light each frame.

The RTX 3050 unshadowed run recorded wall p50 0.1376 ms and p95 0.1462 ms over 297 steady samples. With adjacent-face filtering enabled, the static run recorded p50 0.1519 ms and p95 0.1989 ms. Dynamic mode recorded p50 0.2756 ms and p95 0.3801 ms. CPU submission p50 was 0.1374 ms in dynamic mode. Wall time includes synchronization and shadow rendering. Separate runs can vary with GPU scheduling.

The synthetic seam sample returned visibility values of 0, 0.42857143, 0.57142854 and 1 for two interior positions and two positions near a cube boundary.

## Environment lighting

Run `cargo run --locked --release -q -p gv-render-wgpu --example environment_lighting`.
The default procedural environment bake took 26.5482 ms on the local machine. Three PBR spheres rendered at 512 by 256 on the RTX 3050 with synchronized wall p50 0.1795 ms and p95 0.2185 ms over 120 samples. The bake includes cube filtering, diffuse SH and the BRDF table. Frame timing excludes the bake.

## Automatic exposure

With `GV_AUTO_EXPOSURE=1`, the release `gpu_benchmark` scene recorded wall p50 0.2623 ms and p95 0.2795 ms on the RTX 3050 over 297 steady samples. The 256 by 256 scene includes histogram construction, adaptation and synchronization. CPU submission p50 was 0.0675 ms.

## HDR bloom

With `GV_BLOOM=1`, the release `gpu_benchmark` scene recorded wall p50 0.1739 ms and p95 0.1869 ms on the RTX 3050 over 297 steady samples. The timing includes extraction, two blur passes and synchronization at 256 by 256.

## Color grading

With `GV_COLOR_GRADE=1`, the release `gpu_benchmark` scene recorded wall p50 0.1248 ms and p95 0.1421 ms on the RTX 3050 over 297 steady samples. Grading runs in the tone-mapping pass.

## Screen-space ambient occlusion

With `GV_AO=1`, the release `gpu_benchmark` scene recorded wall p50 0.1906 ms and p95 0.2024 ms on the RTX 3050 over 297 steady samples. The 256 by 256 pass uses eight directions and four steps.

## Screen-space reflections

On the RTX 3050, the 256-box 256 by 256 release benchmark recorded 297
synchronized samples. With SSR disabled, wall p50 was 0.1847 ms and p95 was
0.2175 ms. With `GV_SSR=1`, wall p50 was 0.2325 ms and p95 was 0.2974 ms.
These runs include the surface attachment in both modes. The box workload
has limited reflective surfaces and does not represent a full open-world scene.

## Temporal antialiasing and normal-aware occlusion

With `GV_TAA=1` and `GV_AO=1`, the 256-box release benchmark on the RTX 3050
recorded wall p50 0.2923 ms and p95 0.3275 ms over 297 synchronized samples.
This includes both effects and does not isolate their individual costs.

## Photometric lighting

With `GV_QUALITY_PHOTOMETRIC=1`, the 256 by 256 lighting quality scene used a
100,000 lux sun, 1,200 lumen point light, 2,000 lumen spot and EV100 15.
The RTX 3050 run recorded synchronized wall p50 0.6719 ms and p95 2.3521 ms
over 16 samples. This short run includes occasional scheduling delays.

## Lighting visual gate

The RTX 3050 lighting quality scene at 256 by 256 passed both reference captures and eight consecutive fixed-camera captures with zero differing pixels. The latest 16-frame synchronized run measured wall p50 0.6796 ms and p95 0.9300 ms. This is a local synthetic-scene result. Reference portability and dedicated GPU CI remain limited as described in [lighting visual quality](LIGHTING_VISUAL_QUALITY.md).

## Atmosphere reference

The release CPU sweep evaluated 1,441 one-minute solar positions in 5.853 ms.
The largest adjacent radiance difference was 0.00039824 for the fixed view at
45 degrees latitude and zero declination. This measures the CPU reference,
not GPU cost. See [atmosphere](ATMOSPHERE.md) for approximation limits.

## Atmosphere GPU costs

The 256 by 256 release box scene on the RTX 3050 used the same horizon
camera path for all modes. Each run collected 297 steady frames. GPU pass
p50 / p95 in milliseconds were 0.035840 / 0.036864 for baseline,
0.041984 / 0.043008 for sky, 0.471040 / 0.483328 for sky plus clouds,
and 0.048128 / 0.049152 for fog. Wall p50 was 0.1479, 0.2061, 0.6107
and 0.1615 ms respectively. These are whole-pass measurements from separate
runs, with CPU sky baking excluded. Cloud settings are in the benchmark example.

Run the release `gpu_benchmark` example with `GV_ATMOSPHERE_BENCH=1` and
optionally `GV_SKY=1`, `GV_CLOUDS=1` or `GV_FOG=1` in separate runs.

## Solar day visual sweep

The local RTX 3050 fixed-view sky test sampled 289 frames at five-minute
intervals across 24 hours at 64 by 64. The largest adjacent 8-bit channel
change was 9, below the limit of 12. Midnight matched exactly. This test
covers the sky background. Full scene and weather sweeps remain open.

The fixed synthetic weather scene sweep sampled 289 frames at five-minute
intervals with clouds, fog, wetness and synchronized sunlight. The maximum
adjacent channel step was 14/255 against a limit of 32 on the RTX 3050.
Wind was zero and precipitation was disabled.

Additional RTX 3050 GPU pass measurements over 297 steady frames at 256 by
256 recorded p50 / p95 of 0.035840 / 0.036864 ms for wet materials and
0.040960 / 0.041984 ms for 1,024 precipitation sprites. The matching
baseline was 0.035840 / 0.036864 ms. Wetness has no separately timed pass.
Run the release benchmark with $env:GV_WET='1' or $env:GV_PRECIPITATION='1'.

## Terrain streaming stress

The release stream_world example traversed 16,320 meters in 256 paced
steps using synthetic 65 by 65 regions, two IO workers and a 16.67 ms
work budget. The local run recorded 0.580 ms maximum work, zero hitches,
zero missing center regions and 342,225 bytes peak tracked payload.
The test covers a linear route and excludes rendering, collision and allocator
overhead. It does not establish the full 16 by 16 km world gate.

After retaining the index per IO worker, another local run recorded 0.978 ms
maximum work, zero hitches and zero missing centers with the same payload peak.
These individual runs do not establish a performance improvement.

## Square world traversal

The local release CPU traversal covered a 16 km square in 62,500 paced
frames. It recorded 5 missing center regions, 1 work frame above 16.67 ms,
15 peak resident regions, 0.124 ms p95 work and 30.923 ms maximum work.
Elapsed traversal time was 1,068,150 ms. Other builds and tests ran on the
machine during this measurement. The baseline used no predicted prefetch.
The gate remains partial. Rendering, collision cooking and allocator overhead
are outside the measurement. See [world streaming](WORLD_STREAM.md) for the
repeated prefetch soak runner.

## Streaming memory snapshot

Run `.\tools\bench\measure_world.ps1 -Side 32 -Laps 3` on Windows.
The release run used 3,072 paced frames with prediction enabled. Peak process
working set was 8,220,672 bytes and sampled private memory peaked at
5,046,272 bytes. CPU update p95 was 0.103 ms, with no missing centers or
hitches. The process includes pack generation. A concurrent streaming soak
was running during the measurement. The previous individual run recorded
8,929,280 bytes peak working set and 0.208 ms p95 before copy-on-write
resident edits. These single runs do not establish a reliable speedup.

Unedited regions now share their base data. Edited copies are allocated only
for regions intersecting saved height edits. The README panel is generated
from `benchmarks/baselines/readme-performance.json` with
`python tools/bench/render_performance.py`.

After sharing pack indexes across IO workers, a later 3,072-frame run recorded
7,389,184 bytes peak working set, 4,427,776 bytes sampled private memory and
0.156 ms p95 update work. It had zero missing centers and zero hitches. The
background soak was active. Individual runs cannot establish causal savings.

## Paced prefetch comparison

Two local release runs traversed a 24 by 24 region grid for two laps each
at one region per 16.67 ms. Both recorded zero missing centers and zero
hitches. With prediction, p95 update work was 0.183 ms and peak residency
was 16 regions. Without prediction, p95 was 0.172 ms and peak residency
was 15 regions. These single runs do not establish a performance advantage.
Rendering and collision are excluded. The concurrent soak may affect timings.
