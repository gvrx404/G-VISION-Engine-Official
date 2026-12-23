# Water surfaces

`gv_terrain::water::WaterSurface` combines up to eight directional sine waves
over a base water level. Wave directions are normalized at construction.
`sample` returns height and an analytic surface normal in world coordinates.
Use the same time and surface settings for rendering and simulation queries.

`grid` builds an origin-relative indexed mesh with sampled normals. The caller
chooses the rectangle and resolution. `WorldStream::water_depth` compares the
surface against resident terrain, returning zero for dry points and no value
for holes or unloaded terrain.

`WaterMesh::shoreline_depths` samples ground height in world coordinates using
the mesh origin. Missing ground is treated as dry. Pass the result to
`WaterRenderer::set_shoreline_depths` with a positive fade distance in meters.
Opacity uses a smoothstep curve and interpolates across vertices. Recompute
depths when water or terrain changes. Shoreline accuracy depends on mesh
resolution. Call `clear_shoreline` for uniform opacity.

`gv_render_wgpu::water_surface::WaterRenderer` draws an indexed transparent
surface with depth testing and no depth writes. Call `set_view` with a matrix
and eye in the mesh origin, then draw after opaque geometry. Vertex updates reuse
the index buffer when topology is unchanged. The shader uses a simple Fresnel
tint and a constant sky color.

For optional screen-space refraction, bind a single-sampled, filterable opaque
scene snapshot with `set_refraction_scene`, then set distortion in pixels with
`set_refraction_strength`. Zero disables it. The snapshot must match the output
dimensions and be distinct from the active color attachment. Render water after
the snapshot is available. Projected surface normals shift the scene sample,
clamped to the image edges. This approximation cannot show off-screen content.

Use `WaterBody::grid` to build a mesh from finite world bounds. The forward
renderer also exposes `add_water_body` and `update_water_body` to resample a
fixed grid at a new time while retaining GPU index topology. The grid origin
and resolution remain fixed until the surface is removed. Recompute shoreline
depths with `set_water_body_shoreline`. This method samples ground once and
caches local heights. Subsequent `update_water_body` calls update shoreline
opacity with the waves. Missing ground stays dry. Resample after terrain edits
or residency changes. `clear_water_body_shoreline` restores uniform opacity.
Animation updates reuse CPU vertex, upload and opacity storage. Static surfaces
and repeated timestamps skip vertex sampling and uploads.

The forward renderer exposes `add_water` to schedule surfaces after the
sky, sprites and fog and before tone mapping. It creates a scene snapshot for
refraction and rebuilds the binding on resize. Add overlapping surfaces in
far-to-near order. Use `water_surface` to update vertices and shoreline depths.
`clear_water` removes all surfaces and releases the snapshot.

Water writes motion vectors from the previous submitted vertices and camera.
Temporal resolve uses water view depth and limits history weight for transparent
pixels. Surfaces below 0.05 opacity leave the underlying motion intact. This is
an approximation for mixed transparent and opaque pixels.

Enable screen-space reflections on a surface with
`set_reflections(queue, Some(WaterReflectionConfig::default()))`. The forward
renderer binds scene depth and color automatically. Rays use up to 48 steps
and refine candidate hits. Reflection strength, distance and thickness are
configurable. Off-screen and hidden geometry cannot be reflected, so missed rays
use the existing sky tint. Reflections are disabled by default.

Buoyancy and water body boundaries remain open. The snapshot includes the background
and particles rendered before water, and excludes other water surfaces.

## CPU benchmark

Run `cargo run --locked --release -p gv-terrain --example water_benchmark -- 256 60`.
Arguments are cells per axis and measured frames. The benchmark alternates
allocating and reused grid sampling, reports p50 and p95 wall time, and checks
that reused storage remains stable. It excludes GPU uploads, rendering and
shoreline sampling. Timing depends on the machine and power profile.

A local Windows release run on an AMD Ryzen 5 7600X with 66,049 vertices,
eight waves and 60 samples recorded allocating p50 8.1155 ms / p95 8.1654 ms
and reused p50 7.9036 ms / p95 7.9670 ms. These are one-run observations.
The allocating measurement excludes final vector destruction. The storage check
covers the two output vectors and does not count global allocator calls.

## GPU benchmark

Run `cargo run --locked --release -q -p gv-render-wgpu --example gpu_benchmark`.
Set `GV_WATER=1` for an animated 64 by 64 water grid with refraction. Set
`GV_WATER_REFLECTIONS=1` to enable water screen-space reflections as well.
The workload contains 256 boxes at 256 by 256 output resolution. CPU submit
includes water resampling and uploads. GPU timestamps cover opaque through
tonemap, and wall time includes query readback and synchronization.

One local RTX 3050 release run recorded the following p50 milliseconds.

| Workload | CPU submit | GPU pass | Wall |
| --- | ---: | ---: | ---: |
| Boxes | 0.055 | 0.036 | 0.138 |
| Water | 0.254 | 0.068 | 0.376 |
| Water with reflections | 0.254 | 0.146 | 0.458 |

Raw samples are in [the local report](../benchmarks/baselines/water-rtx3050.json).
These single runs are scene-specific and do not establish production frame costs.

The benchmark also reports `water_draw_gpu_ms` when timestamp queries are
available. This interval covers the transparent water render pass, including
its shader and motion output. It excludes the scene snapshot copy, vertex
uploads and other passes. On a subsequent local RTX 3050 run, water draw p50
was 0.0143 ms without water reflections and 0.0932 ms with reflections.
The [raw samples](../benchmarks/baselines/water-pass-rtx3050.json) include
297 measured frames per workload. Timestamp support is device-dependent.

The water shader skips reflection rays when strength times Fresnel is below
0.005 and reconstructs scene depth directly in view space. This trades a small
reflection contribution for less work. A subsequent RTX 3050 run measured
0.0901 ms water draw p50 with reflections, compared with 0.0932 ms in the
earlier run. The difference is small and may reflect run-to-run variation.
