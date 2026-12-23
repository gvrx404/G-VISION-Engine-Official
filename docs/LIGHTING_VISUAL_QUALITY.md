# Lighting visual quality

Run `python tools/benchmarks/lighting_visual.py --output target/lighting-visual.json`
with a compatible GPU. The procedural sample renders a checker floor and three
spheres with different roughness. It enables directional shadows, HDR
environment lighting, screen-space reflections, horizon occlusion and temporal AA.

The script compares a fixed view and a moved camera against reference RGBA
captures. Eight consecutive fixed-camera captures must match exactly. Reference
comparisons allow a channel difference of 3 for up to 0.1 percent of pixels.
The sample writes a PNG preview beside frame 87 in its output directory.

On the local RTX 3050, the reference comparison and all eight fixed-camera
captures had zero differing pixels. The synchronized sample recorded wall
p50 0.6616 ms and p95 0.7204 ms over 16 frames at 256 by 256. Timing varies
with GPU scheduling and covers this synthetic scene.

The temporal resolve accumulates eight jitter samples on an unjittered
pixel grid while the camera and scene remain unchanged. It retains that
result until a change is reported. Renderer scene edits invalidate static
accumulation. Moving views use motion reprojection and depth rejection.
External GPU writes that alter scene content require a call to
`reset_temporal_history`.

The reference captures are tied to the local adapter and driver. Other GPUs
may need separately reviewed baselines. The dedicated GPU workflow runs this
comparison when its runner is enabled.
