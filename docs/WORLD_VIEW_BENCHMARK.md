# World View frame timing

Run from the workspace root.

```sh
cargo run --release --locked -p gv-render-wgpu --features world-vegetation --example world_view -- --benchmark
```

The window warms up for 30 presented frames, samples 120 presentation intervals and exits. The output reports median, p95, p99, maximum and the number of intervals above 33.333 ms. Keep the window visible and avoid moving the camera for comparable runs. The benchmark times out after 60 seconds if presentation stalls.

For GPU timestamp measurements, run the same command with `--gpu-timing` in place of `--benchmark`. The adapter must support timestamp queries. The report measures opaque through tonemap passes and identifies the adapter. Readback waits for the GPU each frame, so presentation intervals from this mode include profiling overhead. Use `--benchmark` alone for normal presentation timing.

Capture a machine-readable report with the following command.

```sh
python tools/benchmarks/world_view_gpu_report.py --machine my-pc --output target/world-gpu.json
```

Add `--reference target/world-gpu.json` and choose a different output path to compare a later run. The gate checks the adapter, resolution, machine, operating system and workload. Use `--max-ratio` and `--tolerance-ms` to set limits appropriate for repeated runs on your hardware. Samples are sorted in the report for percentile analysis, so their original frame order is unavailable. GPU clock changes and background load can affect results.

Use `--runs 3` to capture three independent runs. Comparisons require equal run counts and use the median of each run's percentiles. The report retains each run's samples for inspection of outliers.

For a deterministic moving-camera workload, use `--traverse-benchmark` instead of `--benchmark`. It follows a fixed route over 120 sampled frames and reports p95 CPU time for LOD selection, terrain cache work, foliage assembly and upload. Add `--gpu-timing` to measure GPU passes along the route. The route advances per frame, so its speed depends on frame rate.

World View submits grass instances within 88 m of the camera's 16 m grid cell center. The instanced vertex shader continuously shrinks tufts between 52 m and 76 m from the camera. The extra coverage preserves the fade across grid boundaries.

Trees use two instanced prototypes at three LODs. The renderer uploads instance transforms and history when visibility changes. Grass uses two instanced prototypes. Traversal reports CPU times for tree and grass instance synchronization.

Grass placements are cached in 16 m cells near the camera. Terrain edits and streamed region changes invalidate overlapping cells with a 1 m sampling margin. Cells outside the retained neighborhood are evicted.

World View limits completed region activation to eight regions and a soft 2 ms per update. The time limit is checked between regions. A single decode can exceed it. Pending completions remain queued for later updates.

One local debug run after grass batching reported 10.02 ms median and 52.42 ms p95. This includes presentation timing and is not a GPU timestamp measurement. Release results and repeated runs are needed for performance comparisons.
