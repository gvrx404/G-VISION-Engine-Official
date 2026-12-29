# Renderer engineering queue

The [integrated engine plan](ENGINE_INTEGRATION.md) sets the release order. The items below retain renderer-specific work, measurements and dependencies for the rendering and streaming phases.

## 1. Finish GPU capability diagnostics

**State:** Pushed in `02a76591`; CI, COWT and progress workflows passed.

**Delivered in this slice:** One adapter/device capability snapshot, cached in the Studio viewport; adapter, backend, driver, selected limits and key supported-versus-enabled features in Studio; a terminal report example.

**Evidence:** `gpu_capabilities` reported the active NVIDIA GeForce RTX 3050, Vulkan backend, NVIDIA driver, limits and supported/enabled optional features. Workspace format, clippy and all-target compilation pass. The active adapter identity is also visible in Studio.

## 2. Surface optional GPU timing in Studio

**Dependencies:** capability diagnostics; existing timestamp query methods in `GpuContext` and `ForwardRenderer`.

**State:** Opaque-to-tonemap and separate Studio water-pass timing are pushed in `b2fb7d6a`. COWT and progress workflows passed; CI subsequently passed. Local Studio GPU coverage remains a no-water scene, while the renderer water-query benchmark passes; a Studio scene with water has not yet been exercised.

**Deliverable:** An opt-in Studio profiling control and GPU interval display, with explicit unavailable state when the adapter or device does not support timestamp queries. Keep CPU submission time separate from GPU execution time.

**Evidence:** default workspace and world-partition feature builds pass; the optional-feature unit test and four-timestamp decoding tests pass; the release RTX 3050 benchmark emitted CPU submit, wall and GPU pass samples. Studio displayed GPU opaque-to-tonemap at 2.759 ms and CPU submission at 2.68 ms in the latest live no-water check, with an explicit no-water state. With `GV_WATER=1`, the renderer benchmark captured 297 water-pass samples (median 0.014336 ms, p95 0.016384 ms). Readback is asynchronous and may lag by a frame. Query support is optional and the control is unavailable when device creation cannot enable it.

## 3. Add renderer-wide GPU budget admission

**State:** Studio persists a logical payload cap and reports headroom after renderer and streamed mesh texture payloads. `ForwardRenderer` checks screen-target changes, projected mesh-buffer capacity, GPU culling enablement, water-surface registration, water index growth, imported sky panoramas and generated atmosphere cycles, environment and reflection-probe replacement, indexed and virtual-material replacement, streamed mesh texture cache growth, clustered-light/point-shadow replacement, cascade replacement, and frame foliage scheduling. External texture bytes stay registered with the renderer so later renderer allocations include them in admission; scheduled foliage is included when the frame accepts its draw list. The cache retains its independent eviction budget. Other renderer growth paths still need review for retained-capacity expansion and rollback coverage.

**Dependencies:** consolidated renderer, attachment, water, environment, material and streamed-texture accounting.

**Deliverable:** A documented logical-payload budget with overflow-safe admission and rollback for controlled renderer allocations. Preserve category budgets where they protect separate caches; show the combined tracked estimate and remaining budget in Studio.

**Evidence:** pure exact-fit, underflow and overflow replacement-math tests, including combined renderer/cache/foliage admission, clustered-light and GPU-culling buffer estimates, projected cache replacement, environment, imported sky, atmosphere-cycle, and point/cascade shadow replacement estimates; GPU-backed over-budget mesh rejection with old-buffer preservation, GPU culling, water-surface registration, water index-growth, environment, reflection-probe, indexed/virtual-material, clustered-light, cascade, point-shadow, sky panorama, atmosphere and scheduled-foliage rejection before publish, and target-preservation coverage; full workspace tests and workspace clippy pass; the docs and Studio UI state that logical payload is not driver-reported VRAM usage. Indexed tables and foliage assets are supplied as already-created GPU resources, so their caller-side construction is outside renderer admission.

## 4. Complete open-world streaming stress evidence

**Dependencies:** renderer memory totals and current partition/terrain telemetry.

**Deliverable:** A paced, repeatable large-world workload that measures residency, upload/decode pressure, terrain and mesh-cache behavior, memory ceilings and frame-time percentiles across camera traversal.

**State:** The benchmark accepts `--route-regions` (2–32) and scales the generated partition grid, mesh instances, and camera frames together. `--water-surfaces` (0–32) sets a preallocated renderer-slot limit; active slots move to terrain-region coordinates when streaming activates a region and move outside the view when that region releases. The default remains the existing 4×4 grid, 80 frames and no water. A 6×6 run covers 36 mesh instances over 120 frames with four streamed variants and bounded background decode/upload staging. It remains a synthetic workload, not production-scale stress evidence.

**Evidence:** [`integrated-world-stress-rtx3050-20261226.json`](../benchmarks/results/integrated-world-stress-rtx3050-20261226.json) retains earlier machine-readable outputs. A 32 MiB cap run admitted a 64-byte streamed texture cache alongside 22,165,220 renderer bytes (22,165,284 combined peak); a separate run with a cap one byte below the measured peak rejected renderer mesh growth. Three sequential 6×6/36-instance/120-frame runs without water and with bounded decode measured 0.916, 0.961, and 0.933 ms wall p95 (median 0.933 ms), each with 22,165,476 tracked GPU bytes. The 2×2 lower-bound smoke completed with 40 frames and four instances. [`streamed-water-churn-rtx3050-20261229.json`](../benchmarks/results/streamed-water-churn-rtx3050-20261229.json) records six matched release runs on a Ryzen 5 7600X and RTX 3050. In the water runs, 18 terrain activations and 10 releases reused a pool of eight slots. Wall p95 was 0.99 ms median (0.92–1.02 ms), worst wall frame was 1.17–1.55 ms, stream p95 was 0.02 ms median, and tracked GPU payload was 22,695,100 bytes. The three no-water runs measured 0.96 ms median wall p95 (0.84–1.01 ms), 1.14–1.15 ms worst wall frame, 0.02 ms stream p95, and 22,165,476 tracked GPU bytes. The result shows stable slot reuse in this synthetic route; it does not measure water simulation, hydrology, or full interactive rendering. Earlier default and constrained all-effects runs remain recorded in the existing report. These single-machine timings are workload observations, not performance claims.

## 5. Define device-loss and resource recreation behavior

**Dependencies:** explicit ownership/recreation boundaries for renderer, Studio viewport and scene GPU resources.

**Deliverable:** Capture device-loss state and reason, stop submitting invalid work, preserve CPU-side scene state, and provide a controlled recreate path or a clear restart-required diagnosis.

**Current state:** `GpuContext` registers wgpu's device-lost callback and exposes a shared, cloneable status snapshot containing the loss reason and message. Before viewport submission, `GpuViewport` polls wgpu and checks the status; after a loss it returns a restart-required error. Studio and Player format the reason and guidance for their status UI. Unit tests check shared status snapshots. An explicitly run GPU-backed viewport test calls `Device::destroy()` and confirms the render path itself rejects the next frame with restart guidance on the local RTX 3050. Unexpected driver or OS device loss, the complete interactive UI outcome and GPU resource recreation remain unverified.

**Evidence:** injected loss/recreate coverage where the backend permits it, resource recreation checks, and a manual GPU-loss recovery note. Do not claim automatic recovery before the full Studio path survives it.

## 6. Persist compatible pipeline caches

**Dependencies:** capability identity and stable shader/pipeline keys.

**Deliverable:** Optional cache serialization keyed by backend, adapter/driver compatibility and engine shader revision, with corruption and incompatibility fallback to normal compilation.

**Evidence:** cold/warm pipeline benchmark, invalid-cache fallback, cache versioning, and no-cache device coverage.

## 7. Expand frame-graph inspection and validation

**Dependencies:** current attachment pool and pass execution interfaces.

**Deliverable:** Explicit pass/resource declarations, dependency validation, cycle reporting and a compact Studio graph/timing view before pursuing advanced aliasing or async compute.

**Evidence:** graph validation cases, an execution-order fixture, and a small graph stress workload.
