# Active engine execution queue

This queue selects the next high-value slices from the full [production roadmap](PRODUCTION_ROADMAP.md) and [subsystem backlog](../tools/progress/backlog.txt). A slice is closed only after its integration evidence is recorded; this short queue does not replace the full inventory.

## 1. Finish GPU capability diagnostics

**State:** Pushed in `02a76591`; CI, COWT and progress workflows passed.

**Delivered in this slice:** One adapter/device capability snapshot, cached in the Studio viewport; adapter, backend, driver, selected limits and key supported-versus-enabled features in Studio; a terminal report example.

**Evidence:** `gpu_capabilities` reported the active NVIDIA GeForce RTX 3050, Vulkan backend, NVIDIA driver, limits and supported/enabled optional features. Workspace format, clippy and all-target compilation pass. The active adapter identity is also visible in Studio.

## 2. Surface optional GPU timing in Studio

**Dependencies:** capability diagnostics; existing timestamp query methods in `GpuContext` and `ForwardRenderer`.

**State:** Opaque-to-tonemap and separate Studio water-pass timing are pushed in `b2fb7d6a`. COWT and progress workflows passed; CI is still running. Local Studio GPU coverage remains a no-water scene, while the renderer water-query benchmark passes; a Studio scene with water has not yet been exercised.

**Deliverable:** An opt-in Studio profiling control and GPU interval display, with explicit unavailable state when the adapter or device does not support timestamp queries. Keep CPU submission time separate from GPU execution time.

**Evidence:** default workspace and world-partition feature builds pass; the optional-feature unit test and four-timestamp decoding tests pass; the release RTX 3050 benchmark emitted CPU submit, wall and GPU pass samples. Studio displayed GPU opaque-to-tonemap at 2.759 ms and CPU submission at 2.68 ms in the latest live no-water check, with an explicit no-water state. With `GV_WATER=1`, the renderer benchmark captured 297 water-pass samples (median 0.014336 ms, p95 0.016384 ms). Readback is asynchronous and may lag by a frame. Query support is optional and the control is unavailable when device creation cannot enable it.

## 3. Add renderer-wide GPU budget admission

**State:** Studio persists a logical payload cap and reports headroom after renderer and streamed mesh texture payloads. `ForwardRenderer` checks screen-target changes, projected mesh-buffer capacity, water-surface registration, water index growth, and streamed mesh texture cache growth before allocation. External texture bytes stay registered with the renderer so later renderer allocations include them in admission. The cache retains its independent eviction budget. Other renderer caches remain outside the combined admission path or use their own category limits. Next, connect remaining cache growth paths and add end-to-end preservation coverage.

**Dependencies:** consolidated renderer, attachment, water, environment, material and streamed-texture accounting.

**Deliverable:** A documented logical-payload budget with overflow-safe admission and rollback for controlled renderer allocations. Preserve category budgets where they protect separate caches; show the combined tracked estimate and remaining budget in Studio.

**Evidence:** pure exact-fit, underflow and overflow replacement-math tests, including combined renderer/cache admission and projected cache replacement; GPU-backed over-budget mesh rejection with old-buffer preservation, water-surface registration rejection, water index-growth rejection, and target-preservation coverage; full workspace tests and workspace clippy pass; the docs and Studio UI state that logical payload is not driver-reported VRAM usage.

## 4. Complete open-world streaming stress evidence

**Dependencies:** renderer memory totals and current partition/terrain telemetry.

**Deliverable:** A paced, repeatable large-world workload that measures residency, upload/decode pressure, terrain and mesh-cache behavior, memory ceilings and frame-time percentiles across camera traversal.

**State:** Four sequential release runs are captured for the default workload, a 512-byte mesh-cache plus all-screen-effects case, four mesh variants with bounded background decode/upload staging, and all screen effects with a 32 MiB renderer payload cap. The cap-enabled run completed and reported 24,262,328 peak renderer GPU payload bytes under the cap. The workload remains a fixed synthetic 16-instance test, so this does not close production-scale stress evidence.

**Evidence:** [`integrated-world-stress-rtx3050-20261226.json`](../benchmarks/results/integrated-world-stress-rtx3050-20261226.json) stores machine-readable outputs, commands, configuration, and limitations. The fifth run exercised a 32 MiB payload cap while streaming the material-texture cache: 64 cache bytes were admitted alongside 22,165,220 renderer bytes (22,165,284 combined peak), with 0.99 ms wall p95 on this run. A separate run with a cap one byte below the combined renderer/cache peak rejected the renderer mesh growth. The earlier default run reports 1.105 ms and 22,165,284 tracked GPU bytes; constrained all-effects reports 1.309 ms and 24,262,328 bytes; bounded background decode reports 1.025 ms and 22,165,476 bytes; all-effects with cap reports 1.638 ms and 24,262,328 renderer bytes. These single-machine timings are workload observations, not performance claims. The current 80-frame camera route crosses a small fixed partition; next increase region count and route length, capture repeated runs per configuration, and add water geometry coverage.

## 5. Define device-loss and resource recreation behavior

**Dependencies:** explicit ownership/recreation boundaries for renderer, Studio viewport and scene GPU resources.

**Deliverable:** Capture device-loss state and reason, stop submitting invalid work, preserve CPU-side scene state, and provide a controlled recreate path or a clear restart-required diagnosis.

**Evidence:** injected loss/recreate coverage where the backend permits it, resource recreation checks, and a manual GPU-loss recovery note. Do not claim automatic recovery before the full Studio path survives it.

## 6. Persist compatible pipeline caches

**Dependencies:** capability identity and stable shader/pipeline keys.

**Deliverable:** Optional cache serialization keyed by backend, adapter/driver compatibility and engine shader revision, with corruption and incompatibility fallback to normal compilation.

**Evidence:** cold/warm pipeline benchmark, invalid-cache fallback, cache versioning, and no-cache device coverage.

## 7. Expand frame-graph inspection and validation

**Dependencies:** current attachment pool and pass execution interfaces.

**Deliverable:** Explicit pass/resource declarations, dependency validation, cycle reporting and a compact Studio graph/timing view before pursuing advanced aliasing or async compute.

**Evidence:** graph validation cases, an execution-order fixture, and a small graph stress workload.
