# Active engine execution queue

This queue selects the next high-value slices from the full [production roadmap](PRODUCTION_ROADMAP.md) and [subsystem backlog](../tools/progress/backlog.txt). A slice is closed only after its integration evidence is recorded; this short queue does not replace the full inventory.

## 1. Finish GPU capability diagnostics

**State:** Pushed in `02a76591`; CI, COWT and progress workflows passed.

**Delivered in this slice:** One adapter/device capability snapshot, cached in the Studio viewport; adapter, backend, driver, selected limits and key supported-versus-enabled features in Studio; a terminal report example.

**Evidence:** `gpu_capabilities` reported the active NVIDIA GeForce RTX 3050, Vulkan backend, NVIDIA driver, limits and supported/enabled optional features. Workspace format, clippy and all-target compilation pass. The active adapter identity is also visible in Studio.

## 2. Surface optional GPU timing in Studio

**Dependencies:** capability diagnostics; existing timestamp query methods in `GpuContext` and `ForwardRenderer`.

**State:** The opaque-to-tonemap interval is pushed and its CI, COWT and progress workflows passed. Separate Studio water-pass display is implemented locally and has passed local builds/tests; the renderer's water-query benchmark passes, but a Studio scene with water has not yet been exercised. The extension is awaiting the next grouped push.

**Deliverable:** An opt-in Studio profiling control and GPU interval display, with explicit unavailable state when the adapter or device does not support timestamp queries. Keep CPU submission time separate from GPU execution time.

**Evidence:** default workspace and world-partition feature builds pass; the optional-feature unit test and four-timestamp decoding tests pass; the release RTX 3050 benchmark emitted CPU submit, wall and GPU pass samples. Studio displayed GPU opaque-to-tonemap at 2.759 ms and CPU submission at 2.68 ms in the latest live no-water check, with an explicit no-water state. With `GV_WATER=1`, the renderer benchmark captured 297 water-pass samples (median 0.014336 ms, p95 0.016384 ms). Readback is asynchronous and may lag by a frame. Query support is optional and the control is unavailable when device creation cannot enable it.

## 3. Add renderer-wide GPU budget admission

**State:** First admission slice implemented locally. The API checks the consolidated renderer-owned estimate when resizing or rebuilding screen targets; streamed caches and other resources still use separate category limits. Studio controls and admission on the remaining allocation paths are still outstanding.

**Dependencies:** consolidated renderer, attachment, water, environment, material and streamed-texture accounting.

**Deliverable:** A documented logical-payload budget with overflow-safe admission and rollback for controlled renderer allocations. Preserve category budgets where they protect separate caches; show the combined tracked estimate and remaining budget in Studio.

**Evidence:** pure exact-fit, underflow and overflow replacement-math tests; GPU-backed rejection and target-preservation coverage; workspace clippy and renderer/Studio tests; state clearly that logical payload is not driver-reported VRAM usage.

## 4. Complete open-world streaming stress evidence

**Dependencies:** renderer memory totals and current partition/terrain telemetry.

**Deliverable:** A paced, repeatable large-world workload that measures residency, upload/decode pressure, terrain and mesh-cache behavior, memory ceilings and frame-time percentiles across camera traversal.

**Evidence:** deterministic workload parameters, raw machine-readable results, rerun comparison, and a documented limitation list before using the results as production claims.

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
