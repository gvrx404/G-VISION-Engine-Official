# COWT status

| Pillar | Status | Acceptance |
| --- | --- | --- |
| 1 Measurement | Gate passed | Fixed CPU and GPU paths, percentiles, hitch counts, payload accounting and visual comparison verified. Hosted CPU baseline comparison passed in run 50634122747. GPU CI requires a dedicated runner. |
| 2 Frame graph and GPU rendering | Gate passed locally | A 1,001,000-visible-instance indirect scene and a separate million-bound mixed-visibility CPU reference comparison passed. Forward frustum, current-frame Hi-Z and two-level box LOD paths are tested. Transient buffers and textures passed aliasing readback. Indexed PBR arrays feed forward mesh shading. Meshlet rendering remains a standalone path. Hi-Z and box LOD are mutually exclusive. See [indexed materials](INDEXED_MATERIALS.md) and benchmark limits. |
| 3 Lighting and materials | Gate passed locally | Clustered lighting, directional cascades and cached local shadows passed local checks. HDR environment baking and mesh IBL passed white-furnace and GPU intensity checks. GGX energy compensation, histogram exposure, HDR bloom, color grading and horizon occlusion are available. Local box-projected probes support supplied bakes. Screen-space reflections passed a synthetic GPU readback test. Normal-aware horizon integration and temporal antialiasing support opaque meshes with motion data. Fixed-camera and moved-view lighting references passed locally. Mesh lighting supports lux, lumens and EV100 with an RGB photometric approximation. See [photometry](PHOTOMETRY.md). Automatic probe capture and animated box motion remain open. See [lighting visual quality](LIGHTING_VISUAL_QUALITY.md) and [temporal AA](TEMPORAL_AA.md). See [screen-space reflections](SCREEN_REFLECTIONS.md). See [environment lighting](ENVIRONMENT_LIGHTING.md), [automatic exposure](AUTO_EXPOSURE.md), [bloom](BLOOM.md), [color grading](COLOR_GRADING.md), [ambient occlusion](AMBIENT_OCCLUSION.md), [light clusters](LIGHT_CLUSTERS.md), [shadow cascades](SHADOW_CASCADES.md) and [shadow atlas](SHADOW_ATLAS.md). |
| 4 Atmosphere | Gate passed locally | Fixed-view 24-hour sky and weather scene sweeps passed. GPU costs are recorded in the benchmark document. Moving-camera weather sweeps and precipitation visual references remain open. See [weather rendering](WEATHER_RENDERING.md). |
| 5 World and streaming | Partial | Local paced 16 km CPU traversal passed with zero missing centers and hitches. Local 16 km integrated synthetic traversal passed with rendering, collision and sampled process memory. Production scene and console acceptance remain open. See [world streaming](WORLD_STREAM.md). |
| 6 Characters and animation | Pending | Gate untested. |
| 7 Runtime | Pending | Gate untested. |
| 8 AI and navigation | Pending | Gate untested. |
| 9 Networking | Pending | Gate untested. |
| 10 Tools and pipeline | Pending | Gate untested. |
| 11 Quality | Pending | Gate untested. |
| 12 Vertical slice | Pending | Gate untested. |

Pillar 5 provides streaming evidence for the [integrated engine plan](ENGINE_INTEGRATION.md). See [fog](VOLUMETRIC_FOG.md), [atmosphere](ATMOSPHERE.md) and [weather state](WEATHER_STATE.md). The Pillar 3 visual gate passed on the local adapter with zero differing pixels across eight fixed-camera captures and both references. Existing engine features require acceptance evidence before a pillar can be marked complete.

The local CPU baseline recorded p50 0.01485 ms, p95 0.0483 ms, p99 0.0551 ms and zero hitches over 120 steps at a 16.67 ms threshold. Peak tracked payload was 664230 bytes. See the benchmark page for measurement limits and the raw baseline.

The local GPU baseline on an NVIDIA GeForce RTX 3050 recorded p50 0.028672 ms, p95 0.029696 ms and p99 0.031744 ms over 297 samples. A subsequent local comparison passed the 1.5 ratio limit and produced zero differing pixels above tolerance. The dedicated CI job is disabled until its matching runner is configured.

The hosted Windows CPU baseline recorded p50 0.00965 ms, p95 0.0414 ms and p99 0.0433 ms over 120 steps. It was collected in CI run 50633974332. The subsequent hosted comparison passed in run 50634122747. GPU comparison and visual checks passed locally. The hosted job checks CPU timing only.

The synthetic instance scene verified 1,001,000 indirect instances on the RTX 3050. Wall p50 was 1.32055 ms and p99 1.4944 ms over twelve samples. See the benchmark page for scope and limits.
