# G-VISION architecture and roadmap

## Master index

| Phase | Deliverable crates / applications | State |
|---|---|---|
| 0 | `docs/ARCHITECTURE.md`, `docs/NATIVE_INTEGRATIONS.md` | documented |
| 1 | `gv-core`, `gv-ecs`, `gv-jobs`, `gv-assets`, `apps/sandbox` | foundation slice implemented |
| 2 | `gv-render`, `gv-render-wgpu` | Instanced forward renderer, HDR, depth, particles, tone mapping |
| 3 | `gv-jolt-sys`, `gv-jolt`, `gv-physics` | Native box simulation, raycasts and checkpoint |
| 4 | `gv-gameplay`, Switchyard | Playable local range |
| 5 | `gv-net`, gv-server, probe | Local UDP movement and prediction |
| 6 | `gv-recast-sys`, `gv-nav` | Native single tile bake and route |
| 7 | `gv-effekseer-sys`, `gv-effekseer`, `gv-render-wgpu` | Native sprite extraction and HDR billboards. Audio pending |
| 8 | `gv-terrain`, `gv-voxel` | Height editing, holes, block surface extraction |
| 9 | Switchyard, Basin and North Ridge | Three local modes using one client. Network integration pending |
| 10 | `gv-editor`, `gv-assets`, `cook` example | Terrain and block editor, route preview, pack verification |
| 11 | samples, packaging, profiling, hardening | Local server load report, samples, platform verification pending |

## System view

```mermaid
flowchart LR
    Input[Platform input] --> Sim[Fixed-step simulation]
    Net[Network IO] --> Sim
    Sim --> ECS[ECS world]
    ECS --> Phys[Physics backend]
    ECS --> AI[Navigation/AI]
    ECS --> Stream[World streaming]
    ECS --> Render[Render extraction]
    Render --> GPU[wgpu backend]
    Stream --> Jobs[Job pool + async IO]
    Net --> Rep[Replication/rollback]
    Sim --> Replay[Replay recorder]
    Editor[Editor/tools] --> ECS
```

## Target thread model

- Main thread: platform events, schedule orchestration, ECS command application.
- Simulation thread: fixed-tick gameplay, physics, and authoritative validation in a server build.
- Render thread: extraction and GPU submission; it never mutates simulation components.
- Network thread: socket IO and packet framing; decoded messages enter a bounded queue.
- Job workers: asset decode, terrain/voxel generation, navmesh baking, and mesh cooking.

Switchyard currently processes winit, fixed simulation and command recording on the main thread. The server uses one nonblocking socket in its tick loop. The job pool is separate. Replay, threaded extraction and streamed rebuilds remain design goals.

## Current dependency graph

```mermaid
flowchart TD
    Game[Switchyard] --> GPU[gv-render-wgpu]
    GPU --> R[gv-render]
    Game --> Core[gv-core]
    Game --> Gameplay[gv-gameplay]
    Server[gv-server and probe] --> Net[gv-net]
    Net --> Gameplay
    Gameplay --> Physics[gv-physics]
    Bake[bake example] --> Terrain[gv-terrain]
    Bake --> Blocks[gv-voxel]
    Bake --> Nav[gv-nav]
    Nav --> Recast[gv-recast-sys]
    Jolt[gv-jolt] --> JS[gv-jolt-sys]
    GPU -. integration test .-> FX[gv-effekseer]
    FX --> ES[gv-effekseer-sys]
```


## Decisions

| Area | Decision | Reason / trade-off |
|---|---|---|
| ECS | Small API-owned type-erased world first | Decouples engine API from storage; archetype storage can be substituted after profiling. |
| Renderer | `RenderBackend` contract, wgpu implementation | Keeps headless server free of GPU dependencies. |
| Physics | `PhysicsBackendApi` reference and independent `gv-jolt` owner | Jolt can be integrated without exposing C++ types to gameplay. |
| Networking | Server-authoritative snapshot model | Required for competitive validation and relevancy. |
| Terrain | Region storage + clipmap request model | Streaming and GPU clipmaps need stable region identity. |
| Voxels | Chunk volume API with separate mesher | Allows blocky, SDF, and Transvoxel meshers behind one interface. |

## Phase contracts

### Phase 0 — planning and architecture

Goals: freeze crate boundaries, threading rules, licenses, and performance budgets. The diagram, crate map, dependency graph, decision table, and risk register are in this document and `NATIVE_INTEGRATIONS.md`.

Exit criteria: every subsystem has an owner crate and no native dependency is linked through a gameplay crate.

### Phase 1 — foundation

Crates: `gv-core`, `gv-ecs`, `gv-jobs`, `gv-assets`; runnable example: `gv-sandbox`.

The code provides a fixed timestep accumulator, variable frame delta, plugin lifecycle, typed ECS components, jobs, asset records, and hot-reload change detection. Switchyard handles raw mouse and keyboard via winit. Gamepad support and scene hierarchy remain open.

Exit criteria: `cargo test --workspace` passes and `cargo run -p gv-sandbox` advances deterministic simulation without a window.

### Phase 2 — renderer

`gv-render-wgpu` implements `RenderBackend` over a borrowed frame target. The fixed pass order is shadow depth, opaque lighting, sprites, then tone mapping. The example submits its UI separately. Box instances share a vertex shader and depth buffer. Naga checks WGSL, F5 rebuilds the scene pipeline. Run the GPU readback test and Switchyard as described in the README. General graph scheduling, arbitrary meshes, PBR, shadows, temporal effects and animation remain open.

Exit criteria: a triangle and a lit glTF scene render on Vulkan/DX12/Metal, and the headless workspace remains buildable.

### Phase 3 — Jolt physics

`gv-jolt` owns an opaque `gv-jolt-sys` world. Its checkpoint belongs to one world with fixed topology. The independent `gv-physics` reference world serializes a different representation. CharacterVirtual, shape casts, ECS synchronization, heights, constraints, vehicles and contacts remain open.

Exit criteria: native tests create a body, step a fixed tick, cast a ray, restore a snapshot, and run on Windows/Linux/macOS CI.

### Phase 4 — gameplay

`gv-gameplay::range::Drill` uses a shared motor and axis-aligned slab hits for an offline timed challenge. Weapons beyond hitscan, inventory, teams and competitive rounds remain open.

Exit criteria: the sandbox can simulate a deterministic tactical round with movement and damage; a real map and renderer are still required for a shippable sample.

### Phase 5 — networking

`gv-net::simulation` sends 11-byte commands and 41-byte state responses. The server accepts the newest valid sequence per tick and uses neutral movement on a gap. `Prediction` replays outstanding inputs after an acknowledgement. This trade-off bounds work but can miss brief button presses under loss. QUIC, encryption, replication macros, relevancy, competitive rewind and replay files remain open.

Exit criteria: a headless server and two clients pass packet-loss, reordering, and clock-drift tests at configurable 30/60/128 Hz.

### Phase 6 — navigation and AI

`gv-nav::NavMesh` uses Recast to bake upward-facing triangles and Detour to find a full path with caller-provided scratch memory. See the bake example. Multiple tiles, dynamic obstacles, crowds, off-mesh links, behavior trees and debug rendering remain open.

Exit criteria: a streamed tile rebuild changes paths without stopping simulation and native memory sanitizers pass.

### Phase 7 — VFX and audio

`gv-effekseer::Effects` owns the runtime. Its custom C++ renderer packs sprite attributes for `ForwardRenderer::upload_sprites`. The shader samples opaque depth and fades billboard edges before tone mapping. See the native guide for limitations. Audio, effect reload orchestration and GPU simulation remain open.

Exit criteria: one effect asset loads, moves, stops, and survives hot reload; audio is disabled in a headless build.

### Phase 8 — world technology

`TerrainRegion::brush` edits heights and splat controls. `geometry` skips holes. `VoxelWorld::faces` suppresses shared faces across resident block chunks. `edit_sphere` operates in world coordinates. GPU clipmaps, texture arrays, SDF meshing, Transvoxel, streaming and heightfield collision remain open.

Exit criteria: a world cell can stream in/out without a simulation hitch, and edited terrain/voxels rebuild render, collision, and navigation products.

### Phase 9 — target game scale

The Switchyard example selects `Mode::Range`, `Mode::Basin` or `Mode::Ridge` on startup. The modes share camera, renderer, fixed clock and controls. Basin adds a shrinking zone and barriers. North Ridge samples terrain heights, weather and stamina. Multiplayer relevancy, structural collapse, asymmetric structures, a competitive economy and visibility culling remain open.

Exit criteria: each sample has a server-authoritative match loop and an independent performance report.

### Phase 10 — editor and tooling

`gv-editor` uses eframe with its own OpenGL context for the 2D tool. Switchyard uses a separate wgpu implementation for its egui overlay. The editor stores GVC1 cells with float heights, four control bytes, a hole flag and a block flag per sample. `gv-assets` reads GVP1 bundles. The cooker checks WGSL and verifies each stored entry. Scene trees, gizmos, effect previews, play-in-editor, profiler views and crash reporting remain open.

Exit criteria: an asset can be authored, cooked, loaded, edited, and replayed from a clean checkout on all supported desktop platforms.

### Phase 11 — polish and delivery

Profile against explicit budgets, validate replay and input handling, document APIs, and ship three samples. Any future anti-cheat adapter needs its own privacy and security review.

Exit criteria: reproducible release builds, replay verification, crash symbol upload, contribution guide, and a published list of known limitations.

## Risk register

1. Native SDK build drift: pin commits and require CI matrix builds.
2. Determinism across CPU/OS: treat rollback as bounded reconciliation, not a promise of bitwise cross-platform physics.
3. wgpu feature variation: capability-query every optional path and keep a fallback.
4. World streaming hitches: measure main-thread budgets and bound queue work.
5. Network trust: validate every client claim server-side; never use client visibility as authority.
6. Scope: the three target games need different content, tools, and operations; reuse contracts, not game-specific assumptions.

## Performance budgets

The initial budgets are acceptance targets, not measured results: tactical client 6.9 ms/frame at 144 FPS, open-world client 16.6 ms/frame at 60 FPS, server simulation under 2 ms/tick in the tactical profile, and streaming work under 8 ms on the main thread. Each subsystem must publish measurements before claiming an exit criterion.

## Planning estimates

These are cumulative estimates from project start for an engine prototype, assuming full-time work and existing game assets. Re-estimate after measuring each milestone. Shipping three games would require separate content, QA and operations plans.

| Milestone | Solo | Team of five |
|---|---|---|
| Foundation and renderer baseline | 3–6 months | 1–3 months |
| Tactical slice and native backends | 12–24 months | 5–10 months |
| Networked world and streaming | 30–48 months | 12–20 months |
| Editor and three sample configurations | 48–84 months | 20–36 months |
| Production hardening and platform qualification | 84+ months | 36+ months |

Provisional tactical critical-path allocation in milliseconds is 1.1 for simulation, 0.8 for extraction, 3.1 for lighting and opaque geometry, 1.0 for particles and post, and 0.9 for presentation margin. The open-world allocation is 2.5, 2.0, 7.5, 2.6 and 2.0 respectively. Target 1 GiB of resident world CPU data, 256 MiB staging and 4 GiB GPU resources for initial tests. These are planning constraints. No complete scene has yet been measured against them.

