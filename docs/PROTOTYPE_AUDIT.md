# G-VISION v0.1 prototype audit

Baseline engine revision `b32e4974`. This audit rates workflows against the playable editor acceptance test.

| Area | Baseline state | Evidence and gap |
|---|---|---|
| Workspace | Fully functional on the local default build | All 22 workspace packages pass `cargo check --workspace --locked` on Windows. Studio and the headless sandbox build and launch. Hosted Windows and Linux passed at this revision. |
| ECS, timing and jobs | Partially functional | `gv-ecs` uses typed dense component vectors with entity-to-index maps, stable runtime IDs, hierarchy queries and deferred commands. `gv-core` runs sequential fixed and frame schedules. `gv-jobs` runs explicit background jobs. Studio still owns a separate UUID scene model and does not run its Play scene through the ECS schedule. |
| Rendering and viewport | Partially functional | Studio shares the eframe wgpu device with the forward renderer. GPU primitives, imported meshes, grid, lighting, shadows, textures and render resolution controls exist. Studio uses an orthographic orbit view and CPU hit tests. The complete perspective navigation, debug collider and gizmo acceptance path remains open. |
| Scene authoring | Partially functional | Scene outliner, multi-selection, transforms, parenting, viewport picking, gizmos and bounded snapshot undo are wired. Scene creation lacks a dedicated workflow and hierarchy editing has no drag-and-drop. |
| Scene and project persistence | Partially functional | Studio validates versioned scene saves and supports loose saved scenes. Model references resolve under a shared asset folder. Project roots, new and open project, project-owned settings and recovery remain open. |
| Asset import and materials | Partially functional | Studio imports GLB, glTF and OBJ, validates names, catalogs models and uses material data from glTF. The inspector edits object properties. Texture assets, reusable authored materials, project packaging and drag-and-drop placement remain open. |
| Physics and Play | Partially functional | Studio uses `gv-physics` AABBs by default and Jolt under `native`. Bodies are inferred and fixed-stepped. The default build blocks Play in scenes with meshes. The editor has no authored rigid-body property, Pause or Step. |
| Gameplay and camera | Compiles but not integrated | The sandbox and renderer examples exercise character movement, input, collisions and camera systems. Studio cannot assign behaviours or activate an authored runtime camera. |
| Terrain and world | Partially functional | Studio can edit a terrain cell and preview a native route. The streaming runtime and renderer are exercised outside Studio. |
| Animation and audio | Partially functional | An animation preview plays imported clips. Windows has a feature-gated audio audition panel. Runtime scene entities do not yet drive these features. |
| Visual scripting | Not implemented | No authored graph runs in a Studio scene. |
| Networking | Partially functional | A separate UDP server and prediction path exist. The hosted macOS workspace test hit two loopback timing assumptions. Networking is outside the first editor slice. |
| Native extensions | Partially functional | Jolt and Recast are optional Studio features. Effekseer is exercised by renderer integrations. The normal editor build needs no native source checkout. |
| Standalone project and showcase | Not implemented | A headless sandbox and example renderers exist. There is no exported Studio project that runs independently of the editor. |
| Profiling and acceptance | Partially functional | Studio exposes CPU submission time, render size, visibility and attachment memory. Separate streaming and rendering benchmarks exist. The full v0.1 acceptance path and 1080p target are unverified. |

## Dependency boundaries

- Studio depends on core timing, assets, animation, terrain, voxels, primitive physics and the rendering contract and backend. Jolt, Recast and Windows audio are gated.
- Sandbox depends on core, ECS, gameplay, network and primitive physics. It has no window or renderer dependency.
- Core depends on ECS. Gameplay uses ECS, physics and rendering-facing data. Network depends on gameplay. The renderer's world, gameplay and asset integrations are optional. World uses assets, terrain and physics.
- Jolt, Recast and Effekseer wrap their own native bindings. No production dependency cycle surfaced in the resolved default workspace. Dev dependencies connect several libraries in the opposite direction for integration checks.
- Studio references its direct engine dependencies at source level, including the gated integrations. This pass found no removal candidate there. Other crates were not checked for unused external dependencies across every feature combination.
- Studio has its own scene transforms and authoring history alongside ECS hierarchy and scheduling. The prototype can keep the current scene format while moving runtime ownership behind a shared simulation interface. The two physics paths serve the default and optional native builds.

## Reproduce the baseline

```powershell
cargo check --workspace --locked
cargo run --locked -p gv-sandbox
cargo run --locked -p gv-editor --bin gv-studio -- --smoke
cargo run --locked -p gv-editor --bin gv-studio
```

The sandbox completed 120 input ticks locally. Studio initialized a Windows window and closed successfully in smoke mode. That mode only checks startup. The GPU and authoring workflow need their own acceptance checks. Use the Rust version in the workspace manifest. See [native integration setup](NATIVE_INTEGRATIONS.md) for optional C++ dependencies.

## First acceptance slice

Start with an editable flat ground and a cube. Persist explicit collision settings, use the existing viewport and transform tools, apply fixed-step poses to a Play session, and restore the editor state on Stop. Save and reopen the scene to verify that the authored scene survived. Project folders, runtime camera and an independent game build follow that first slice.
