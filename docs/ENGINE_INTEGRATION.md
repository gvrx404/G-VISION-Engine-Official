# G-VISION production plan

The first integrated Windows build must let an author create a project, import content, edit a scene, wire behavior, run and debug it, save and reopen it, and export a portable runtime. Studio and the runtime must evaluate the same authored data. A separate game or showcase is outside this milestone.

The [acceptance checklist](../tools/progress/integration.json) is the source for [progress](https://gvrx404.github.io/G-VISION-Engine-Official/progress.html) and [history](https://gvrx404.github.io/G-VISION-Engine-Official/history.html). Each check covers a user-visible outcome. Existing subsystem work receives credit when its integration check passes. A failed regression reopens the check. A percentage alone cannot authorize a release.

## Implementation order

| Phase | Deliverable | Exit evidence |
| --- | --- | --- |
| 1 · Edit and simulate | One scene model for object IDs, transforms, materials, scripts, selection, physics and history | Save a scripted scene, reopen it, run and step it twice, then verify exact restoration. Exercise actual authoring controls. |
| 2 · Input and cameras | Project action bindings, a persisted Play view and contact events | Confirm input routing, focus guards and camera composition through viewport resizes, scene switches and Stop. |
| 3 · Visual logic | Typed values, variables, branching, diagnostics and breakpoints | Author and debug a branching graph. Reject invalid connections, cycles and unbounded work. |
| 4 · Content and recovery | Project-relative references, import, reimport, material overrides, migrations and recovery | Move the project, change an asset, repair a missing one and recover interrupted work without losing authored data. |
| 5 · Shared runtime | Scene loading and execution independent of editor widgets, deterministic cooking and a Windows player | Compare identical scripted sessions in Studio and a clean standalone build. Reject incomplete exports before writing a package. |
| 6 · World and rendering | Streaming terrain and collision, origin shifts, lighting parity, quality and memory limits | Replay a recorded route under explicit budgets. Record host and device costs, missed frames and failures. Exercise resource recovery. |
| 7 · Animation and sound | Authored animation, transitions, spatial sound and synchronized events | Repeat pause, step, seek and Stop while checking resource release and event order. |
| 8 · Release qualification | Automated clean build, project smoke test, compatibility matrix and soak tests | Publish a versioned artifact only after independent installation, performance, stability and recovery checks pass. |

## Integration record

- The project test exercises scripted scene save and reopen, undo and redo, a physics impulse, fixed animation of emission, Pause, Step, Stop and a second Play session. The scripting window test clicks through connection creation, event routing, execution counts and the condition picker. Conditional emission guards round-trip through GVSC20; `gv-core` provides the ordered evaluator used by Studio, carrying emitted values to later guards without allocation. General typed graph pins, variables, arbitrary control flow and breakpoints are still unimplemented.
- The follow camera test verifies persistence and movement with a scripted body. The GPU viewport test switches from orthographic to perspective, changes aspect ratio and returns to the editor projection.
- Project Interact bindings persist across reopen and ignore modifier and repeat events. Contact pairs from the default box physics backend dispatch to both objects on the next fixed script tick; native Jolt builds reject contact scripts until callbacks are integrated.
- Project recovery writes bounded scene checkpoints, offers an explicit recover-or-discard choice on open and leaves recovered work unsaved. Studio can validate and restore a pre-migration scene backup after confirmation, with atomic replacement and rollback on failure. Mesh import stores validated assets under the project root, and both the mesh library and asset catalog use explicit project roots with project-relative registry IDs. Reimport rejects invalid source data without replacing the existing asset and preserves scene references, material overrides and both edit-history stacks. The Assets panel preflight decodes unique scene mesh references, checks glTF sidecars and rejects assets outside the project root. Missing mesh references can be reassigned to an existing project asset, updating every matching object as one undoable edit and rerunning preflight. A fresh headless Studio process opens a relocated project and decodes referenced meshes; corrupted referenced assets are rejected with a diagnostic. Project descriptor migration and full export packaging remain unfinished.

## Current boundary

The current implementation shares typed event and ordered guard evaluation in `gv-core` and runs it inside the Studio physics clock. Event-to-action links can use emission-threshold guards; [Studio instructions](STUDIO_PHASES.md) describe their limits. The scene loader and session controller still live in the editor. Moving them into a common runtime is a prerequisite for standalone export. General graph logic, variables, breakpoints and the export runtime remain open.

The [subsystem inventory](PRODUCTION_ROADMAP.md) and [renderer queue](ENGINEERING_EXECUTION_QUEUE.md) retain the deeper engineering backlog. Work from those lists enters the active sequence when it unblocks one of the workflows above.
