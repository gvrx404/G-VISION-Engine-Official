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

- The project test exercises scripted scene save and reopen, undo and redo, a physics impulse, fixed animation of emission, Pause, Step, Stop and a second Play session. The scripting window test authors event-action links and a conditional graph, persists GVSC21, and exercises run counts and branch decisions. `gv-core` validates and evaluates bounded typed values, Boolean/number variables and forward branch graphs without allocation during dispatch. Its resumable dispatch cursor executes one node while preserving event, branch, emission and variable state. The Studio graph canvas supports node dragging, pin-to-pin connections, disconnection and validation before Apply. Studio can pause before a selected graph node, inspect live state, step one effective graph operation, or resume the same fixed tick; breakpoints reset on each Play session.
- The `gv-project` open result carries its decoded startup document into the shared `gv-core` playback test, which runs a `Start` emission action headlessly after project creation and reopen. This verifies the project-to-runtime data seam; it does not yet verify a standalone player window or renderer parity.
- The follow camera test verifies persistence and movement with a scripted body. The GPU viewport test switches from orthographic to perspective, changes aspect ratio and returns to the editor projection.
- Project Interact bindings persist across reopen and ignore modifier and repeat events. Contact pairs from the default box physics backend dispatch to both objects on the next fixed script tick; native Jolt builds reject contact scripts until callbacks are integrated.
- Project recovery writes bounded scene checkpoints, offers an explicit recover-or-discard choice on open and leaves recovered work unsaved. Studio can validate and restore a pre-migration scene backup after confirmation, with atomic replacement and rollback on failure. Mesh import stores validated assets under the project root, and both the mesh library and asset catalog use explicit project roots with project-relative registry IDs. Reimport rejects invalid source data without replacing the existing asset and preserves scene references, material overrides and both edit-history stacks. The Assets panel preflight decodes unique scene mesh references, checks glTF sidecars and rejects assets outside the project root. Missing mesh references can be reassigned to an existing project asset, updating every matching object as one undoable edit and rerunning preflight. A fresh headless Studio process opens relocated projects and decodes referenced meshes; corrupted referenced assets are rejected with a diagnostic. Scene and descriptor backup recovery are implemented, and GVPJ1 descriptors migrate to GVPJ2 after startup-scene validation. Scene-format migration and full export packaging remain unfinished.

## Current boundary

The current implementation shares bounded typed graph evaluation, graph serialization, scene playback execution, authored scene objects, cameras, renderer-independent lighting settings, size-bounded scene document encoding and decoding, GVSC object record serialization, and renderer-independent hierarchy validation in `gv-core`. The `gv-project` crate owns project creation, descriptor parsing, safe startup-scene resolution, bounded scene validation/loading, and GVPJ1 migration with a preserved backup. Its open result carries the exact decoded startup document Studio validates and installs, avoiding a second file read. Studio applies backend capability checks, camera-count and asset validation, scene-file replacement and scene migration backups, and drives shared playback on its fixed clock. Graphs support typed Boolean and number variables, forward branches and event/action nodes; the [Studio instructions](STUDIO_PHASES.md) describe authoring limits. Studio breakpoints can suspend before a graph node, step one effective graph operation, and resume the retained fixed tick. Breakpoint sets reset each Play session. Session orchestration still lives in the editor. A common player host and standalone packaging remain prerequisites for complete game export.

The [subsystem inventory](PRODUCTION_ROADMAP.md) and [renderer queue](ENGINEERING_EXECUTION_QUEUE.md) retain the deeper engineering backlog. Work from those lists enters the active sequence when it unblocks one of the workflows above.

## Next player-host sequence

1. Add a `gv-player` executable that accepts a project folder and receives `OpenedProject` from `gv-project`; do not add a second project or scene format.
2. Move only reusable scene-to-render preparation out of the Studio viewport into a runtime-facing crate, keeping editor widgets and authoring state in Studio.
3. Load project-root assets through the existing asset library, then render the decoded startup scene with the same renderer and authored lighting settings.
4. Drive `gv-core` playback from a fixed runtime clock and connect runtime effects to the selected physics backend.
5. Add a clean-process parity test that loads one project in Studio and the player, then compares scene identity, script events, material effects and fixed-step outcomes before packaging.

The project-open-to-headless-playback seam is now tested. The executable, reusable render preparation, backend integration, parity test and package are still unfinished.
