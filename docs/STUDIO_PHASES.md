# Studio development phases

## Test an object script

1. Create a new project or scene. Select the dynamic cube. Open **Inspector → Visual scripting** or search for **Visual scripting** with Ctrl+P.
2. Choose **Connect event to action**. The first connection changes the selected object's tint on Play. Add another connection and choose **Pulse emission**. Studio routes the pulse to **Fixed update**. Adjust its frequency.
3. On the default physics backend, add **Apply impulse**, choose **Interact pressed**, and leave the Y impulse at 5. An impulse requires a dynamic primitive. Incompatible connections block Play and identify the object.
4. Save, reopen the project and press **Play**. Tap the project's Interact key with the viewport active. Inspect the per-connection counts, then **Pause**, **Step** and **Stop**. Stop restores authored materials, poses and the editing view.

The first scripting editor supports up to 16 ordered connections per object. A connection can run unconditionally or use an **Emission >** / **Emission <** threshold. Guards read the object's emission value at the point the ordered connection executes, so an earlier action can change the result of a later guard in that same event. Conditional scripts save as GVSC20; older scene versions and unconditional GVSC19 scripts remain readable. Every simulation tick runs start on the first tick only, then any pending Interact press, contact events queued by the previous physics step, then fixed-update actions. Contact is delivered to both objects in each reported pair and consumed once by the next script tick. Repeated key events are ignored. Presses before the next tick coalesce. Later writes to the same property win. The simulation runs at 128 Hz. Scripts are read-only during Play. Use **Edit graph** to branch or store state across events.

## Build and inspect a toggle

1. Select an object with no script and open **Visual scripting → Edit graph → Use Interact toggle**. The example starts with a Boolean variable named V0. It changes the object's emission between 1 and 0 on successive Interact presses.
2. Choose **Apply graph**, then save and reopen the scene. Only applied edits are saved. **Cancel** drops the draft. Applying a graph converts that object's simple links to graph nodes. Undo restores the previous script.
3. Enter Play with the viewport focused. Tap Interact twice. Watch V0, the True or False result and the run counts in the scripting window. Pause and Step preserve the values. Stop discards them and the next Play starts from the authored defaults.

Each object supports up to 16 nodes and 16 variables. To build your own graph, add a Boolean or a Number, then add **Branch**, **Set variable** and **Action** nodes. Set the event for each node. The first node for an event is its entry. Connect **Next**, **True** and **False** to later nodes of the same event or choose **End**. Node and variable numbers start at zero. **Emission** reads the current value, including changes earlier in the same event. Comparisons require matching types. Only numbers support ordering.

During Play, open the visual scripting window for a graph and enable **Pause before** on any node. Studio stops before that node, shows the current variables, branch result and execution counts, and holds the rest of that fixed tick. **Resume** continues the same event and then advances physics; another enabled breakpoint can pause the tick again. **Step node** executes one effective graph operation and pauses before its next reachable node. If the operation ends the event, execution continues through empty events and objects until another node is reached or the fixed tick completes. The toolbar **Step** continues one simulation fixed tick. Breakpoints reset when a new Play session starts.

The graph canvas shows node order, event labels and colored output pins. Drag a node header to arrange it. Click an output pin and then a target input pin to create or replace a connection; right-click an output pin to disconnect it. Invalid backward or cross-event wires are rejected. The edge selectors below each node remain available for precise edits.

The editor shows the invalid node number and disables Apply until the wiring is valid. Deleting a node disconnects incoming edges. Reconnect any unreachable nodes or delete them. To clear the script, remove every node and variable and apply the empty draft.

## Follow an object in Play

Select an object in the Inspector and click **Follow in Play**. Studio uses the current view angles and distance as the starting orbit around its world position. Set vertical field of view in degrees, distance, pitch and yaw in radians. Assigning a new target clears the previous one. Duplicating the object leaves the original as the camera target. **Remove Play camera** returns to the regular orthographic view.

The perspective camera follows translation and keeps its own orientation. During Play the GPU viewport hides the grid, selection tint and gizmos. Stop returns to the editing view. The projected fallback uses approximate bounds and skips faces crossing the near plane.

GVSC19 adds two tab-separated fields per object for the script and optional camera. GVSC20 keeps those fields and stores emission-threshold conditions in script data. A dash represents an empty field. Saving a scene without scripts or a play camera still writes GVSC18. A scene with a graph uses GVSC21. It can also contain simple links on other objects. Older builds cannot open newer scene versions. Keep a separate copy before opening a project in multiple versions.

## Project input action

In the Inspector, change **Interact** to Space, E, F, Q or R. Visual script nodes listen for **Interact pressed**. The selected key is saved in the active project’s `.gvision-input` settings file and restored when the project opens. Modifier shortcuts and OS key-repeat events do not trigger the action. Project input settings are independent of the scene file and apply to the whole project.

## Project recovery

After a project scene becomes dirty, Studio writes a validated recovery checkpoint every five seconds. Checkpoints live under the project’s `.gvision/recovery` folder; at most three published snapshots are retained. On project open, Studio searches newest to oldest and ignores incomplete, oversized or invalid snapshots. If it finds one, choose **Recover changes** to restore it as unsaved work, or **Discard recovery** to remove the checkpoints and keep the saved scene. Normal **Save** writes the project scene and clears recovery files. Loose scenes do not create recovery checkpoints yet.

## Scene format compatibility

Studio reads the supported legacy GVSC scene versions and normalizes them in memory. When saving a valid scene whose format is older than the new scene, Studio first creates a uniquely named `.pre-migration-*.bak` copy and syncs its contents. It refuses the save if that backup cannot be written, then atomically replaces the scene. Use **Migration backups…** in the Studio toolbar to inspect adjacent backups for the active scene. Select a backup and run **Validate selected backup**; corrupted, oversized or unsupported backups remain visible with an error and cannot be restored. After validation, **Restore…** opens a confirmation prompt. Confirming warns that unsaved scene changes will be discarded, validates the backup again, writes it to a synced temporary file and atomically replaces the scene. If validation or replacement fails, the current scene file is preserved and the temporary file is cleaned up. Cancel keeps the current scene and its unsaved work. Project descriptor migration separately backs up and upgrades GVPJ1 metadata after validating the referenced startup scene.

## Project mesh import

Importing from the Assets panel copies a validated mesh into the active project’s `assets/meshes` folder. glTF sidecars are embedded when the source is read. Scene objects keep the mesh filename, and both the mesh library and asset catalog resolve against an explicit project root; registry IDs remain project-relative after moving the folder. If a mesh reference is missing, importing a valid file with the same filename repairs it automatically. If the replacement has a different filename, run **Preflight referenced assets**, expand **Repair missing mesh references**, select an existing project mesh and choose **Replace references**. Studio updates every object using that missing filename, records one undoable scene edit and immediately reruns preflight. **Reimport existing** validates the replacement before swapping the file, restores the original if promotion fails, reloads only that mesh, and keeps scene references, overrides, and undo/redo history. Preflight decodes each unique scene mesh, checks glTF sidecars, reports missing or malformed sources, and rejects project assets that resolve outside the project root. A packaged runtime and complete export pipeline are not implemented yet.

For a mesh object, the Inspector’s **Material** section edits color and emission and can override metallic and roughness. The values are stored in the scene and flow into the same GPU mesh payload before and during Play. Imported glTF texture maps and material sections remain attached to the mesh.

Choose **Preflight referenced assets** in the Assets panel to check scene mesh filenames against the active project catalog and inspect JSON glTF sidecars for missing files or unsafe dependency paths. The report lists unique issues. Missing scene references can be mapped to an existing project mesh; replacements apply to all matching objects and support undo and redo. A complete packaged export preflight remains unimplemented.

For a headless fresh-process startup check, run `gv-studio --check-project <project-folder>`. The shared `gv-project` service opens the descriptor and validates the selected scene before any legacy migration; Studio then applies its hierarchy checks, binds the relocated project asset libraries, and decodes every referenced mesh. Invalid referenced assets return a nonzero exit code with the asset preflight report. This verifies project loading and mesh dependencies without opening a GPU window. Opening a legacy `GVPJ1` project saves the original descriptor as `gvision.gvproject.pre-migration.bak`, then upgrades it to `GVPJ2` with a project-local startup scene filename. An invalid scene or conflicting backup blocks migration and leaves the descriptor unchanged.

## Physics contact event

In **Visual scripting**, connect **On contact** to a typed action. The default box-physics Play backend reports unique overlapping body pairs after each fixed step. Studio delivers the event to each participant on the next script tick; it is consumed once for that tick. Scene object indices are the physics body identities, so a loaded scene routes contacts back to its owning objects. Contact detection is bounded to 16,384 reported pairs; if a step exceeds that limit or cannot reserve memory, Studio pauses with a processing error. The native Jolt backend does not expose integrated contact callbacks yet; Play blocks scripts that use **On contact** in native builds.

## Implemented

- Authored scene object, camera and visual program types, plus script program encoding, are defined in `gv-core` and used by Studio. The outer scene file encoding and decoding still live in the editor.
- Studio shell, scene outliner and numeric transform inspector.
- Scene save/load through GVSC21 with persistent object IDs, lighting and exposure settings, mesh material overrides, rigid-body roles, conditional visual scripts and a follow camera. Older scene versions remain readable.
- Play/Stop with native Jolt boxes and static mesh colliders.
- Authored static or dynamic primitive rigid bodies persist in GVSC18 scenes. The default Play path uses box collision and the native path uses Jolt.
- Play, Pause, Resume, Step and Stop operate on the simulation clock. Stop restores authored objects, selection and the editor camera from the start of the session.
- Dirty project scenes get bounded, validated recovery snapshots. Opening the project offers explicit recovery or discard; recovered edits remain unsaved, and normal Save clears the snapshots without replacing the project scene during checkpoint writes. Loose scenes are not checkpointed.
- Visual scripts can react to fixed-step contacts in the default box-physics Play backend. Pair reporting is bounded, ordered and deduplicated; both participants receive the event on the next script tick. Native Jolt contact callbacks remain unintegrated and are rejected explicitly.
- New Project creates a `GVPJ2` project descriptor with a validated startup-scene filename, a static ground and dynamic cube, and asset directories. Opening `GVPJ1` projects upgrades the descriptor after scene validation and retains a pre-migration copy. Open Project loads the descriptor-selected scene and switches the active asset library. Enter a folder path in the project dialog; Enter submits and Escape cancels.
- New scene resets the active scene to a static ground and dynamic cube. Unsaved edits require explicit discard confirmation before reset.
- Studio shows unsaved scene changes and requires a save before switching projects. Loading another scene asks before discarding edits and clears scene undo history. Switching projects clears the previous project's asset, terrain, animation, and GPU state. Play restores authored lighting along with objects and the editor view.
- Parent-child transforms, reparenting and cycle validation.
- Multi-selection, marquee selection, undo/redo, move/scale/rotation gizmos and snapping.
- GPU viewport for oriented cubes, imported meshes and a grid.
- Viewport camera navigation with mouse orbit, wheel zoom, WASD movement and Q/E vertical movement. Hold Shift to move faster.
- Direct GPU texture sharing between the renderer and Studio UI, with texture reuse on resize.
- Searchable library for scenes and static OBJ, GLB and glTF meshes.
- Decoded mesh and collision caches release entries no longer referenced by the active scene.
- Imported OBJ, glTF and terrain meshes are validated for finite vertex data, valid triangles, ordered bounds, contiguous material sections and valid texture dimensions before cache admission.
- The editor builds collision meshes directly from decoded mesh positions without a temporary positions vector.
- Reused scene assembly buffers shrink after large scenes are reduced. The shrink threshold uses a 4,096-vertex and 128-entry minimum floor with 2x hysteresis to avoid allocation churn.
- Viewport resources reports the retained scene-assembly scratch capacity; decoded assets and GPU allocations are excluded from that figure.
- Viewport resources also reports decoded mesh and collision capacities from cached snapshots; allocator bookkeeping and GPU allocations are excluded.
- Viewport resources reports the RGBA8 offscreen color target estimate separately from the renderer's HDR/depth attachment pool. Both are capacity estimates and exclude driver allocation overhead.
- Tracked viewport resources reports deduplicated logical RGBA8 scene texture payload, including generated mip levels, separately from CPU decoded asset storage and excluding GPU row padding and driver overhead.
- Tracked viewport resources includes allocated current-position, previous-position, and index GPU buffers for the active mesh batch; the panel does not claim to report total device memory.
- Tracked viewport resources includes logical Depth32Float texture bytes for directional cascade, spot, and point shadow maps; driver allocation overhead is excluded.
- Tracked CPU and GPU subtotals sum only the displayed categories. They exclude unreported process allocations, other GPU resources, and driver overhead.
- Mesh uploads reuse the prior CPU position snapshot allocation after checking the unchanged prefix, avoiding a fresh full-batch position vector on each scene upload. A 2x hysteresis trim with a 256-position floor releases oversized snapshots after substantial reductions.
- Create and edit terrain cells in Studio with stroke undo, grass and stone paint, and static collision.
- Preview navigation between editable endpoints on a selected terrain cell.
- Per-object color, emission and optional mesh metallic/roughness controls.
- Editable sun azimuth, elevation and intensity, with matching direct light and shadow direction. One point light and one spot light illuminate cubes and meshes without local shadows.
- Embedded and packaged glTF base-color, metallic-roughness, emissive, normal and occlusion textures, alpha masks, double-sided surfaces and material factors in the GPU viewport.

## Current limits

The GPU viewport shares the UI device and displays the render texture directly. It falls back to the projected viewport on GPU errors. Viewport navigation uses WASD, Q/E, Shift, mouse drag and wheel while the viewport is hovered. Scale edits act on each selected object's local axes. Parent transforms use composed position, quaternion and component-wise scale. Studio and Player can each load one skinned glTF primitive and advance its clips through fixed-tick, phase-synchronized crossfades; both show a clip selector when an asset has multiple animations. The sample includes an original delivery character rig; a CPU route test checks grounded IK against its authored terrain. Rendered animation quality during a manual traversal still needs checking. Other imported meshes remain static during Play. The default physics path uses a box sized from imported mesh bounds; irregular mesh collision remains approximate. Project switching changes Studio's working directory so the current asset library and scene paths resolve inside the project. In the shared PlaySession, WASD moves the first eligible dynamic primitive, Shift runs, C crouches and Space jumps while also dispatching the configured interact event. These controls are implemented in Studio and Player; end-to-end manual route traversal through both windows is not yet verified. Native builds use the same PlaySession with Jolt capsule sweeps, the configured slope limit and step height. Native contact callbacks are not integrated, so Studio rejects scripts using contact events in native mode. Cargo mass, mounting offset, stamina, balance bracing, stumbling and landing damage are available through the runtime API with values in `gv-gameplay/data/cargo_balance.json`. Studio's Delivery… panel edits `assets/delivery.json`; Studio and Player use the shared interact input at pickup and delivery points, show the loop phase and score, and save/resume progress through `saves/delivery.gvsave`. Studio and Player register GVC regions with the shared runtime, which samples material weights beneath the character to scale grip and queue footstep sound IDs. Studio's `audio` feature supports spatial WAVE clips assigned per sound ID with a generic fallback. Player's `audio` feature reads the bounded `assets/footsteps.gvsteps` map and plays matching project-contained WAVE clips spatially. Optional `assets/water.gvwater` regions render in both Play hosts and affect current drift and rain grip. Studio's Water… panel edits the project file with runtime validation before save. The default box backend still has no capsule slope or step behavior.

## Next phases

- Shared material assets and editable material instances.
- Terrain streaming and navigation across multiple cells.
- Persistent lighting assets, animation, streaming and profiling workflows.

## Run

From the workspace root run `cargo run -p gv-editor --bin gv-studio --features native`.

To reopen a project directly, add `-- --project C:\\path\\to\\project`. Studio also offers New project and Open project in the toolbar.

For the native delivery slice, run `cargo run --locked -p gv-editor --features native --bin gv-studio -- --project Game-engine/Delivery-Slice` from the workspace root.

To check project descriptor and scene loading in a fresh, headless Studio process, run `cargo run --locked -p gv-editor --bin gv-studio -- --check-project "C:\\path\\to\\project"`. The command exits nonzero and prints a diagnostic if the descriptor or scene cannot be opened; on success it reports the resolved project path and loaded scene and mesh counts.

To cook a validated project payload into a new checksummed asset pack, run `cargo run --locked -p gv-editor --bin gv-studio -- --cook-project "C:\\path\\to\\project" "C:\\path\\to\\build\\game.gvpack"`. The command validates the startup scene and referenced project meshes before staging the project descriptor, startup scene and `assets/` tree. It rejects symlinks and unsupported entries, refuses to replace an existing pack, and verifies the generated pack before publishing it. This produces the content bundle only; it does not include a standalone player executable.

To create a standalone same-host folder package, build `gv-player` first and run `gv-player --package <project-folder> <new-output-folder>`. The command stages the current player executable and a copy of the project, validates the copied startup scene and render data, then writes a bounded `PACKAGE.json` inventory with SHA-256 checksums before atomically publishing the new folder. Run `gv-player --verify-package <output-folder>` to reject missing, changed, or unlisted files. The sample package has been verified and launched on the development machine; clean Windows installation and cross-machine qualification remain unverified. Start it with `gv-player.exe --project .\project` from the package folder.

To initialize the Player and advance one fixed Play tick without opening a GPU window, run `gv-player --smoke-project <project-folder>`. Windows CI packages the delivery project and runs this command with the bundled executable and `PATH` restricted to Windows `System32` through `tools/release/smoke_player.py`.

Use Ctrl/Command+N to create a new starter scene, Ctrl/Command+S to save and Ctrl/Command+L to load. Loading or creating a scene asks before discarding edits. Ctrl/Command+Z and Ctrl/Command+Shift+Z undo and redo; Ctrl/Command+A selects all, Ctrl/Command+D duplicates the primary object and Delete removes selected objects. Escape clears extra selection. Delete is also available in the command palette. Use Ctrl/Command+click for multi-selection and Shift+drag for a selection rectangle. **Frame selection** or F fits the camera to selected objects; **Frame all** or Home fits the whole scene. Hover the viewport for WASD movement, Q/E vertical movement, Shift to move faster, right-drag to look, middle-drag to pan and wheel to zoom. Primary drag edits the active gizmo or draws a Shift marquee. Choose Move, Scale or Rotate to edit. Snap uses the grid step for movement and 15-degree increments for rotation. Assets opens the mesh and scene library.
