# Studio development phases

## Test an object script

1. Create a new project or scene. Select the dynamic cube. Open **Inspector → Visual scripting** or search for **Visual scripting** with Ctrl+P.
2. Choose **Connect event to action**. The first connection changes the selected object's tint on Play. Add another connection and choose **Pulse emission**. Studio routes the pulse to **Fixed update**. Adjust its frequency.
3. On the default physics backend, add **Apply impulse**, choose **Space pressed**, and leave the Y impulse at 5. An impulse requires a dynamic primitive. Incompatible connections block Play and identify the object.
4. Save, reopen the project and press **Play**. Tap Space with the viewport active. Inspect the per-connection counts, then **Pause**, **Step** and **Stop**. Stop restores authored materials, poses and the editing view.

The first scripting editor supports up to 16 ordered connections per object. Every simulation tick runs start on the first tick only, then any pending Space press, then fixed-update actions. Repeated key events are ignored. Presses before the next tick coalesce. Later writes to the same property win. The simulation runs at 128 Hz. Scripts are read-only during Play. Variables, branching, breakpoints and configurable bindings remain open.

## Follow an object in Play

Select an object in the Inspector and click **Follow in Play**. Studio uses the current view angles and distance as the starting orbit around its world position. Set vertical field of view in degrees, distance, pitch and yaw in radians. Assigning a new target clears the previous one. Duplicating the object leaves the original as the camera target. **Remove Play camera** returns to the regular orthographic view.

The perspective camera follows translation and keeps its own orientation. During Play the GPU viewport hides the grid, selection tint and gizmos. Stop returns to the editing view. The projected fallback uses approximate bounds and skips faces crossing the near plane.

GVSC19 adds two tab-separated fields per object for the script and optional camera. A dash represents an empty field. Saving a scene without either feature still writes GVSC18. Older Studio builds cannot load GVSC19. Keep a separate copy before opening a project in multiple versions.

## Implemented

- Studio shell, scene outliner and numeric transform inspector.
- Scene save/load through GVSC19 with persistent object IDs, lighting and exposure settings, mesh material overrides, rigid-body roles, visual scripts and a follow camera. Older scene versions remain readable.
- Play/Stop with native Jolt boxes and static mesh colliders.
- Authored static or dynamic primitive rigid bodies persist in GVSC18 scenes. The default Play path uses box collision and the native path uses Jolt.
- Play, Pause, Resume, Step and Stop operate on the simulation clock. Stop restores authored objects, selection and the editor camera from the start of the session.
- New Project creates a versioned project descriptor, a static ground and dynamic cube, and asset directories. Open Project loads the saved scene and switches the active asset library. Enter a folder path in the project dialog; Enter submits and Escape cancels.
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

The GPU viewport shares the UI device and displays the render texture directly. It falls back to the projected viewport on GPU errors. Viewport navigation uses WASD, Q/E, Shift, mouse drag and wheel while the viewport is hovered. Scale edits act on each selected object's local axes. Parent transforms use composed position, quaternion and component-wise scale. Imported meshes are static during Play. The default physics path uses a box sized from imported mesh bounds; irregular mesh collision remains approximate. Project switching changes Studio's working directory so the current asset library and scene paths resolve inside the project. Space events and a perspective follow camera are available in Studio Play. Project input bindings and a standalone player remain open.

## Next phases

- Shared material assets and editable material instances.
- Terrain streaming and navigation across multiple cells.
- Persistent lighting assets, animation, streaming and profiling workflows.

## Run

From the workspace root run `cargo run -p gv-editor --bin gv-studio --features native`.

To reopen a project directly, add `-- --project C:\\path\\to\\project`. Studio also offers New project and Open project in the toolbar.

Use Ctrl/Command+N to create a new starter scene, Ctrl/Command+S to save and Ctrl/Command+L to load. Loading or creating a scene asks before discarding edits. Ctrl/Command+Z and Ctrl/Command+Shift+Z undo and redo; Ctrl/Command+A selects all, Ctrl/Command+D duplicates the primary object and Delete removes selected objects. Escape clears extra selection. Delete is also available in the command palette. Use Ctrl/Command+click for multi-selection and Shift+drag for a selection rectangle. **Frame selection** or F fits the camera to selected objects; **Frame all** or Home fits the whole scene. Hover the viewport for WASD movement, Q/E vertical movement, Shift to move faster, right-drag to look, middle-drag to pan and wheel to zoom. Primary drag edits the active gizmo or draws a Shift marquee. Choose Move, Scale or Rotate to edit. Snap uses the grid step for movement and 15-degree increments for rotation. Assets opens the mesh and scene library.
