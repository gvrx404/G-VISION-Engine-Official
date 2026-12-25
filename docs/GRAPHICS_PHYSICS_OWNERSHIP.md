# Graphics and physics ownership

## Graphics

G-VISION uses wgpu for GPU access and resource submission. The engine owns its
render graph, shaders, lighting, material system, visibility and streaming.
wgpu provides the platform API layer. Maintaining a custom graphics API layer
would also require maintaining shader translation, synchronization, validation
and platform-specific driver work.

Prioritize native Vulkan, Direct3D 12 and Metal validation where hardware is
available. OpenGL is a compatibility candidate through the wgpu GL backend.
Validate the actual adapter, required limits and shader features before
claiming support. A dedicated OpenGL renderer would require a separate
implementation and ongoing testing. No OpenGL performance or feature parity
is currently claimed.

## Physics

First-party physics lives in `gv-physics`. Its static `TriangleMesh` builds a
bounding volume hierarchy from indexed triangles and supports double-sided
nearest-hit ray queries. Inputs are validated. Mesh geometry and returned
normals are in the mesh coordinate space. Transform rays into that space
before querying and convert hit positions back to world space when instances
are scaled. One collision mesh is limited to 2,000,000 vertices and 2,097,152
triangles; large worlds should use streamed collision chunks.
`TriangleMesh::memory_bytes` and `StaticMeshScene::mesh_memory_bytes` report
retained geometry capacities. `StaticMeshScene::spatial_index_memory_bytes`
reports the flat broad-phase node buffer capacity, and `memory_bytes` combines
these payload estimates; map and allocator bookkeeping are excluded. The
reference `PhysicsWorld` and `PhysicsSnapshot` also report retained body-vector
capacities. `BoxWorld::memory_bytes` includes body storage and its reusable
body and broad-phase scratch buffers. `MeshQueryScratch::memory_bytes` reports
the reusable BVH traversal stack separately. `PartitionCollision::memory_bytes`
adds the static scene estimate, retained mesh-batch scratch and region-key
payloads. The async collision estimate adds revision keys, queued/running keys,
submission scratch, and estimated in-flight region and mesh payloads under a
configurable 256 MiB default worker reservation budget; tree node overhead and
channel storage are excluded. Per-frame async reports expose budget-blocked
work and reserved bytes. Terrain collision cooks move owned triangle indices
into physics and stream positions directly from resident heights to avoid
temporary full-mesh buffers.
Collision readiness signatures use a revision counter, so cached route checks do
not hash every resident region on each query.
`PartitionTerrain::region_payload_capacity_bytes` reports resident terrain
vector capacity. `StreamedCollisionWorld::memory` combines the stream estimate,
terrain region buffers, collision estimate and pending region keys on demand.
It walks the resident collections, so callers should sample it for diagnostics
instead of calculating it on every frame. Terrain edit fingerprints hash the
validated resident fields directly without encoding a temporary byte payload.
Height, material and hole sample batches prevalidate affected regions and
fallibly reserve change storage before mutation, then update touched resident
values instead of cloning full terrain tiles. Undoable height strokes retain
sparse sample deltas, and undo/redo swaps those samples in place. Brush
generation writes directly into its bounded output buffer. Border edits
deduplicate region keys before refreshing content fingerprints. Terrain
transactions and undo history expose retained-capacity memory estimates.
Snapshot restoration swaps validated owned terrain payloads into the resident
region directly, avoiding a temporary clone of the previous tile.
Studio retains lazily cooked collision BVHs under a 256 MiB cache budget.
Oversized BVHs remain queryable but are rebuilt for later queries.

Studio Play uses the first-party translational box world by default. It supports gravity, a floor, sweep-and-prune candidate selection and iterative AABB contact resolution. The solver supports shared Coulomb friction and restitution with a low-speed bounce threshold. Rotated primitives use world-space bounding boxes. Swept AABB collision handles moving and static boxes, including dynamic pairs. The solver advances to the earliest impact and recomputes sweeps after each impulse. A bounded impact budget rejects the step if exhausted. Mesh dynamics and angular motion remain pending. Studio uses the shared fixed clock with bounded catch-up. The optional native build retains Jolt.

The current first-party world also provides sphere queries, snapshots and
buoyancy calculations. It does not yet provide a complete rigid-body contact
solver or continuous collision detection against triangle meshes. Studio's
native play mode still uses the optional Jolt integration. Replacing that
path requires first-party contact generation, constraint solving, angular
dynamics and validation against representative scenes.

## Verification

Run `cargo test --locked -p gv-physics` and
`cargo clippy --locked -p gv-physics --all-targets -- -D warnings`.
