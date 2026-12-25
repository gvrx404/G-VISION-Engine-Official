# Terrain collision streaming

`gv_terrain::collision::build` produces local-space triangle meshes with the
same diagonals and hole masks as terrain rendering. The anchor uses double
precision so large world coordinates can be reduced to a physics origin.

Enable `gv-jolt` with the `terrain` feature to use `TerrainColliders` and
`CollisionStream`. The stream reserves bounded requests, rejects stale results,
installs meshes on the physics thread and releases bodies outside the keep
radius. Fully masked regions are tracked without creating a physics body.
Call `clear` before discarding the stream. The origin is fixed for the lifetime
of the stream. Rebuilding the physics world and colliders is required to rebase.

`cargo test --locked -p gv-jolt --features terrain` exercises native ray hits,
replacement, unload and cancelled requests. Native source and compiler setup
are described in [Native integrations](NATIVE_INTEGRATIONS.md). Runtime budgets
for large collision worlds and asynchronous mesh cooking are still pending.

## Collision timing

Run `cargo run --locked --release -p gv-world --features physics --example collision_benchmark`.
The benchmark measures synchronous mesh generation and native installation,
replacement and removal separately over 32 samples after two warmups.
On the local Ryzen 5 7600X, 65 by 65 samples took 3.025 ms p95 to install,
and 129 by 129 took 12.395 ms p95. Results are in
[the local baseline](../benchmarks/baselines/collision-local-ryzen7600x.json).
This single-region test excludes streaming IO and simulation. Larger regions
can exceed an 8 ms streaming budget even with a one-install limit.

`PreparedCollider::prepare` builds and cooks a Jolt shape independently of the
physics world and can run on a worker thread. Pass the result to
`TerrainColliders::install_prepared` on the physics thread. The caller must
discard results when the source region has been edited or unloaded. The
prepared shape owns its native reference until dropped. The existing
`WorldPhysics::update` path remains synchronous.

With the `gv-world` `physics` feature, `AsyncWorldPhysics` provides an opt-in
worker queue. Pass every world change and edited region to `update` before
processing more completions. It discards obsolete revisions and releases
unloaded bodies immediately. Submission and completion budgets are separate.
The capacity bounds outstanding jobs, including completed jobs awaiting pickup.
The queued region IDs remain until submitted or unloaded. Call `clear` with
the owning physics world before discarding the bridge. Failed preparations or
installs are reported in the update statistics and can be resubmitted by
notifying the bridge of the affected region again.

`update_near` prioritizes queued regions by distance in region coordinates
from a supplied camera region. Equal distances favor older revisions. The
selection scans the queue and does not preempt submitted jobs. Distant work
can wait indefinitely while nearer work keeps arriving.

The integration test covers edits and unloads during cooking. Body creation
still occurs on the physics thread. Streaming latency and body creation costs
under production workloads remain to be measured.

Superseded and unloaded jobs are cancelled before cooking when they have not
yet started. A native cook already in progress finishes and its result is
discarded. Shutdown cancels queued work and joins the workers.

`Physics::new` defaults to 4,096 bodies. Use `Physics::with_capacity` to select
a power of two from 16 through 65,536. `body_usage` reports the current count
and configured capacity. Handle lookup and ray hit resolution use indexes,
and removed slots are reused with fresh handles. The limit includes terrain
and other bodies. Replacements need a free slot while the previous body remains
installed. A failed replacement preserves the previous collider.

The asynchronous bridge defers a prepared shape when the physics world is
full. It retains the result and retries on a later update without recooking.
The `deferred` count reports this condition. Blocked results rotate through
the ready queue, allowing empty terrain and stale results to be processed
while body capacity is exhausted. Each update respects the completion budget.

## Background collision burst benchmark

Run `cargo run --locked --release -p gv-world --features physics --example async_collision_benchmark`.
The benchmark loads 25 regions before timing a synchronous burst and a
background burst. The background path submits at most four jobs and processes
one completion per update, with two workers and eight outstanding slots.
Active update timings include snapshot copying and body installation. They
exclude worker time and idle polling. Drain time includes the polling sleeps.

Pass `-- --completion-budget-ms 2` after the example name to exercise the
camera-prioritized, time-budgeted completion API. The output records the
configured budget. The benchmark still processes at most one completion per
update, and a single installation can exceed the time budget.

On the local Ryzen 5 7600X, 65 by 65 regions took 73.661 ms in one synchronous
update. Background active updates measured 0.036 ms p95 and drained in
42.653 ms. For 129 by 129 regions, the respective figures were 295.685 ms,
0.163 ms and 157.560 ms. Each is a single synthetic burst. These measurements
do not include rendering or simulation. See the
[raw baseline](../benchmarks/baselines/async-collision-local-ryzen7600x.json).

## Background partition collision

Enable `gv-world/async-collision` to use `AsyncPartitionCollision` with a shared
`gv_jobs::JobPool`. Pass terrain activation, release and edit notifications to
`update` before reading the collision scene. Submit and completion budgets
control work per call. The capacity also includes completed jobs awaiting pickup.

Use `collision().ready(id)` or the streamed movement adapter to check readiness.
The previous mesh can remain installed during an edit, but the region is marked
unready until its replacement arrives. Superseded results are discarded.
`update_near` prioritizes region coordinates near a camera. Sustained nearby
work can delay distant regions.

`rebase` switches the local frame and queues resident collision for rebuilding.
Coordinate the new origin with the rest of the simulation. Collision remains
unavailable until the affected regions have been rebuilt. Snapshot copying and
scene index updates still occur on the calling thread.

For coordinated streaming, construct `StreamedCollisionWorld` from a
`PartitionStream`, `PartitionTerrain` and `AsyncPartitionCollision`. Call
`update` with the desired root cells and per-frame budgets. The service
activates terrain before installing collision completions. Pass its `terrain()`
and `collision()` references to the streamed character adapter.

`edit_region` validates a copy before committing it and immediately marks
collision unready. Subsequent updates rebuild the collision. These edits last
only while the region is resident. Persist changes separately before unloading
if they must survive a reload. Coordinate shared border samples when editing
adjacent regions.

### Saving edited regions

Create a `TerrainEditStore::for_revision` with a private directory, the world
asset revision, a sample limit and a total byte limit. Use `save_region` while
the region is resident. After loading it again, call `restore_region` before
allowing movement in the region. A successful restore invalidates collision
until the next rebuild finishes. Missing snapshots return false and corrupt
snapshots return an error.

The store uses one writer per directory and replaces files after writing and
syncing a temporary file. It reconstructs its byte-budget counter when opened,
then updates the counter after successful saves and removals. Snapshot reads
reserve only the validated file size and reject size changes while reading.
Disk operations are synchronous. Schedule them away from latency-sensitive
frame work. Keep the revision stable for the same source assets and change it
when those assets change.

For automatic restoration on activation, call `update_with_store` with the
revision-scoped store and a restore budget. The frame's `restores` report
contains the remaining count and any read failures. Failed regions remain
unready for collision and are retried on later calls. Repair or remove a
corrupt snapshot explicitly to recover. Use the same store for every update
while streaming this world. Regions already active before enabling this method
are not automatically restored.

The restore budget limits the number of synchronous disk reads per update.
Saving remains explicit. Pending regions cannot be edited or saved until
restoration finishes.

For a conservative save-before-unload policy, use
`update_preserving_edits` with separate save and restore budgets. It flushes
all dirty resident regions before advancing streaming. If a save fails or the
budget is exhausted, it returns a `TerrainSaveBlocked` error and leaves
streaming unchanged. Retry on a later frame after resolving the error.

The regular update methods permit unsaved releases and report them in
`unsaved_releases`. Successful saves clear the dirty flag. Restoring a
snapshot explicitly also clears it.

Use `set_height_samples` for world-space integer sample edits. Shared border
samples are updated in every touching region. All touching regions must be
resident. Invalid input leaves the whole edit unchanged. The world service
marks affected regions dirty and invalidates their collision immediately.
Use `save_dirty` or `update_preserving_edits` to persist them.

For undoable strokes, call `sculpt_transaction` and record the returned
transaction in `TerrainHistory`. The history bounds stored samples and
transaction count. Undo and redo preserve unrelated height changes and
report conflicts when a touched sample has changed. Failed operations leave
the history intact. Shared-border copies count toward the sample budget.

`BrushFalloff` supports linear, smooth and constant weights.
`sculpt_transaction_with_falloff`, `flatten_transaction` and
`smooth_transaction` produce undoable strokes. Smoothing reads the four
neighboring samples before applying changes and requires those regions to be
resident. Strength for flattening and smoothing ranges from zero to one.

Use `set_hole_cells` for world-space unit quads. Hole edits invalidate
collision. Use `paint_layer` to blend one of four material layers with a
brush. Painted weights sum to 255, including shared border copies. Material
changes mark regions dirty and update their fingerprints without rebuilding
collision. Save them through the same terrain edit store.
