# Partition navigation

Enable `gv-world`'s `navigation` feature to use `PartitionNavigation`.
The feature uses the native Recast integration described in
[native integrations](NATIVE_INTEGRATIONS.md).

`NavigationTile` encodes a GVN1 source asset containing a world-space origin,
local vertices, triangle indices and an agent radius. Include the asset name
in the cell manifest and immutable GVS1 pack. Call `sync` after updating the
partition stream. Its budget limits the number of synchronous tile bakes;
released assets are removed even when the budget is zero.

`path` queries one active tile using world-space endpoints and writes up to
256 world-space points into the provided buffer.

`route` searches active tiles using up to 4,096 explicit bidirectional
`NavigationLink` connections. In-tile paths are validated by Recast. Links
represent traversable connections supplied by the caller.

`NavigationLinks` encodes authored links as GVL1 assets. Include them in the
partition manifest and pack. Both navigation synchronizers load and release
these assets. `route_with_streamed_links` uses the resident links and accepts
up to 4,096 links in the start tile's connected active component. Links in
unrelated components do not consume the query limit. Search uses a priority
queue with a straight-line heuristic and checks neighbors within the current
tile or across its link. Link endpoints are validated when crossing a link.
Identical link endpoints within a tile share a search node. Duplicate
bidirectional connections are collapsed. Tiles with many distinct links can
still require many native path queries.

Use `AsyncNavigation::new(workers, capacity)` for background baking. Call
`sync(stream, submit_budget, completion_budget)` each update and query through
`navigation()`. Removed assets cancel pending work. Late completions are
discarded. Outstanding jobs remain bounded until collected. Dropping the
object joins workers, including any bake already in progress.

## Benchmark

Run `cargo run --locked --release -p gv-world --features navigation --example navigation_stream_benchmark -- 128 8`.
The arguments are tile count and links per neighboring tile pair. The synthetic
chain uses flat 10 m tiles. The [local results](../benchmarks/results/navigation-stream-chain.json)
include 512 tiles with one link per pair and 128 tiles with eight links per pair.
Route percentiles use ten queries. Bake wall time includes polling and worker
startup. The `pass` field confirms successful routes and bakes without a latency
threshold. Dense production geometry remains unmeasured.

The [goal-directed search run](../benchmarks/results/navigation-stream-astar.json)
recorded a 7.176 ms median for 128 tiles with eight links per pair, compared
with 7.026 ms in the earlier run. These samples show no demonstrated speedup.

## Route cache

Streamed routes use a bounded least-recently-used cache for identical tile
names and exact endpoint coordinates. The default is 16 entries, configurable
with `set_route_cache_capacity` up to 64. Zero disables caching. Routes longer
than 4,096 points are not cached. Tile or link activation and release invalidate
the cache in both synchronizers. Each hit returns a copy of the route.

`WaypointPath` and `WorldWaypointPath` encode versioned local (`GLP1`) and
world-space (`GWP1`) routes with checked byte counts. Decoding and path-cache
construction use fallible reservations, so allocation failure returns `None`
without partially replacing a caller's reusable encoding buffer.

The benchmark reports cold route percentiles separately from warm repeated
queries. Cold measurements clear the cache before each query. Cache hits
measure exact repeats and do not predict moving-agent workloads.

## Search budgets

`route_with_budget` limits native path queries and returns search statistics
alongside the optional route. If `budget_exhausted` is true, retry with a
larger budget to establish reachability. Each retry starts a new search.
The budget covers native queries, including endpoint validation. Graph
construction and allocation still occur before the budget is applied.

The stream benchmark also reports expanded nodes and native query counts
for a separate uncached search using the authored links.

Search skips native path queries when the straight-line lower bound already
exceeds the best known distance to a node. The `lower_bound_pruned` statistic
counts these skipped candidates. See the
[pruned benchmark](../benchmarks/results/navigation-stream-pruned.json)
for synthetic measurements.

When a goal route is already known, the search also skips candidates whose
straight-line continuation exceeds that route's cost. The
`goal_bound_pruned` statistic counts these candidates. The benefit depends on
how early a valid goal route is discovered.

# Terrain sources

With the `navigation` feature enabled, `WorldStream::navigation_tile(id, radius)` creates a `NavigationTile` from the current resident terrain. It includes height edits, omits hole quads and keeps vertices local to the region origin. `NavigationTile::from_terrain` also accepts a terrain region directly.

The source format supports up to 65,535 vertices and 131,072 triangles per tile. Larger regions need subdivision. Rebuild and rebake affected tiles after terrain edits. The tile conversion does not automatically replace active navigation meshes.

`gv_world::navigation_agent::PathFollower` advances a world-space route using speed and elapsed seconds. Pass the route to `set_path`, then use `advance` each update. Clear or replace the path when navigation tiles are released. Use `advance_checked` to validate proposed segments with a caller-supplied collision query. A rejected segment returns `Blocked` and retains the remaining route for retry. `advance_on_terrain` checks traversed cells for resident, non-hole terrain and casts a point ray with vertical clearance. Traversal fails closed when its cell budget is exhausted. Use a physics shape sweep through `advance_checked` for character-volume clearance.

With the physics feature enabled, `advance_with_capsule` sweeps an upright Jolt capsule along each segment. Positions represent capsule centers, and the physics origin maps world coordinates into the local physics frame. The half-height describes the cylinder only. This method includes all bodies. Use `advance_checked` to combine custom queries with terrain residency checks. Invalid sweep inputs and native errors block movement.

Use `advance_with_capsule_ignoring` with the character's world-local body handle to exclude its own collider. A stale handle blocks movement. Handles must come from the same physics world. Jolt also exposes `try_sweep_capsule_ignoring` for direct queries.

Use `advance_on_terrain_with_capsule` to require both resident terrain beneath the capsule centerline and a clear physics sweep. The terrain check uses the capsule's lowest point and the supplied vertical clearance. It does not check terrain residency across the capsule footprint. Physics colliders are still included in the sweep, so a capsule touching a terrain collider can be blocked. Contact sliding and grounding require a separate movement controller.

For background rebuilding, call `AsyncNavigation::update_terrain(&world, &changed_ids, radius)` after edits or streaming changes, then call `sync` with the partition stream and bake budgets. Changed tiles are removed from route queries until their replacement finishes. Unloaded regions remove their runtime sources. Up to 256 runtime terrain tiles are retained. Use `terrain_navigation_name(id)` when querying paths or linking tiles. Runtime sources take precedence over streamed assets with the same name.

The latest 96-tile, two-links-per-edge run is recorded in the same result file. It reported 0.414 ms cold-route p50, 0.792 ms p95, and 0.405 ms p50 for uncached endpoints reusing the resident link graph.
