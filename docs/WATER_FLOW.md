# Terrain water flow

`gv_terrain::water_flow::WaterFlow` redistributes water on a regular, equal-area height grid. Ground elevations, water depths and cell size are measured in meters. `volume()` reports cubic meters.

Call `step(seconds, rate)` with finite, nonnegative inputs whose product is at most 0.25. Each step exchanges water between four neighboring cells, limits outflow to available depth and uses closed outer boundaries. Invalid steps leave depths unchanged. The solver reuses its scratch buffers.

The `mesh(corner, origin, min_depth)` method produces an origin-relative `WaterMesh` for the forward renderer's `add_water` API. It samples cell centers and omits triangles touching cells at or below the depth threshold. Rebuild the mesh when the wet footprint changes. The renderer currently requires at least one triangle.

Submit the initial nonempty mesh with `ForwardRenderer::add_water` and use `update_water_mesh` for subsequent meshes with the same vertex count. The index buffer grows when needed and is reused as the footprint shrinks. An empty index list hides the surface. Water bodies registered with `add_water_body` retain their separate grid update path.

`gv_world::partition_water` loads GWF1 water tiles from resident partition assets with a per-sync decode budget. It releases tiles when their assets leave residency. Use `encode` to snapshot a tile before eviction if changes need to survive reload.

`PartitionWater::exchange` transfers water across a shared edge of two aligned resident tiles with equal cell size. Call once per neighbor pair per tick in a consistent order. Exchange is sequential, and partial edge overlaps are unsupported. Coordinates must match exactly.

`PartitionWater::tick` advances up to a caller-specified number of tiles in deterministic round-robin name order. It reports successful and failed steps. A skipped tile receives no accumulated simulation time, so a budget below the resident tile count slows simulation.

Call `tick_exchanges` after tile ticks to process a budgeted number of aligned edges. Neighbor discovery is cached until residency changes. Exchanges use round-robin order and report failures. A limited edge budget also slows cross-tile exchange.

This is a local diffusion approximation without momentum, rainfall, erosion or open boundaries. The rate must be calibrated for the chosen grid resolution.

## Streaming benchmark

Run `cargo run --locked --release -p gv-world --example water_stream_benchmark -- --side 8 --resolution 32 --frames 120` to measure a synthetic square of water tiles. The JSON output includes stream activation time, serialized payload bytes, frame-time percentiles, stepped tiles, exchanged edges and volume drift. Three warmup frames precede timing. Frame timings cover CPU tile stepping and edge exchange; rendering and GPU work are excluded. Payload bytes exclude runtime allocations. Results depend on hardware and load.

## Snapshot persistence

Use `PartitionWater::sync_with_store` with a caller-provided `WaterSnapshotStore` to save departing tiles and restore them on re-entry. Store failures leave active simulations intact. Snapshots must match the source tile geometry and ground elevations. The caller owns durable storage, cleanup and asset-version invalidation. Plain `sync` still discards departing state.

`water_snapshot_store::DiskWaterSnapshots` implements the snapshot store using a private, single-writer directory. Configure per-snapshot and total stored-byte limits when constructing it. Saves use a temporary file and rename after syncing the file. The temporary file can require additional disk space. Directory metadata durability after power loss depends on the filesystem. Full stores return an error without evicting snapshots. Remove obsolete snapshots explicitly when changing source assets.

Run `cargo run --locked -p gv-world --example water_persistence` to exercise streaming, simulation, disk save, eviction and restoration in a fresh runtime. The demo uses a temporary directory and removes it on exit.

Use `DiskWaterSnapshots::for_revision` with a source-world revision to isolate saves when source assets change. The revision is supplied by the caller. Disk files include a name-bound checksum for accidental corruption detection. The 12-byte header counts toward both disk limits. Files written before the GVS1 header was introduced are rejected and require migration or removal. The checksum does not authenticate files. Each revision has its own storage limit.

## Legacy migration

Call `DiskWaterSnapshots::migrate_legacy(name, source_asset_bytes)` explicitly for a raw GWF1 file in the store. It checks the source geometry and writes the GVS1 envelope using the normal bounded replacement path. Missing and already-current files return false. Invalid data and limit failures leave the original intact. Confirm the world revision and asset identity before migration and back up important saves. Geometry alone cannot establish the original world identity.

Use `remove(name)` to explicitly discard a backed-up corrupt snapshot. It returns false when the entry is absent.
