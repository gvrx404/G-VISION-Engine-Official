# Local shadow atlas

The CPU atlas allocator reserves power-of-two square tiles for spot lights and six tiles for point lights. Existing allocations stay fixed while the light ID, kind and tile size remain unchanged.

## Usage

Create a `ShadowAtlas` with the atlas size, minimum tile size and guard width in pixels. Pass the complete active light request list to `reconcile`. The returned changes identify lights whose tiles were allocated or released. Query `tiles` for the face rectangles and `interior` for the render viewport excluding the guard.

Allocation is transactional. Invalid requests, duplicate IDs and insufficient space leave the previous atlas unchanged. New requests are placed largest first, with light ID breaking ties.

## Limits

Tile size includes the guard. The allocator preserves existing placement and can run out of contiguous space despite unused pixels.

`point_shadow_matrices` returns projections in `PointFace::ALL` order. Use `PointFace::from_direction` with the direction from the light to the receiver to choose a face. `spot_shadow_matrix` accepts the outer half-angle in radians. Both functions use right-handed, zero-to-one depth projections.

The wgpu `LocalShadowAtlas` owns the depth texture. `begin_tile` clears the selected tile and restricts subsequent drawing to its interior. `LOCAL_SHADOW_SAMPLING` provides a WGSL depth comparison filter with a radius capped at three pixels and taps clamped to the interior.

The forward renderer supports one shadowed spot light through `set_spot_shadows`. Pass `Some(SpotShadowConfig::default())` to enable it alongside `set_spot_light`. Boxes and meshes cast and receive shadows. The tile is 256 pixels including a two-pixel guard. Depth bias, normal bias and filter radius are configurable.

The renderer caches the tile until the light, geometry, material shadow inputs or shadow settings change.

For clustered point lights, call `set_point_shadows` with a `PointShadowConfig` and indices into the current light list. Up to eight selected lights use six tiles each. Atlas allocation fails without changing the active selection when the requested tiles do not fit. The default atlas is 1024 pixels with 128-pixel tiles.

Use `update_clustered_lights` to update a list of the same length without reallocating its atlas. Position and radius changes refresh the affected light's six faces. Radiance changes preserve the tiles. Changing geometry or shadow material inputs refreshes all selected lights. Passing `None` and an empty index list disables point shadows.

Point-shadow filter taps crossing a cube edge are reprojected into the adjacent face. Run `cargo run --locked --release -q -p gv-render-wgpu --example point_shadow_seams` to verify filtering on both sides of a synthetic face boundary through GPU readback.

## Verification

Run `cargo test --locked -p gv-render shadow_atlas` and `cargo run --locked --release -q -p gv-render --example shadow_atlas`. The tests cover stable placement, non-overlap, guard rectangles, reuse and transactional failure.

Run `cargo run --locked --release -q -p gv-render-wgpu --example local_shadow_atlas` to verify isolated clears and filtered visibility through GPU readback.

The ignored GPU test `indexed_mesh_materials_render_and_update` checks box and mesh receivers, cached output, light movement, caster removal, shader reload, all six point faces, incremental updates and resize.
