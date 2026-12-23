# Light clusters

The CPU reference assigns point-light spheres to screen tiles and logarithmic depth slices. It produces a compact offset table and ordered light indices for a clustered forward renderer.

## Coordinates

The view matrix must be rigid and use a right-handed camera looking along negative Z. Supply matching projection, viewport dimensions and positive near and far distances. Tile rows start at the top of the viewport. Depth slices use logarithmic spacing. A sphere crossing the near plane conservatively covers the full viewport.

Cluster index is `(z * tiles_y + y) * tiles_x + x`. Its lights occupy `light_indices[offsets[index]..offsets[index + 1]]`. Indices refer to the input light list.

## Forward rendering

Call `ForwardRenderer::set_clustered_lights` with a viewport-matched configuration and a list of point lights. The renderer uploads light records once and rebuilds the CPU grid when the view or projection changes. Mesh shading reads the grid from GPU buffers. Resizing updates the grid dimensions. The existing single point and spot lights remain available.

## Limits

Assignment uses the projected sphere bounding box and may include extra lights. Configurations above one million clusters or the supplied link budget return an error. Invalid light radii and non-rigid views are rejected. Clustered lighting currently applies to mesh shading. Box shading and spot-light clustering remain separate. The grid is rebuilt on the CPU for moving cameras.

## Verification

Run `cargo test --locked -p gv-render` and `cargo run --locked --release -q -p gv-render --example light_clusters`. The tests check conservative coverage, ordering and capacity handling. Measurements are in [Engine benchmarks](ENGINE_BENCHMARKS.md).

Run `cargo test --locked -p gv-render-wgpu --lib indexed_mesh_materials_render_and_update -- --ignored` for GPU readback verification against the single-light path. Run `cargo run --locked --release -q -p gv-render-wgpu --example clustered_forward` for the moving-camera benchmark.
