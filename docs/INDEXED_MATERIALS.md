# Indexed materials

The forward renderer supports a shared material record buffer and color texture array. Optional PBR arrays provide metallic-roughness, normal, emissive and occlusion inputs.

## Usage

Create a `MaterialTable` with a record capacity, texture dimensions and layer count. Call `enable_pbr_maps` before uploading records to allocate the optional arrays. Upload color layers and PBR layers, then call `set_indexed_materials` on a renderer with no uploaded mesh batch. Use `upload_indexed_mesh_draws` to associate each index range with a record ID.

`estimated_gpu_storage_bytes` reports record-buffer bytes and the payload estimate for every allocated mipmapped array. Driver metadata, row alignment and implementation-specific padding are excluded.

Each record uses `texture_layer` for all arrays. Construct records with `GpuMaterial::new` and select optional maps with `with_map_enabled` or `set_map_enabled`; `map_enabled` reads back a flag. The packed record remains 48 bytes and keeps its shader ABI. A missing flag keeps the existing per-draw input. Metallic-roughness, emissive and occlusion maps multiply the corresponding per-draw inputs. The indexed normal map replaces the per-draw normal map. Vertex map factors control normal strength and occlusion strength.

Use `upload_indexed_layer` and `upload_indexed_map` for updates after attaching the table. These methods generate mipmaps. For uploads before attaching, use `MaterialMipGenerator` with `generate_mips` or `generate_pbr_mips`. Initialize every layer enabled by a record before rendering.

## Limits

All arrays share dimensions and layer indices. Color and emissive use sRGB storage. Other maps use linear RGBA8 storage. The shared sampler uses linear filtering and clamp addressing. The optional PBR path allocates four additional arrays and samples them in the fragment shader. Individual texture sizes, sampler settings and arbitrary descriptor indexing are outside this implementation.

## Verification

Run `cargo test --locked -p gv-render-wgpu --lib indexed_mesh_materials_render_and_update -- --ignored` on a GPU machine. The test checks rendered color, factor and map changes through readback.

Run `cargo run --locked --release -q -p gv-render-wgpu --example indexed_forward`. Set `GV_INDEXED_PBR=1` in the environment to exercise the additional maps; the JSON output includes the estimated material GPU payload bytes. Measurements and scope are recorded in [Engine benchmarks](ENGINE_BENCHMARKS.md).
