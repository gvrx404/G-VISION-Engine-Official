@group(0) @binding(0) var physical_pages: texture_2d_array<f32>;
@group(0) @binding(1) var page_sampler: sampler;
@group(0) @binding(2) var<storage, read> page_table: array<vec4u>;
@group(0) @binding(3) var<uniform> page_config: vec4u;

// UV is normalized over the virtual texture. Mip zero is the finest level.
fn sample_virtual_page(uv_in: vec2f, mip_in: u32) -> vec4f {
    let uv = clamp(uv_in, vec2f(0.), vec2f(0.99999994));
    let mip = min(mip_in, page_config.x);
    var offset = 0u;
    for (var i = 0u; i < mip; i++) {
        let side = 1u << (page_config.x - i);
        offset += side * side;
    }
    let side = 1u << (page_config.x - mip);
    let xy = min(vec2u(uv * f32(side)), vec2u(side - 1u));
    let mapping = page_table[offset + xy.y * side + xy.x];
    let resident_side = 1u << (page_config.x - mapping.y);
    let local = uv * f32(resident_side) - vec2f(mapping.zw);
    let physical_uv = (local * f32(page_config.y) + f32(page_config.z))
        / f32(page_config.y + 2u * page_config.z);
    return textureSampleLevel(physical_pages, page_sampler, physical_uv, i32(mapping.x), 0.);
}

// Blend adjacent virtual mip levels. Each level independently resolves its
// resident ancestor, so missing pages remain sampleable during streaming.
fn sample_virtual_lod(uv: vec2f, lod: f32) -> vec4f {
    let level = clamp(lod, 0., f32(page_config.x));
    let lo = u32(floor(level));
    let hi = min(lo + 1u, page_config.x);
    return mix(sample_virtual_page(uv, lo), sample_virtual_page(uv, hi), fract(level));
}

// Gradients are supplied by the caller in normalized virtual UV coordinates.
// This also permits explicit gradients in compute shaders.
fn virtual_lod_from_grad(dx: vec2f, dy: vec2f) -> f32 {
    let virtual_size = f32(page_config.y) * exp2(f32(page_config.x));
    let footprint = max(length(dx), length(dy)) * virtual_size;
    return clamp(log2(max(footprint, 1.)), 0., f32(page_config.x));
}

fn sample_virtual_grad(uv: vec2f, dx: vec2f, dy: vec2f) -> vec4f {
    return sample_virtual_lod(uv, virtual_lod_from_grad(dx, dy));
}
