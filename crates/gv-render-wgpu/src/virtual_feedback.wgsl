// Include after virtual_texture.wgsl. Record requested pages before sampling.
@group(1) @binding(0) var<storage, read_write> page_feedback: array<atomic<u32>>;

fn record_virtual_page(uv_in: vec2f, mip_in: u32) {
    let uv = clamp(uv_in, vec2f(0.), vec2f(0.99999994));
    let mip = min(mip_in, page_config.x);
    var offset = 0u;
    for (var i = 0u; i < mip; i++) {
        let side = 1u << (page_config.x - i);
        offset += side * side;
    }
    let side = 1u << (page_config.x - mip);
    let xy = min(vec2u(uv * f32(side)), vec2u(side - 1u));
    atomicAdd(&page_feedback[offset + xy.y * side + xy.x], 1u);
}

// Request both levels used by fractional virtual mip sampling.
fn record_virtual_lod(uv: vec2f, lod: f32) {
    let level = clamp(lod, 0., f32(page_config.x));
    let lo = u32(floor(level));
    record_virtual_page(uv, lo);
    if fract(level) > 0. && lo < page_config.x {
        record_virtual_page(uv, lo + 1u);
    }
}

fn record_virtual_grad(uv: vec2f, dx: vec2f, dy: vec2f) {
    record_virtual_lod(uv, virtual_lod_from_grad(dx, dy));
}
