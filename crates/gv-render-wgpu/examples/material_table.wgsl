struct Material {
    base: vec4<f32>,
    factors: vec4<f32>,
    layer: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}
@group(0) @binding(0) var<storage, read> materials: array<Material>;
@group(0) @binding(1) var colors: texture_2d_array<f32>;
@group(0) @binding(2) var color_sampler: sampler;
struct Vertex {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) material: u32,
}
@vertex fn vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Vertex {
    let corners = array<vec2<f32>, 6>(
        vec2(0., 0.), vec2(1., 0.), vec2(0., 1.),
        vec2(0., 1.), vec2(1., 0.), vec2(1., 1.));
    let uv = corners[vertex];
    var out: Vertex;
    out.position = vec4(uv.x + f32(instance) - 1., uv.y * 2. - 1., 0., 1.);
    out.uv = uv;
    out.material = instance;
    return out;
}
@fragment fn fs(in: Vertex) -> @location(0) vec4<f32> {
    let m = materials[in.material];
    return textureSampleLevel(colors, color_sampler, in.uv, i32(m.layer), 1.) * m.base;
}
