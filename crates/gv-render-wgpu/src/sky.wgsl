struct SkyParams { inverse_vp: mat4x4f, cycle: vec4f }
@group(0) @binding(0) var<uniform> params: SkyParams;
@group(0) @binding(1) var sky_lut: texture_2d_array<f32>;
@group(0) @binding(2) var sky_sampler: sampler;

struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) ndc: vec2f,
}

@vertex fn vs(@builtin(vertex_index) id: u32) -> Vertex {
    let xy = array(vec2f(-1., -1.), vec2f(3., -1.), vec2f(-1., 3.))[id];
    return Vertex(vec4f(xy, 1., 1.), xy);
}

@fragment fn fs(v: Vertex) -> @location(0) vec4f {
    let near = params.inverse_vp * vec4f(v.ndc, 0., 1.);
    let far = params.inverse_vp * vec4f(v.ndc, 1., 1.);
    let direction = normalize(far.xyz * near.w - near.xyz * far.w);
    let azimuth = atan2(direction.x, direction.z) / 6.28318530718;
    let elevation = acos(clamp(direction.y, -1., 1.)) / 3.14159265359;
    let uv = vec2f(fract(azimuth), elevation);
    let a = textureSampleLevel(sky_lut, sky_sampler, uv, i32(params.cycle.x), 0.).rgb;
    let b = textureSampleLevel(sky_lut, sky_sampler, uv, i32(params.cycle.y), 0.).rgb;
    return vec4f(mix(a, b, params.cycle.z), 1.);
}
