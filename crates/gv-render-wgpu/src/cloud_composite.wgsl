@group(0) @binding(0) var clouds: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) id: u32) -> @builtin(position) vec4f {
    return vec4f(array(vec2f(-1., -1.), vec2f(3., -1.), vec2f(-1., 3.))[id], 0., 1.);
}
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
    return textureLoad(clouds, vec2i(p.xy), 0);
}