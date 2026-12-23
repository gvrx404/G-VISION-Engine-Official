fn cascade_sample(world: vec3f, layer: u32) -> f32 {
    let clip = cascade_params.matrices[layer] * vec4f(world, 1.);
    let uv = clip.xy * vec2f(0.5, -0.5) + 0.5;
    if any(uv < vec2f(0.)) || any(uv >= vec2f(1.)) || clip.z < 0. || clip.z > 1. { return 1.; }
    let size = vec2i(textureDimensions(cascade_depth));
    let texel = vec2i(uv * vec2f(size));
    let radius = i32(cascade_params.settings.w);
    var sum = 0.;
    for (var y = -radius; y <= radius; y++) {
        for (var x = -radius; x <= radius; x++) {
            let depth = textureLoad(cascade_depth, clamp(texel + vec2i(x, y), vec2i(0), size - vec2i(1)), i32(layer), 0);
            sum += select(0., 1., clip.z - cascade_params.settings.z <= depth);
        }
    }
    let width = f32(radius * 2 + 1);
    return sum / (width * width);
}

fn shadow_visibility(world: vec3f) -> f32 {
    let depth = -(cascade_params.view * vec4f(world, 1.)).z;
    let count = u32(cascade_params.settings.x);
    if depth <= 0. { return 1.; }
    for (var i = 0u; i < count; i++) {
        if depth <= cascade_params.splits[i] {
            let current = cascade_sample(world, i);
            if i + 1u >= count { return current; }
            var start = 0.;
            if i > 0u { start = cascade_params.splits[i - 1u]; }
            let blend_width = (cascade_params.splits[i] - start) * cascade_params.settings.y;
            if blend_width <= 0. { return current; }
            let blend = clamp((depth - (cascade_params.splits[i] - blend_width)) / blend_width, 0., 1.);
            if blend == 0. { return current; }
            return mix(current, cascade_sample(world, i + 1u), blend);
        }
    }
    return 1.;
}
