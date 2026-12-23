struct FogParams {
    inverse_vp: mat4x4f,
    light_vp: mat4x4f,
    eye: vec4f,
    sun_direction: vec4f,
    sun_radiance: vec4f,
    medium: vec4f,
    ambient: vec4f,
    quality: vec4f,
}
@group(0) @binding(0) var<uniform> fog: FogParams;
@group(0) @binding(1) var depth: texture_depth_2d;
@group(0) @binding(2) var shadow: texture_depth_2d;

struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) ndc: vec2f,
}
@vertex fn vs(@builtin(vertex_index) id: u32) -> Vertex {
    let xy = array(vec2f(-1., -1.), vec2f(3., -1.), vec2f(-1., 3.))[id];
    return Vertex(vec4f(xy, 0., 1.), xy);
}

fn visibility(point: vec3f) -> f32 {
    if fog.sun_direction.w < 0.5 { return 1.; }
    let clip = fog.light_vp * vec4f(point, 1.);
    let ndc = clip.xyz / clip.w;
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if any(uv < vec2f(0.)) || any(uv >= vec2f(1.)) || ndc.z < 0. || ndc.z > 1. { return 1.; }
    let size = vec2i(textureDimensions(shadow));
    let pixel = clamp(vec2i(uv * vec2f(size)), vec2i(0), size - vec2i(1));
    return select(0., 1., ndc.z - fog.eye.w <= textureLoad(shadow, pixel, 0));
}

@fragment fn fs(v: Vertex) -> @location(0) vec4f {
    let z = textureLoad(depth, vec2i(v.position.xy), 0);
    if z >= 1. { discard; }
    let h = fog.inverse_vp * vec4f(v.ndc, z, 1.);
    let end = h.xyz / h.w;
    let delta = end - fog.eye.xyz;
    let distance = min(length(delta), fog.medium.w);
    if distance <= 0.0001 { discard; }
    let ray = normalize(delta);
    let mu = clamp(dot(ray, fog.sun_direction.xyz), -1., 1.);
    let g = fog.ambient.w;
    let phase = (1. - g*g) / (12.5663706 * pow(1. + g*g - 2.*g*mu, 1.5));
    let light = fog.ambient.xyz + fog.sun_radiance.xyz * phase;
    let steps = u32(fog.quality.x);
    let step = distance / f32(steps);
    var transmission = 1.;
    var scatter = vec3f(0.);
    for (var i = 0u; i < steps; i++) {
        let point = fog.eye.xyz + ray * ((f32(i) + 0.5) * step);
        let density = fog.medium.x * exp(clamp(-(point.y - fog.medium.y) * fog.medium.z, -30., 10.));
        let segment = exp(-density * step);
        let illumination = fog.ambient.xyz + (light - fog.ambient.xyz) * visibility(point);
        scatter += transmission * (1. - segment) * illumination;
        transmission *= segment;
    }
    return vec4f(scatter, 1. - transmission);
}
