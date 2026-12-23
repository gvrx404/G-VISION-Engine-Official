struct Medium {
    inverse_vp: mat4x4f,
    eye_surface: vec4f,
    scatter_density: vec4f,
    distance: vec4f,
    absorption: vec4f,
    caustics: vec4f,
}
@group(0) @binding(0) var<uniform> medium: Medium;
@group(0) @binding(1) var depth: texture_depth_2d;

struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) ndc: vec2f,
}
@vertex fn vs(@builtin(vertex_index) id: u32) -> Vertex {
    let xy = array(vec2f(-1., -1.), vec2f(3., -1.), vec2f(-1., 3.))[id];
    return Vertex(vec4f(xy, 0., 1.), xy);
}

fn transmission(v: Vertex) -> vec3f {
    let eye = medium.eye_surface.xyz;
    let surface = medium.eye_surface.w;
    if eye.y >= surface { discard; }
    let z = min(textureLoad(depth, vec2i(v.position.xy), 0), 0.99999);
    let h = medium.inverse_vp * vec4f(v.ndc, z, 1.);
    if abs(h.w) < 0.000001 { discard; }
    let delta = h.xyz / h.w - eye;
    let distance = length(delta);
    if distance <= 0.00001 { discard; }
    let ray = delta / distance;
    var water_distance = min(distance, medium.distance.x);
    if ray.y > 0.00001 {
        water_distance = min(water_distance, (surface - eye.y) / ray.y);
    }
    return exp(-medium.absorption.xyz * medium.scatter_density.w * water_distance);
}

@fragment fn transmit(v: Vertex) -> @location(0) vec4f {
    return vec4f(transmission(v), 1.);
}

// Project two animated wave patterns onto the opaque endpoint in world space.
fn caustic_light(v: Vertex) -> vec3f {
    if medium.caustics.x <= 0. { return vec3f(0.); }
    let z = textureLoad(depth, vec2i(v.position.xy), 0);
    if z >= 1. { return vec3f(0.); }
    let h = medium.inverse_vp * vec4f(v.ndc, z, 1.);
    if abs(h.w) < 0.000001 { return vec3f(0.); }
    let point = h.xyz / h.w;
    let depth_below = medium.eye_surface.w - point.y;
    if depth_below <= 0. { return vec3f(0.); }
    let p = point.xz * medium.caustics.y;
    let t = medium.caustics.w * medium.caustics.z;
    let warp = vec2f(sin(p.y * 0.73 + t), cos(p.x * 0.81 - t)) * 0.8;
    let q = p + warp;
    let wave = sin(q.x + q.y * 0.61 + t) + sin(q.y * 1.23 - q.x * 0.48 - t * 0.8);
    let focus = pow(clamp(1. - abs(wave) * 0.85, 0., 1.), 6.);
    let fade = exp(-depth_below * 0.12) * (1. - exp(-depth_below * 2.));
    let view_fade = exp(-length(point - medium.eye_surface.xyz) * medium.scatter_density.w);
    return vec3f(0.55, 0.85, 1.) * focus * fade * view_fade * medium.caustics.x;
}

@fragment fn scatter(v: Vertex) -> @location(0) vec4f {
    let scattered = medium.scatter_density.xyz * (vec3f(1.) - transmission(v));
    return vec4f(scattered + caustic_light(v), 0.);
}
