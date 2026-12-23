struct AoParams {
    projection: mat4x4f,
    inverse_projection: mat4x4f,
    settings: vec4f,
    view: mat4x4f,
}
@group(0) @binding(0) var depth: texture_depth_2d;
@group(0) @binding(1) var output: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<uniform> params: AoParams;
@group(0) @binding(3) var surface: texture_2d<f32>;

fn view_position(pixel: vec2i, size: vec2i) -> vec3f {
    let p = clamp(pixel, vec2i(0), size - vec2i(1));
    let z = min(textureLoad(depth, p, 0), 0.999999);
    let uv = (vec2f(p) + 0.5) / vec2f(size);
    let view = params.inverse_projection * vec4f(uv.x * 2. - 1., 1. - uv.y * 2., z, 1.);
    return view.xyz / view.w;
}

fn decode_normal(oct: vec2f) -> vec3f {
    var n = vec3f(oct, 1. - abs(oct.x) - abs(oct.y));
    if n.z < 0. {
        let signs = select(vec2f(-1.), vec2f(1.), n.xy >= vec2f(0.));
        n = vec3f((vec2f(1.) - abs(n.yx)) * signs, n.z);
    }
    return normalize(n);
}

// Integral of cos(theta - normal_angle) * sin(theta), clipped to the
// positive normal hemisphere. The other side of the slice uses -normal_angle.
fn arc_integral(horizon: f32, normal_angle: f32) -> f32 {
    let end = clamp(horizon, 0., min(1.57079633, normal_angle + 1.57079633));
    return max(0., 0.5 * cos(normal_angle) * sin(end) * sin(end)
        + sin(normal_angle) * (end * 0.5 - sin(2. * end) * 0.25));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = vec2i(textureDimensions(depth));
    let p = vec2i(id.xy);
    if any(p >= size) { return; }
    if textureLoad(depth, p, 0) >= 1. {
        textureStore(output, p, vec4f(1.));
        return;
    }
    let pos = view_position(p, size);
    let v = select(normalize(-pos), vec3f(0., 0., 1.), abs(params.projection[3][3]) > 0.5);
    let world_n = decode_normal(textureLoad(surface, p, 0).xy);
    var n = normalize((params.view * vec4f(world_n, 0.)).xyz);
    if dot(n, v) < 0. { n = -n; }
    let radius = params.settings.x;
    let projected = params.projection * vec4f(pos + vec3f(radius, 0., 0.), 1.);
    let center = params.projection * vec4f(pos, 1.);
    let pixel_radius = clamp(abs(projected.x / projected.w - center.x / center.w) * f32(size.x) * 0.5, 1., 96.);
    let dirs = array<vec2f, 4>(vec2f(1.,0.), vec2f(0.7071,0.7071), vec2f(0.,1.), vec2f(-0.7071,0.7071));
    var visible = 0.;
    var unoccluded = 0.;
    for (var d = 0u; d < 4u; d++) {
        let neighbor = p + vec2i(round(dirs[d] * 2.));
        let delta = view_position(neighbor, size) - pos;
        let tangent_raw = delta - v * dot(delta, v);
        if dot(tangent_raw, tangent_raw) < 0.00000001 { continue; }
        let tangent = normalize(tangent_raw);
        let nv = dot(n, v);
        let nt = dot(n, tangent);
        let projected_length = sqrt(nv * nv + nt * nt);
        if projected_length < 0.00001 { continue; }
        let angle = atan2(nt, nv);
        var horizons = vec2f(1.57079633);
        for (var side = 0u; side < 2u; side++) {
            let sign = select(-1., 1., side == 0u);
            let steps = u32(params.settings.w);
            for (var step = 1u; step <= steps; step++) {
                let q = p + vec2i(round(dirs[d] * sign * pixel_radius * f32(step) / f32(steps)));
                if any(q < vec2i(0)) || any(q >= size) || textureLoad(depth, q, 0) >= 1. { continue; }
                let delta_q = view_position(q, size) - pos;
                let distance = length(delta_q);
                let along = dot(delta_q, tangent) * sign;
                if distance <= 0.0001 || distance >= radius || along <= 0. { continue; }
                let theta = atan2(along, dot(delta_q, v));
                let falloff = clamp(distance / radius, 0., 1.);
                let horizon = mix(min(theta + params.settings.z, 1.57079633), 1.57079633, falloff * falloff);
                horizons[side] = min(horizons[side], horizon);
            }
        }
        let full = arc_integral(1.57079633, angle) + arc_integral(1.57079633, -angle);
        let part = arc_integral(horizons.x, angle) + arc_integral(horizons.y, -angle);
        unoccluded += full * projected_length;
        visible += part * projected_length;
    }
    let ratio = select(1., visible / max(unoccluded, 0.00001), unoccluded > 0.00001);
    let ao = clamp(1. - params.settings.y * (1. - ratio), 0., 1.);
    textureStore(output, p, vec4f(ao));
}
