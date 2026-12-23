struct ReflectionParams {
    projection: mat4x4f,
    inverse_projection: mat4x4f,
    view: mat4x4f,
    settings: vec4f,
    quality: vec4f,
}
@group(0) @binding(0) var depth: texture_depth_2d;
@group(0) @binding(1) var surface: texture_2d<f32>;
@group(0) @binding(2) var hdr: texture_2d<f32>;
@group(0) @binding(3) var output: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<uniform> params: ReflectionParams;

fn position_at(p: vec2i, size: vec2i) -> vec3f {
    let uv = (vec2f(p) + 0.5) / vec2f(size);
    let z = textureLoad(depth, p, 0);
    let h = params.inverse_projection * vec4f(uv.x * 2. - 1., 1. - uv.y * 2., z, 1.);
    return h.xyz / h.w;
}

fn decode_normal(oct: vec2f) -> vec3f {
    var n = vec3f(oct, 1. - abs(oct.x) - abs(oct.y));
    if n.z < 0. {
        let signs = select(vec2f(-1.), vec2f(1.), n.xy >= vec2f(0.));
        n = vec3f((vec2f(1.) - abs(n.yx)) * signs, n.z);
    }
    return normalize(n);
}

fn project(pos: vec3f) -> vec3f {
    let clip = params.projection * vec4f(pos, 1.);
    let ndc = clip.xyz / clip.w;
    return vec3f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, clip.w);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = vec2i(textureDimensions(depth));
    let p = vec2i(id.xy);
    if any(p >= size) { return; }
    textureStore(output, p, vec4f(0.));
    if textureLoad(depth, p, 0) >= 1. { return; }
    let material = textureLoad(surface, p, 0);
    let roughness = material.z;
    if roughness >= params.settings.w { return; }
    let pos = position_at(p, size);
    let world_n = decode_normal(material.xy);
    let n = normalize((params.view * vec4f(world_n, 0.)).xyz);
    let incident = select(normalize(pos), vec3f(0., 0., -1.), abs(params.projection[3][3]) > 0.5);
    let ray = reflect(incident, n);
    let thickness = params.settings.y;
    let start = pos + n * (thickness * 0.5) + ray * 0.02;
    let start_clip = params.projection * vec4f(start, 1.);
    var end = start + ray * params.settings.x;
    let end_clip = params.projection * vec4f(end, 1.);
    if start_clip.w <= 0.0001 { return; }
    if end_clip.w <= 0.0001 {
        let t = clamp((start_clip.w - 0.0001) / (start_clip.w - end_clip.w), 0., 1.);
        end = mix(start, end, t);
    }
    let a = project(start);
    let b = project(end);
    let pixel_span = length((b.xy - a.xy) * vec2f(size));
    let steps = min(u32(ceil(pixel_span)), u32(params.quality.x));
    if steps < 2u { return; }
    let inv_a = 1. / (params.projection * vec4f(start, 1.)).w;
    let inv_b = 1. / (params.projection * vec4f(end, 1.)).w;
    var previous = 0.;
    for (var i = 1u; i <= steps; i++) {
        let t = f32(i) / f32(steps);
        let uv = mix(a.xy, b.xy, t);
        if any(uv <= vec2f(0.)) || any(uv >= vec2f(1.)) { break; }
        let pixel = min(vec2i(uv * vec2f(size)), size - vec2i(1));
        let ray_pos = mix(start * inv_a, end * inv_b, t) / mix(inv_a, inv_b, t);
        if textureLoad(depth, pixel, 0) < 1. && distance(vec2f(pixel), vec2f(p)) > 2. {
            let gap = position_at(pixel, size).z - ray_pos.z;
            if gap >= 0. {
                var lo = previous;
                var hi = t;
                for (var j = 0u; j < u32(params.quality.y); j++) {
                    let mid = (lo + hi) * 0.5;
                    let mid_uv = mix(a.xy, b.xy, mid);
                    let mid_pixel = clamp(vec2i(mid_uv * vec2f(size)), vec2i(0), size - vec2i(1));
                    let mid_pos = mix(start * inv_a, end * inv_b, mid) / mix(inv_a, inv_b, mid);
                    if textureLoad(depth, mid_pixel, 0) < 1. && position_at(mid_pixel, size).z >= mid_pos.z {
                        hi = mid;
                    } else { lo = mid; }
                }
                let hit = mix(a.xy, b.xy, hi);
                let hp = clamp(vec2i(hit * vec2f(size)), vec2i(0), size - vec2i(1));
                let hit_pos = mix(start * inv_a, end * inv_b, hi) / mix(inv_a, inv_b, hi);
                let hit_normal = normalize((params.view * vec4f(decode_normal(textureLoad(surface, hp, 0).xy), 0.)).xyz);
                let hit_gap = position_at(hp, size).z - hit_pos.z;
                if dot(hit_normal, ray) < -0.05 && hit_gap >= 0. && hit_gap <= thickness {
                    let edge = min(min(hit.x, hit.y), min(1. - hit.x, 1. - hit.y));
                    let fade = smoothstep(0., 0.08, edge) * max(1. - distance(start, hit_pos) / params.settings.x, 0.);
                    let fresnel = mix(0.04, 1., material.w)
                        + (1. - mix(0.04, 1., material.w)) * pow(1. - max(dot(n, -incident), 0.), 5.);
                    let weight = params.settings.z * fade * fresnel
                        * (1. - smoothstep(0., params.settings.w, roughness));
                    textureStore(output, p, vec4f(textureLoad(hdr, hp, 0).rgb, clamp(weight, 0., 1.)));
                    return;
                }
            }
        }
        previous = t;
    }
}
