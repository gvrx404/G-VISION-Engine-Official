struct TemporalParams {
    inverse_vp: mat4x4f,
    previous_vp: mat4x4f,
    view: mat4x4f,
    previous_view: mat4x4f,
    settings: vec4f,
    effects: vec4f,
}
@group(0) @binding(0) var current: texture_2d<f32>;
@group(0) @binding(1) var depth: texture_depth_2d;
@group(0) @binding(2) var history: texture_2d<f32>;
@group(0) @binding(3) var output: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<uniform> params: TemporalParams;
@group(0) @binding(5) var motion: texture_2d<f32>;
@group(0) @binding(6) var reflections: texture_2d<f32>;
@group(0) @binding(7) var ao: texture_2d<f32>;

fn current_color(p: vec2i, size: vec2i) -> vec3f {
    let sample = textureLoad(current, p, 0);
    let uv = (vec2f(p) + 0.5) / vec2f(size);
    let horizon = smoothstep(-0.03, 0.55, uv.y);
    let sky = mix(vec3f(0.065, 0.29, 0.64), vec3f(0.89, 1.35, 1.85), horizon);
    var color = mix(sky, sample.rgb, sample.a);
    if params.effects.y > 0. && sample.a > 0. {
        let reflection = textureLoad(reflections, p, 0);
        color = mix(color, reflection.rgb, reflection.a);
    }
    if params.effects.z > 0. && sample.a > 0. {
        color *= textureLoad(ao, p, 0).r;
    }
    return color;
}

fn history_sample(uv: vec2f, size: vec2i) -> vec4f {
    let p = clamp(uv * vec2f(size) - 0.5, vec2f(0.), vec2f(size - vec2i(1)));
    let lo = vec2i(floor(p));
    let hi = min(lo + vec2i(1), size - vec2i(1));
    let f = fract(p);
    let a = mix(textureLoad(history, lo, 0), textureLoad(history, vec2i(hi.x, lo.y), 0), f.x);
    let b = mix(textureLoad(history, vec2i(lo.x, hi.y), 0), textureLoad(history, hi, 0), f.x);
    return mix(a, b, f.y);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = vec2i(textureDimensions(current));
    let p = vec2i(id.xy);
    if any(p >= size) { return; }
    let count = params.effects.x;
    if count >= 8. {
        textureStore(output, p, textureLoad(history, p, 0));
        return;
    }
    let color = current_color(p, size);
    let z = textureLoad(depth, p, 0);
    let velocity = textureLoad(motion, p, 0);
    var view_depth = 0.;
    // Negative W identifies a transparent water sample and stores current view depth.
    if velocity.w < 0. {
        view_depth = -velocity.w;
    } else if z < 1. {
        let uv = (vec2f(p) + 0.5) / vec2f(size);
        let h = params.inverse_vp * vec4f(uv.x * 2. - 1., 1. - uv.y * 2., z, 1.);
        let world = h.xyz / h.w;
        view_depth = min(abs((params.view * vec4f(world, 1.)).z), 65504.);
    }
    // A stationary scene accumulates the eight subpixel samples on the
    // unjittered grid. This also resolves coverage at the sky boundary.
    if count > 0. {
        let old = textureLoad(history, p, 0);
        textureStore(output, p, vec4f(mix(color, old.rgb, count / (count + 1.)), view_depth));
        return;
    }
    var result = color;
    if (z < 1. || velocity.w < 0.) && params.settings.z > 0. {
        let uv = (vec2f(p) + 0.5) / vec2f(size);
        let prev_uv = uv + velocity.xy;
        if velocity.w != 0. && all(prev_uv >= vec2f(0.)) && all(prev_uv <= vec2f(1.)) {
            let old = history_sample(prev_uv, size);
            let expected = velocity.z;
            let tolerance = max(0.02, expected * params.settings.y);
            if old.a > 0. && abs(old.a - expected) <= tolerance {
                var low = color;
                var high = color;
                for (var y = -1; y <= 1; y++) {
                    for (var x = -1; x <= 1; x++) {
                        let c = current_color(clamp(p + vec2i(x, y), vec2i(0), size - vec2i(1)), size);
                        low = min(low, c);
                        high = max(high, c);
                    }
                }
                let weight = select(params.settings.x, min(params.settings.x, 0.35), velocity.w < 0.);
                result = mix(color, clamp(old.rgb, low, high), weight);
            }
        }
    }
    textureStore(output, p, vec4f(result, view_depth));
}
