@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var<uniform> exposure: vec4f;
@group(0) @binding(2) var<storage, read> adapted_exposure: vec4f;
@group(0) @binding(3) var bloom: texture_2d<f32>;
@group(0) @binding(4) var bloom_sampler: sampler;
struct GradeParams {
    slope: vec4f,
    offset: vec4f,
    power: vec4f,
    settings: vec4f,
}
@group(0) @binding(5) var<uniform> grade: GradeParams;
@group(0) @binding(6) var ambient_occlusion: texture_2d<f32>;
struct ReflectionParams {
    projection: mat4x4f,
    inverse_projection: mat4x4f,
    view: mat4x4f,
    settings: vec4f,
}
@group(0) @binding(7) var reflections: texture_2d<f32>;
@group(0) @binding(8) var<uniform> reflection_params: ReflectionParams;
struct TemporalParams {
    inverse_vp: mat4x4f,
    previous_vp: mat4x4f,
    view: mat4x4f,
    previous_view: mat4x4f,
    settings: vec4f,
    effects: vec4f,
}
@group(0) @binding(9) var temporal: texture_2d<f32>;
@group(0) @binding(10) var<uniform> temporal_params: TemporalParams;

@vertex fn vs(@builtin(vertex_index) id:u32) -> @builtin(position) vec4f {
    return vec4f(array(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3))[id],0.,1.);
}

@fragment fn fs(@builtin(position) p:vec4f) -> @location(0) vec4f {
    let sample_color = textureLoad(hdr,vec2i(p.xy),0);
    let uv=p.xy/vec2f(textureDimensions(hdr));
    let horizon=smoothstep(-0.03,0.55,uv.y);
    let sky=mix(vec3f(0.065,0.29,0.64),vec3f(0.89,1.35,1.85),horizon);
    var hdr_color = mix(sky, sample_color.rgb, sample_color.a);
    if temporal_params.settings.w > 0. {
        hdr_color = textureLoad(temporal, vec2i(p.xy), 0).rgb;
    } else {
        if reflection_params.settings.z > 0. && sample_color.a > 0. {
            let reflection = textureLoad(reflections, vec2i(p.xy), 0);
            hdr_color = mix(hdr_color, reflection.rgb, reflection.a);
        }
        if exposure.w > 0. && sample_color.a > 0. {
            hdr_color *= textureLoad(ambient_occlusion, vec2i(p.xy), 0).r;
        }
    }
    if exposure.z > 0. {
        hdr_color += textureSampleLevel(bloom, bloom_sampler, uv, 0.).rgb * exposure.z;
    }
    var x = hdr_color * exp2(exposure.x) * adapted_exposure.x;
    if grade.settings.y > 0. {
        x = min(pow(clamp(x * grade.slope.xyz + grade.offset.xyz, vec3f(0.), vec3f(65504.)), grade.power.xyz), vec3f(65504.));
        let luminance = dot(x, vec3f(0.2126, 0.7152, 0.0722));
        x = max(mix(vec3f(luminance), x, grade.settings.x), vec3f(0.));
    }
    var mapped = clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14),vec3f(0),vec3f(1));
    if exposure.y == 1. { mapped = x / (vec3f(1.) + x); }
    if exposure.y == 2. { mapped = clamp(x, vec3f(0.), vec3f(1.)); }
    if !RETICLE { return vec4f(mapped,1.); }
    let d = abs(p.xy - vec2f(textureDimensions(hdr)) * 0.5);
    let a = max(d.x,d.y);
    let b = min(d.x,d.y);
    let line = b <= 1. && a >= 3. && a <= 9.;
    let border = b <= 2. && a >= 2. && a <= 10.;
    let color = select(mapped,select(vec3f(0.01),vec3f(1.),line),border);
    return vec4f(color,1.);
}
const RETICLE = false;
