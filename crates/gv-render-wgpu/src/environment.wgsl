struct EnvironmentParams {
    sh: array<vec4f, 9>,
    settings: vec4f,
}
@group(1) @binding(11) var environment_cube: texture_cube<f32>;
@group(1) @binding(12) var environment_sampler: sampler;
@group(1) @binding(13) var<storage, read> environment_brdf: array<vec2f>;
@group(1) @binding(14) var<uniform> environment_params: EnvironmentParams;

fn environment_dfg(no_v: f32, roughness: f32) -> vec2f {
    let size = u32(environment_params.settings.z);
    let p = clamp(vec2f(no_v, roughness) * f32(size) - 0.5, vec2f(0.), vec2f(f32(size - 1u)));
    let lo = vec2u(floor(p));
    let hi = min(lo + vec2u(1u), vec2u(size - 1u));
    let t = fract(p);
    let a = mix(environment_brdf[lo.y * size + lo.x], environment_brdf[lo.y * size + hi.x], t.x);
    let b = mix(environment_brdf[hi.y * size + lo.x], environment_brdf[hi.y * size + hi.x], t.x);
    return mix(a, b, t.y);
}

fn environment_diffuse(n: vec3f) -> vec3f {
    let x = n.x;
    let y = n.y;
    let z = n.z;
    let b = array<f32, 9>(0.282095, 0.488603*y, 0.488603*z, 0.488603*x, 1.092548*x*y,
        1.092548*y*z, 0.315392*(3.*z*z-1.), 1.092548*x*z, 0.546274*(x*x-y*y));
    var result = vec3f(0.);
    for (var i = 0u; i < 9u; i++) { result += environment_params.sh[i].xyz * b[i]; }
    return max(result, vec3f(0.));
}

fn environment_lighting(n: vec3f, v: vec3f, base: vec3f, metallic: f32, roughness: f32) -> vec3f {
    let nv = max(dot(n, v), 0.0001);
    let f0 = mix(vec3f(0.04), base, metallic);
    let dfg = environment_dfg(nv, roughness);
    let single = f0 * dfg.x + vec3f(dfg.y);
    let lost = clamp(1. - dfg.x - dfg.y, 0., 1.);
    let average_fresnel = f0 + (vec3f(1.) - f0) / 21.;
    let multiple = single * average_fresnel / max(vec3f(1.) - lost * average_fresnel, vec3f(0.001));
    let diffuse_weight = max(vec3f(1.) - single - multiple * lost, vec3f(0.)) * (1. - metallic);
    let irradiance = environment_diffuse(n);
    let reflection = reflect(-v, n);
    let prefiltered = textureSampleLevel(environment_cube, environment_sampler, reflection,
        roughness * environment_params.settings.y).rgb;
    return (irradiance * (base * diffuse_weight + multiple * lost) + prefiltered * single)
        * environment_params.settings.x;
}

struct LocalProbe {
    sh: array<vec4f, 9>,
    minimum: vec4f,
    maximum: vec4f,
    capture: vec4f,
}
struct LocalProbes {
    probes: array<LocalProbe, 4>,
    settings: vec4f,
}
@group(1) @binding(15) var local_cubes: texture_cube_array<f32>;
@group(1) @binding(16) var<uniform> local_probes: LocalProbes;

fn probe_weight(p: LocalProbe, world: vec3f) -> f32 {
    if any(world < p.minimum.xyz) || any(world > p.maximum.xyz) { return 0.; }
    if p.minimum.w == 0. { return 1.; }
    let d = min(world - p.minimum.xyz, p.maximum.xyz - world);
    let t = clamp(min(d.x, min(d.y, d.z)) / p.minimum.w, 0., 1.);
    return t*t*(3.-2.*t);
}

fn probe_direction(p: LocalProbe, world: vec3f, ray: vec3f) -> vec3f {
    var distance = 1e30;
    for (var axis = 0u; axis < 3u; axis++) {
        if abs(ray[axis]) > 0.000001 {
            let boundary = select(p.minimum[axis], p.maximum[axis], ray[axis] > 0.);
            distance = min(distance, (boundary - world[axis]) / ray[axis]);
        }
    }
    let corrected = world + ray * distance - p.capture.xyz;
    return corrected / max(length(corrected), 0.000001);
}

fn probe_diffuse(n: vec3f, sh: array<vec4f, 9>) -> vec3f {
    let x = n.x; let y = n.y; let z = n.z;
    let b = array<f32, 9>(0.282095, 0.488603*y, 0.488603*z, 0.488603*x, 1.092548*x*y,
        1.092548*y*z, 0.315392*(3.*z*z-1.), 1.092548*x*z, 0.546274*(x*x-y*y));
    var result = vec3f(0.);
    for (var i = 0u; i < 9u; i++) { result += sh[i].xyz * b[i]; }
    return max(result, vec3f(0.));
}

// RGB is the weighted local radiance, alpha is the coverage of the local volumes.
fn local_probe_lighting(world: vec3f, n: vec3f, v: vec3f, base: vec3f, metallic: f32, roughness: f32) -> vec4f {
    let nv = max(dot(n, v), 0.0001);
    let f0 = mix(vec3f(0.04), base, metallic);
    let dfg = environment_dfg(nv, roughness);
    let single = f0 * dfg.x + vec3f(dfg.y);
    let lost = clamp(1. - dfg.x - dfg.y, 0., 1.);
    let average_fresnel = f0 + (vec3f(1.) - f0) / 21.;
    let multiple = single * average_fresnel / max(vec3f(1.) - lost * average_fresnel, vec3f(0.001));
    let diffuse_weight = max(vec3f(1.) - single - multiple * lost, vec3f(0.)) * (1. - metallic);
    let ray = reflect(-v, n);
    var result = vec3f(0.);
    var total = 0.;
    for (var i = 0u; i < u32(local_probes.settings.x); i++) {
        let p = local_probes.probes[i];
        let weight = probe_weight(p, world);
        if weight > 0. {
            let direction = probe_direction(p, world, ray);
            let specular = textureSampleLevel(local_cubes, environment_sampler, direction, i32(i),
                roughness * local_probes.settings.y).rgb;
            let diffuse = probe_diffuse(n, p.sh);
            result += (diffuse * (base * diffuse_weight + multiple * lost) + specular * single) * p.maximum.w * weight;
            total += weight;
        }
    }
    return vec4f(result / max(1., total), min(1., total));
}
