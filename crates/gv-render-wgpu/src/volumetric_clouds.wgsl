struct CloudParams {
    inverse_vp: mat4x4f,
    eye: vec4f,
    sun: vec4f,
    radiance: vec4f,
    layer: vec4f,
    weather: vec4f,
    wind: vec4f,
    previous_vp: mat4x4f,
    advection: vec4f,
    quality: vec4f,
}
@group(0) @binding(0) var<uniform> cloud: CloudParams;
@group(0) @binding(1) var depth: texture_depth_2d;
@group(0) @binding(2) var history: texture_2d<f32>;
@group(0) @binding(3) var history_sampler: sampler;
struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) ndc: vec2f,
}
@vertex fn vs(@builtin(vertex_index) id: u32) -> Vertex {
    let xy = array(vec2f(-1., -1.), vec2f(3., -1.), vec2f(-1., 3.))[id];
    return Vertex(vec4f(xy, 0., 1.), xy);
}
fn hash(p: vec3f) -> f32 {
    let q = fract(p * vec3f(0.1031, 0.1030, 0.0973));
    let r = q + vec3f(dot(q, q.yxz + vec3f(33.33)));
    return fract((r.x + r.y) * r.z);
}
fn noise(p: vec3f) -> f32 {
    let cell = floor(p);
    let f0 = fract(p);
    let f = f0*f0*(3.-2.*f0);
    let a = mix(hash(cell), hash(cell+vec3f(1.,0.,0.)), f.x);
    let b = mix(hash(cell+vec3f(0.,1.,0.)), hash(cell+vec3f(1.,1.,0.)), f.x);
    let c = mix(hash(cell+vec3f(0.,0.,1.)), hash(cell+vec3f(1.,0.,1.)), f.x);
    let d = mix(hash(cell+vec3f(0.,1.,1.)), hash(cell+vec3f(1.,1.,1.)), f.x);
    return mix(mix(a,b,f.y), mix(c,d,f.y), f.z);
}
fn density(point: vec3f, detail: bool) -> f32 {
    let h = (point.y - cloud.layer.x) / cloud.layer.y;
    if h <= 0. || h >= 1. { return 0.; }
    let p = (point - cloud.advection.xyz) * cloud.layer.z + vec3f(cloud.wind.w);
    // Broad columns set the cloud tops. Smaller scales erode their edges.
    let column = noise(vec3f(p.x * 0.55, 2.7, p.z * 0.55));
    let top = mix(0.62, 1., column);
    let shape = smoothstep(0., 0.13, h) * (1. - smoothstep(top * 0.63, top, h));
    let threshold = 1. - cloud.weather.x;
    // Sun rays need only the broad density field.
    if !detail {
        let base = noise(p) * 0.65 + noise(p * 2.03 + vec3f(11.)) * 0.35;
        return smoothstep(threshold + 0.045, (threshold + 0.145), base) * shape * cloud.layer.w;
    }
    let warp = noise(p * 0.73 + vec3f(8.1, 3.2, 1.7)) - 0.5;
    let q = p + vec3f(warp, -warp * 0.35, warp * 0.7) * 0.65;
    let base = noise(q) * 0.55 + noise(q * 2.03 + vec3f(11.)) * 0.28
        + noise(q * 4.07 + vec3f(23.)) * 0.17;
    let erosion = noise(q * 8.13 + vec3f(37.)) * 0.7 + noise(q * 16.21 + vec3f(53.)) * 0.3;
    let eroded = base - (1. - erosion) * 0.09;
    let body = smoothstep(threshold, (threshold + 0.10), eroded);
    return body * shape * cloud.layer.w;
}
// Thin ice clouds sit above the cumulus layer. The color is premultiplied.
fn cirrus(ray: vec3f) -> vec4f {
    if cloud.advection.w <= 0. || ray.y <= 0.0001 { return vec4f(0.); }
    let height = cloud.layer.x + cloud.layer.y * 2.8;
    let distance = (height - cloud.eye.y) / ray.y;
    if distance <= 0. || distance >= cloud.weather.z { return vec4f(0.); }
    let point = cloud.eye.xyz + ray * distance - cloud.advection.xyz * 1.4;
    let p = point.xz * cloud.layer.z * 0.34;
    let along = dot(p, vec2f(0.94, 0.34));
    let across = dot(p, vec2f(-0.34, 0.94));
    let bend = noise(vec3f(along * 0.4, across * 0.4, cloud.wind.w + 9.));
    let q = vec3f(along * 0.36, across * 2.1 + bend * 1.8, cloud.wind.w + 17.);
    let wisps = noise(q) * 0.58 + noise(q * 2.07 + vec3f(7.)) * 0.27
        + noise(q * 4.13 + vec3f(19.)) * 0.15;
    let horizon = 1. - smoothstep(cloud.weather.z * 0.65, cloud.weather.z, distance);
    let alpha = smoothstep(0.52, 0.78, wisps) * cloud.advection.w * horizon * 0.45;
    let light = vec3f(0.32, 0.39, 0.50) + cloud.radiance.xyz * 0.22;
    return vec4f(light * alpha, alpha);
}

@fragment fn fs(v: Vertex) -> @location(0) vec4f {
    if textureLoad(depth, vec2i(v.position.xy), 0) < 1. { discard; }
    let far = cloud.inverse_vp * vec4f(v.ndc, 1., 1.);
    let ray = normalize(far.xyz / far.w - cloud.eye.xyz);
    let ice = cirrus(ray);
    if abs(ray.y) < 0.0001 { return ice; }
    let a = (cloud.layer.x - cloud.eye.y) / ray.y;
    let b = (cloud.layer.x + cloud.layer.y - cloud.eye.y) / ray.y;
    let start = max(min(a,b), 0.);
    let finish = min(max(a,b), cloud.weather.z);
    if finish <= start { return ice; }
    // Keep samples close enough to resolve the cloud noise, even at low angles.
    let steps = u32(clamp(ceil((finish - start) * cloud.layer.z / 0.07), cloud.quality.x, cloud.quality.y));
    let step = (finish - start) / f32(steps);
    // Stable interleaved gradient noise breaks up visible ray-march bands.
    let pixel = floor(v.position.xy);
    let jitter = fract(52.9829189 * fract(dot(pixel, vec2f(0.06711056, 0.00583715))));
    let sample_offset = 0.25 + 0.5 * jitter;
    let mu = clamp(dot(ray, cloud.sun.xyz), -1., 1.);
    let g = 0.65;
    let forward = (1.-g*g) / (12.5663706 * pow(1.+g*g-2.*g*mu, 1.5));
    let phase = mix(0.0795775, forward, 0.75);
    var transmission = 1.;
    var scatter = vec3f(0.);
    var weighted_distance = 0.;
    for (var i = 0u; i < steps; i++) {
        let distance = start + (f32(i) + sample_offset) * step;
        let p = cloud.eye.xyz + ray * distance;
        let d = density(p, true);
        if d > 0. {
            let segment = exp(-d * step);
            let light_step = cloud.layer.y * (0.54 / cloud.quality.z);
            var optical_depth = 0.;
            for (var j = 0u; j < u32(cloud.quality.z); j++) {
                let distance = (f32(j) + 0.5) * light_step;
                optical_depth += density(p + cloud.sun.xyz * distance, false) * light_step;
            }
            let shade = exp(-optical_depth);
            let powder = 1. - exp(-d * cloud.layer.y * 0.12);
            let ambient = vec3f(0.16, 0.20, 0.27);
            let multiple_scatter = (0.08 + 0.12 * powder) * exp(-optical_depth * 0.35);
            let light = ambient + cloud.radiance.xyz * (phase * shade * (1. + 0.35 * powder) + multiple_scatter);
            let weight = transmission * (1. - segment);
            weighted_distance += weight * distance;
            scatter += weight * light;
            transmission *= segment;
            if transmission < 0.01 { break; }
        }
    }
    let ice_weight = transmission * ice.a;
    let ice_distance = (cloud.layer.x + cloud.layer.y * 2.8 - cloud.eye.y) / ray.y;
    weighted_distance += ice_weight * max(ice_distance, 0.);
    let current = vec4f(scatter + transmission * ice.rgb, 1. - transmission * (1. - ice.a));
    if cloud.weather.w > 0. && current.a > 0.001 {
        // Reproject the visible cloud contribution, including its wind displacement.
        let cloud_distance = weighted_distance / current.a;
        let midpoint = cloud.eye.xyz + ray * cloud_distance - cloud.wind.xyz;
        let clip = cloud.previous_vp * vec4f(midpoint, 1.);
        if clip.w > 0. {
            let uv = vec2f(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
            if all(uv >= vec2f(0.)) && all(uv <= vec2f(1.)) {
                let old = textureSampleLevel(history, history_sampler, uv, 0.);
                let bounded = clamp(old, max(current - vec4f(0.1), vec4f(0.)), current + vec4f(0.1));
                return mix(current, bounded, cloud.weather.w);
            }
        }
    }
    return current;
}
