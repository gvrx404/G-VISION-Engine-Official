struct WaterView {
    view_projection: mat4x4<f32>,
    eye: vec4<f32>,
    tint: vec4<f32>,
    previous_vp: mat4x4<f32>,
    previous_view: mat4x4<f32>,
    current_view: mat4x4<f32>,
    jitter: vec4<f32>,
    clip_to_view: mat4x4<f32>,
}
@group(0) @binding(0) var<uniform> view: WaterView;
@group(1) @binding(0) var opaque_scene: texture_2d<f32>;
@group(1) @binding(1) var scene_sampler: sampler;
@group(1) @binding(2) var<uniform> refraction: vec4<f32>;
@group(1) @binding(3) var scene_depth: texture_depth_2d;
@group(1) @binding(4) var<uniform> reflection: vec4<f32>;
struct SkyInputs { inverse_vp: mat4x4f, cycle: vec4f }
@group(1) @binding(5) var sky_lut: texture_2d_array<f32>;
@group(1) @binding(6) var<uniform> sky_inputs: SkyInputs;


struct Surface {
    @builtin(position) clip: vec4<f32>,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) shore_opacity: f32,
    @location(3) previous_position: vec3<f32>,
    @location(4) shore_foam: f32,
}

@vertex
fn vs(@location(0) position: vec3<f32>, @location(1) normal: vec3<f32>, @location(2) shore: vec2<f32>, @location(3) previous_position: vec3<f32>) -> Surface {
    var out: Surface;
    out.clip = view.view_projection * vec4<f32>(position, 1.0);
    out.position = position;
    out.normal = normal;
    out.shore_opacity = shore.x;
    out.shore_foam = shore.y;
    out.previous_position = previous_position;
    return out;
}

fn scene_view_depth(pixel: vec2<i32>, size: vec2<i32>) -> f32 {
    let uv = (vec2<f32>(pixel) + 0.5) / vec2<f32>(size);
    let z = textureLoad(scene_depth, pixel, 0);
    let h = view.clip_to_view * vec4<f32>(uv.x * 2. - 1., 1. - uv.y * 2., z, 1.);
    return abs(h.z / h.w);
}

fn view_depth(p: vec3<f32>) -> f32 {
    return abs((view.current_view * vec4<f32>(p, 1.)).z);
}

fn water_reflection(position: vec3<f32>, normal: vec3<f32>, to_eye: vec3<f32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(scene_depth));
    let n = select(-normal, normal, dot(normal, to_eye) >= 0.);
    let ray = reflect(-to_eye, n);
    let start = position + n * 0.03 + ray * 0.05;
    var previous_t = 0.;
    var previous_gap = -1.;
    for (var i = 1; i <= 48; i++) {
        let fraction = f32(i) / 48.;
        let t = reflection.y * fraction * fraction;
        let point = start + ray * t;
        let clip = view.view_projection * vec4<f32>(point, 1.);
        if clip.w <= 0.0001 { break; }
        let ndc = clip.xyz / clip.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if any(uv <= vec2<f32>(0.)) || any(uv >= vec2<f32>(1.)) || ndc.z < 0. || ndc.z > 1. { break; }
        let pixel = clamp(vec2<i32>(uv * vec2<f32>(size)), vec2<i32>(0), size - vec2<i32>(1));
        if textureLoad(scene_depth, pixel, 0) >= 1. {
            previous_t = t;
            previous_gap = -1.;
            continue;
        }
        let gap = view_depth(point) - scene_view_depth(pixel, size);
        if gap >= 0. && previous_gap < 0. {
            var lo = previous_t;
            var hi = t;
            for (var j = 0; j < 5; j++) {
                let mid = (lo + hi) * 0.5;
                let q = start + ray * mid;
                let c = view.view_projection * vec4<f32>(q, 1.);
                if c.w <= 0.0001 { lo = mid; continue; }
                let v = c.xy / c.w;
                let u = vec2<f32>(v.x * 0.5 + 0.5, 0.5 - v.y * 0.5);
                let px = clamp(vec2<i32>(u * vec2<f32>(size)), vec2<i32>(0), size - vec2<i32>(1));
                if textureLoad(scene_depth, px, 0) < 1. && view_depth(q) >= scene_view_depth(px, size) {
                    hi = mid;
                } else { lo = mid; }
            }
            let hit = start + ray * hi;
            let hc = view.view_projection * vec4<f32>(hit, 1.);
            let hn = hc.xy / hc.w;
            let hu = vec2<f32>(hn.x * 0.5 + 0.5, 0.5 - hn.y * 0.5);
            let hp = clamp(vec2<i32>(hu * vec2<f32>(size)), vec2<i32>(0), size - vec2<i32>(1));
            let hit_gap = view_depth(hit) - scene_view_depth(hp, size);
            if textureLoad(scene_depth, hp, 0) < 1. && hit_gap >= 0. && hit_gap <= reflection.z {
                let edge = min(min(hu.x, hu.y), min(1. - hu.x, 1. - hu.y));
                let fade = smoothstep(0., 0.08, edge) * max(1. - hi / reflection.y, 0.);
                return vec4<f32>(textureLoad(opaque_scene, hp, 0).rgb, fade);
            }
        }
        previous_t = t;
        previous_gap = gap;
    }
    return vec4<f32>(0.);
}

// Approximate the angular footprint of a rough water reflection. The
// panorama has no mip chain, so integrate a small disk in spherical UV space.
fn reflected_sky(uv: vec2f, layer: i32) -> vec3f {
    let spread = vec2f(0.008, 0.016);
    let center = textureSampleLevel(sky_lut, scene_sampler, uv, layer, 0.).rgb;
    let a = textureSampleLevel(sky_lut, scene_sampler, uv + spread * vec2f(0.7, 0.7), layer, 0.).rgb;
    let b = textureSampleLevel(sky_lut, scene_sampler, uv + spread * vec2f(-0.7, 0.7), layer, 0.).rgb;
    let c = textureSampleLevel(sky_lut, scene_sampler, uv + spread * vec2f(0.7, -0.7), layer, 0.).rgb;
    let d = textureSampleLevel(sky_lut, scene_sampler, uv - spread * vec2f(0.7, 0.7), layer, 0.).rgb;
    return (center * 2. + a + b + c + d) / 6.;
}

// Distance through the water along the camera ray, in view-space units.
fn water_thickness(pixel: vec2<i32>, size: vec2<i32>, position: vec3<f32>) -> f32 {
    let z = textureLoad(scene_depth, pixel, 0);
    if z >= 1. { return 100.; }
    let uv = (vec2<f32>(pixel) + 0.5) / vec2<f32>(size);
    let h = view.clip_to_view * vec4<f32>(uv.x * 2. - 1., 1. - uv.y * 2., z, 1.);
    if abs(h.w) < 0.00001 { return 100.; }
    let scene = h.xyz / h.w;
    let surface = (view.current_view * vec4<f32>(position, 1.)).xyz;
    if abs(scene.z) <= abs(surface.z) { return 0.; }
    return clamp(length(scene - surface), 0., 100.);
}

fn water_color(in: Surface) -> vec4<f32> {
    // Analytic wind waves in world space. Suppress frequencies below pixel size.
    let p = in.position.xz;
    let footprint = max(length(dpdx(p)), length(dpdy(p)));
    let fine = 1. - smoothstep(0.025, 0.16, footprint);
    let medium = 1. - smoothstep(0.12, 0.65, footprint);
    let t = reflection.w;
    let d1 = normalize(vec2f(1., 0.35));
    let d2 = normalize(vec2f(-0.4, 1.));
    let d3 = normalize(vec2f(0.8, -0.7));
    let d0 = normalize(vec2f(0.93, 0.36));
    let d4 = normalize(vec2f(-0.25, 0.97));
    let d5 = normalize(vec2f(0.73, -0.68));
    let swell_modulation = 0.82 + 0.18 * sin(dot(p, normalize(vec2f(0.3, 0.95))) * 0.045 + t * 0.23);
    let swell = swell_modulation * (d0 * (0.032 * cos(dot(p, d0) * 0.11 - t * 0.52))
        + d4 * (0.024 * cos(dot(p, d4) * 0.18 + t * 0.37))
        + d5 * (0.015 * cos(dot(p, d5) * 0.14 - t * 0.29)));
    let slope = swell + d1 * (0.13 * cos(dot(p, d1) * 3.2 - t * 2.1)) * medium
        + d2 * (0.085 * cos(dot(p, d2) * 7.1 - t * 3.0)) * fine
        + d3 * (0.045 * cos(dot(p, d3) * 12.3 - t * 4.2)) * fine;
    let n = normalize(in.normal + vec3f(slope.x, 0., slope.y));
    let delta = view.eye.xyz - in.position;
    let v = delta / max(length(delta), 0.00001);
    let facing = clamp(abs(dot(n, v)), 0.0, 1.0);
    let fresnel = 0.02 + 0.98 * pow(1.0 - facing, 5.0);
    var sky = vec3<f32>(0.35, 0.55, 0.75);
    if sky_inputs.cycle.w > 0. {
        let direction = reflect(-v, n);
        let uv = vec2f(fract(atan2(direction.x, direction.z) / 6.28318530718),
            acos(clamp(direction.y, -1., 1.)) / 3.14159265359);
        let a = reflected_sky(uv, i32(sky_inputs.cycle.x));
        var b = a;
        if sky_inputs.cycle.x != sky_inputs.cycle.y { b = reflected_sky(uv, i32(sky_inputs.cycle.y)); }
        sky = mix(a, b, sky_inputs.cycle.z);
    }

    var color = mix(view.tint.rgb, sky, fresnel * clamp(reflection.x, 0., 1.));
    if any(refraction.yzw > vec3<f32>(0.)) {
        let size = vec2<i32>(textureDimensions(opaque_scene));
        let pixel = clamp(vec2<i32>(in.clip.xy), vec2<i32>(0), size - vec2<i32>(1));
        let projected_normal = (view.view_projection * vec4<f32>(n, 0.)).xy;
        let offset = clamp(projected_normal, vec2<f32>(-1.), vec2<f32>(1.)) * refraction.x;
        var uv = clamp((in.clip.xy + vec2<f32>(offset.x, -offset.y)) / vec2<f32>(size),
            0.5 / vec2<f32>(size), 1. - 0.5 / vec2<f32>(size));
        let shifted = clamp(vec2<i32>(uv * vec2<f32>(size)), vec2<i32>(0), size - vec2<i32>(1));
        // Avoid pulling foreground objects into the refracted background.
        if scene_view_depth(shifted, size) < view_depth(in.position) {
            uv = (vec2<f32>(pixel) + 0.5) / vec2<f32>(size);
        }
        let background = textureSampleLevel(opaque_scene, scene_sampler, uv, 0.).rgb;
        let transmission = exp(-refraction.yzw * water_thickness(pixel, size, in.position));
        let scattered = background * transmission + view.tint.rgb * (1. - transmission);
        color = mix(scattered, sky, fresnel * clamp(reflection.x, 0., 1.));
    } else if refraction.x > 0.0 {
        let size = vec2<f32>(textureDimensions(opaque_scene));
        let projected_normal = (view.view_projection * vec4<f32>(n, 0.0)).xy;
        let offset = clamp(projected_normal, vec2<f32>(-1.0), vec2<f32>(1.0)) * refraction.x;
        let uv = clamp((in.clip.xy + vec2<f32>(offset.x, -offset.y)) / size,
            vec2<f32>(0.5) / size, vec2<f32>(1.0) - vec2<f32>(0.5) / size);
        let transmitted = textureSampleLevel(opaque_scene, scene_sampler, uv, 0.0).rgb;
        color = mix(transmitted, color, clamp(0.25 + fresnel, 0.0, 1.0));
    }
    // Skip rays whose maximum blend contribution is below half a percent.
    if reflection.x * fresnel >= 0.005 {
        let reflected = water_reflection(in.position, n, v);
        color = mix(color, reflected.rgb, clamp(reflected.a * reflection.x * fresnel, 0., 1.));
    }
    if sky_inputs.cycle.w > 0. {
        let ray = normalize(in.position - view.eye.xyz);
        let horizon_uv = vec2f(fract(atan2(ray.x, ray.z) / 6.28318530718),
            acos(clamp(ray.y, -1., 1.)) / 3.14159265359);
        let horizon_a = reflected_sky(horizon_uv, i32(sky_inputs.cycle.x));
        var horizon_sky = horizon_a;
        if sky_inputs.cycle.x != sky_inputs.cycle.y {
            horizon_sky = mix(horizon_a, reflected_sky(horizon_uv, i32(sky_inputs.cycle.y)), sky_inputs.cycle.z);
        }
        let aerial = smoothstep(450., 1400., length(delta)) * 0.7;
        color = mix(color, horizon_sky, aerial);
    }
    // Modulate the authored shoreline mask with moving, footprint-filtered foam.
    let foam_pattern = 0.5 + 0.25 * sin(dot(p, d1) * 5.1 - t * 1.4)
        + 0.25 * sin(dot(p, d2) * 8.3 + t * 1.1);
    let foam_detail = mix(0.65, smoothstep(0.25, 0.8, foam_pattern), fine);
    let foam = clamp(in.shore_foam * foam_detail, 0., 1.);
    color = mix(color, vec3<f32>(0.85, 0.93, 0.92), foam);
    return vec4<f32>(color, view.tint.a * in.shore_opacity);
}

@fragment
fn fs(in: Surface) -> @location(0) vec4<f32> {
    return water_color(in);
}

struct WaterOutput {
    @location(0) color: vec4<f32>,
    @location(1) motion: vec4<f32>,
}

@fragment
fn fs_motion(in: Surface) -> WaterOutput {
    if view.tint.a * in.shore_opacity < 0.05 { discard; }
    let color = water_color(in);
    let current = view.view_projection * vec4<f32>(in.position, 1.);
    let previous = view.previous_vp * vec4<f32>(in.previous_position, 1.);
    var motion = vec4<f32>(0.);
    if current.w > 0. && previous.w > 0. {
        let ndc = current.xy / current.w - view.jitter.xy;
        let delta = (previous.xy / previous.w - ndc) * vec2<f32>(0.5, -0.5);
        let previous_depth = abs((view.previous_view * vec4<f32>(in.previous_position, 1.)).z);
        let current_depth = abs((view.current_view * vec4<f32>(in.position, 1.)).z);
        motion = vec4<f32>(delta, min(previous_depth, 65504.), -clamp(current_depth, 0.0001, 65504.));
    }
    return WaterOutput(color, motion);
}
