@group(0) @binding(0) var<uniform> camera: mat4x4<f32>;
@group(0) @binding(1) var foliage: texture_2d<f32>;
@group(0) @binding(2) var foliage_sampler: sampler;
struct FoliageParams { cutoff: vec4<f32>, wind: vec4<f32>, previous_wind: vec4<f32>, distance_fade: vec4<f32> }
@group(0) @binding(3) var<uniform> params: FoliageParams;
struct History { vp: mat4x4<f32>, view: mat4x4<f32> }
@group(0) @binding(4) var<uniform> history: History;
@group(0) @binding(5) var foliage_normal_map: texture_2d<f32>;
@group(0) @binding(6) var foliage_orm_map: texture_2d<f32>;
struct FoliageScene {
    vp: mat4x4<f32>, eye: vec4<f32>, right: vec4<f32>, up: vec4<f32>, projection: vec4<f32>,
    sun_vp: mat4x4<f32>, sun_direction: vec4<f32>, sun_radiance: vec4<f32>,
    point_position_radius: vec4<f32>, point_radiance: vec4<f32>,
    spot_position_range: vec4<f32>, spot_direction_inner: vec4<f32>, spot_radiance_outer: vec4<f32>,
    previous_vp: mat4x4<f32>, previous_view: mat4x4<f32>, atmosphere: vec4<f32>,
}
@group(1) @binding(0) var foliage_sun_depth: texture_depth_2d;
@group(1) @binding(1) var<uniform> foliage_scene: FoliageScene;
struct FoliageSpotShadowParams { matrix: mat4x4<f32>, rect: vec4<u32>, settings: vec4<f32> }
@group(1) @binding(7) var foliage_spot_depth: texture_depth_2d;
@group(1) @binding(8) var<uniform> foliage_spot_params: FoliageSpotShadowParams;
struct Surface { world: vec3<f32>, normal: vec3<f32> }
struct ClusterParams { view: mat4x4f, dimensions: vec4<u32>, depth: vec4f }
struct ClusterPoint { position_radius: vec4f, radiance: vec4f }
@group(1) @binding(17) var<uniform> cluster_params: ClusterParams;
@group(1) @binding(2) var<storage, read> cluster_lights: array<ClusterPoint>;
@group(1) @binding(3) var<storage, read> cluster_offsets: array<u32>;
@group(1) @binding(4) var<storage, read> cluster_indices: array<u32>;
struct Output {
    @builtin(position) clip: vec4<f32>, @location(0) color: vec4<f32>, @location(1) uv: vec2<f32>,
    @location(2) current_clip: vec4<f32>, @location(3) previous_clip: vec4<f32>, @location(4) previous_depth: f32,
    @location(5) @interpolate(flat) history_valid: f32,
    @location(6) normal: vec3<f32>,
    @location(7) world: vec3<f32>,
}
fn rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return v + 2. * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}
fn wind_gust(placement: vec4<f32>, wind: vec4<f32>) -> f32 {
    let phase = dot(placement.xz, wind.xy) * 0.15 + wind.w * 1.7;
    return sin(phase) + 0.35 * sin(phase * 2.1 + 0.8);
}
fn wind_position(position: vec3<f32>, placement: vec4<f32>, rotation: vec4<f32>, wind: vec4<f32>) -> vec3<f32> {
    let bend = max(position.y, 0.) * placement.w * wind.z * wind_gust(placement, wind);
    return rotate(rotation, position * placement.w) + placement.xyz + vec3<f32>(wind.x, 0., wind.y) * bend;
}
fn fade_placement(placement: vec4<f32>) -> vec4<f32> {
    if params.distance_fade.w <= params.distance_fade.z { return placement; }
    let distance = length(placement.xz - params.distance_fade.xy);
    let fade = 1. - smoothstep(params.distance_fade.z, params.distance_fade.w, distance);
    return vec4<f32>(placement.xyz, placement.w * fade);
}
@vertex fn vs(@location(0) position: vec3<f32>, @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>, @location(3) placement: vec4<f32>, @location(4) rotation: vec4<f32>, @location(5) uv: vec2<f32>,
    @location(6) previous_placement: vec4<f32>, @location(7) previous_rotation: vec4<f32>) -> Output {
    let p = wind_position(position, fade_placement(placement), rotation, params.wind);
    let direction = params.wind.xy;
    let gust = wind_gust(placement, params.wind);
    let wind_direction = vec3<f32>(direction.x, 0., direction.y);
    let base_normal = rotate(rotation, normal);
    let up = rotate(rotation, vec3<f32>(0., 1., 0.));
    let slope = select(0., params.wind.z * gust, position.y > 0.);
    // Cofactor of the bend Jacobian transforms the normal with the surface.
    let bent_normal = base_normal * (1. + dot(up, wind_direction) * slope)
        - up * dot(wind_direction, base_normal) * slope;
    let n = bent_normal * inverseSqrt(max(dot(bent_normal, bent_normal), 1e-12));
    let previous = wind_position(position, fade_placement(previous_placement), previous_rotation, params.previous_wind);
    let clip = camera * vec4<f32>(p, 1.);
    return Output(clip, color, uv, clip,
        history.vp * vec4<f32>(previous, 1.), abs((history.view * vec4<f32>(previous, 1.)).z), select(0., 1., previous_placement.w > 0.), n, p);
}
fn foliage_color(input: Output) -> vec4<f32> {
    let color = textureSample(foliage, foliage_sampler, input.uv) * input.color;
    if (color.a < params.cutoff.x) { discard; }
    return color;
}
fn face_normal(input: Output, front: bool) -> vec3<f32> {
    let n = input.normal * inverseSqrt(max(dot(input.normal, input.normal), 1e-12));
    return select(-n, n, front);
}
struct FoliageMaterial { normal: vec3<f32>, roughness: f32, metallic: f32, ao: f32 }
fn foliage_material(input: Output, front: bool) -> FoliageMaterial {
    let n = face_normal(input, front);
    if params.cutoff.w == 0. { return FoliageMaterial(n, 0.9, 0., 1.); }
    let dp1 = dpdx(input.world);
    let dp2 = dpdy(input.world);
    let duv1 = dpdx(input.uv);
    let duv2 = dpdy(input.uv);
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    var mapped = n;
    if abs(det) > 0.00000001 {
        let tangent_raw = (dp1 * duv2.y - dp2 * duv1.y) / det;
        let tangent = tangent_raw - n * dot(n, tangent_raw);
        let t = tangent * inverseSqrt(max(dot(tangent, tangent), 1e-12));
        let bitangent_raw = (dp2 * duv1.x - dp1 * duv2.x) / det;
        let b = cross(n, t) * select(-1., 1., dot(cross(n, t), bitangent_raw) >= 0.);
        let tex = textureSampleGrad(foliage_normal_map, foliage_sampler, input.uv, duv1, duv2).xyz * 2. - 1.;
        let transformed = t * tex.x + b * tex.y + n * tex.z;
        mapped = transformed * inverseSqrt(max(dot(transformed, transformed), 1e-12));
    }
    let orm = textureSampleGrad(foliage_orm_map, foliage_sampler, input.uv, duv1, duv2).rgb;
    return FoliageMaterial(mapped, clamp(orm.g, 0.045, 1.), orm.b, orm.r);
}
fn lit_foliage(color: vec4<f32>, n: vec3<f32>) -> vec4<f32> {
    let light = normalize(vec3<f32>(0.4, 1., 0.3));
    let cosine = dot(n, light);
    // Thin leaves transmit a fraction of light arriving on the opposite side.
    let diffuse = 0.25 + 0.75 * max(cosine, 0.) + 0.2 * max(-cosine, 0.);
    return vec4<f32>(color.rgb * diffuse, color.a);
}
fn foliage_fog(color: vec4<f32>, world: vec3<f32>) -> vec4<f32> {
    let delta = world - foliage_scene.eye.xyz;
    let fog = 1. - exp(-foliage_scene.atmosphere.x * dot(delta, delta));
    return vec4<f32>(mix(color.rgb, vec3<f32>(0.68, 1.08, 1.52), fog / (1. + color.a)), color.a);
}
fn foliage_visibility(world: vec3<f32>, n: vec3<f32>) -> f32 {
    let position = world + n * 0.065;
    if cascade_params.settings.x > 0. { return shadow_visibility(position); }
    let clip = foliage_scene.sun_vp * vec4<f32>(position, 1.);
    let uv = clip.xy * vec2<f32>(0.5, -0.5) + 0.5;
    if any(uv < vec2<f32>(0.)) || any(uv >= vec2<f32>(1.)) || clip.z < 0. || clip.z > 1. { return 1.; }
    let size = vec2<i32>(textureDimensions(foliage_sun_depth));
    let texel = vec2<i32>(uv * vec2<f32>(size));
    let radius = i32(foliage_scene.point_radiance.w);
    var sum = 0.;
    for (var y = -radius; y <= radius; y++) {
        for (var x = -radius; x <= radius; x++) {
            let depth = textureLoad(foliage_sun_depth, clamp(texel + vec2<i32>(x, y), vec2<i32>(0), size - 1), 0);
            sum += select(0., 1., clip.z - foliage_scene.sun_direction.w <= depth);
        }
    }
    let width = f32(radius * 2 + 1);
    return sum / (width * width);
}
fn foliage_direct(color: vec4<f32>, material: FoliageMaterial, world: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    let n = material.normal;
    let eye_delta = foliage_scene.eye.xyz - world;
    let v = eye_delta * inverseSqrt(max(dot(eye_delta, eye_delta), 1e-12));
    let nl = max(dot(n, l), 0.);
    let nv = max(dot(n, v), 0.);
    let half_delta = l + v;
    let h = half_delta * inverseSqrt(max(dot(half_delta, half_delta), 1e-12));
    let vh = max(dot(v, h), 0.);
    let nh = max(dot(n, h), 0.);
    // Rough dielectric GGX, with diffuse transmission for thin leaves.
    let alpha2 = pow(material.roughness, 4.);
    let denom = nh * nh * (alpha2 - 1.) + 1.;
    let distribution = alpha2 / (3.14159265 * denom * denom);
    let gv = 2. * nv / max(nv + sqrt(alpha2 + (1. - alpha2) * nv * nv), 0.000001);
    let gl = 2. * nl / max(nl + sqrt(alpha2 + (1. - alpha2) * nl * nl), 0.000001);
    let f0 = mix(vec3<f32>(0.04), color.rgb, material.metallic);
    let fresnel = f0 + (vec3<f32>(1.) - f0) * pow(1. - vh, 5.);
    let specular = fresnel * distribution * gv * gl / max(4. * nl * nv, 0.000001);
    let diffuse = color.rgb * (vec3<f32>(1.) - fresnel) * (1. - material.metallic)
        * (nl / 3.14159265 + 0.2 * max(-dot(n, l), 0.));
    return diffuse + specular * nl;
}
fn foliage_clustered(color: vec4<f32>, material: FoliageMaterial, world: vec3<f32>, pixel: vec2<f32>) -> vec3<f32> {
    let n = material.normal;
    if cluster_params.depth.w == 0. { return vec3<f32>(0.); }
    let depth = -(cluster_params.view * vec4<f32>(world, 1.)).z;
    if depth < cluster_params.depth.x || depth > cluster_params.depth.y { return vec3<f32>(0.); }
    let dims = cluster_params.dimensions;
    let tile = min(vec2<u32>(pixel) / dims.w, dims.xy - vec2<u32>(1));
    let fraction = log(depth / cluster_params.depth.x) * cluster_params.depth.z;
    let z = min(u32(max(fraction, 0.) * f32(dims.z)), dims.z - 1u);
    let cell = (z * dims.y + tile.y) * dims.x + tile.x;
    var result = vec3<f32>(0.);
    for (var i = cluster_offsets[cell]; i < cluster_offsets[cell + 1u]; i++) {
        let light = cluster_lights[cluster_indices[i]];
        let delta = light.position_radius.xyz - world;
        let distance2 = dot(delta, delta);
        let distance = sqrt(distance2);
        if distance >= light.position_radius.w { continue; }
        let edge = max(1. - pow(distance / light.position_radius.w, 4.), 0.);
        let visibility = point_shadow_visibility(Surface(world, n), light.radiance.w, light.position_radius.xyz);
        result += foliage_direct(color, material, world, delta / max(distance, 0.001)) * light.radiance.xyz
            * edge * edge / max(distance2, 0.25) * visibility;
    }
    return result;
}
fn scene_foliage(color: vec4<f32>, material: FoliageMaterial, world: vec3<f32>, pixel: vec2<f32>) -> vec4<f32> {
    let n = material.normal;
    let direct = foliage_direct(color, material, world, foliage_scene.sun_direction.xyz)
        * foliage_scene.sun_radiance.xyz * foliage_visibility(world, n);
    var point = vec3<f32>(0.);
    let radius = foliage_scene.point_position_radius.w;
    if radius > 0. {
        let delta = foliage_scene.point_position_radius.xyz - world;
        let distance2 = dot(delta, delta);
        let distance = sqrt(distance2);
        if distance < radius {
            let edge = max(1. - pow(distance / radius, 4.), 0.);
            let attenuation = edge * edge / max(distance2, 0.25);
            point = foliage_direct(color, material, world, delta / max(distance, 0.001))
                * foliage_scene.point_radiance.xyz * attenuation;
        }
    }
    var spot = vec3<f32>(0.);
    let range = foliage_scene.spot_position_range.w;
    if range > 0. {
        let delta = foliage_scene.spot_position_range.xyz - world;
        let distance2 = dot(delta, delta);
        let distance = sqrt(distance2);
        if distance < range {
            let direction = delta / max(distance, 0.001);
            let cone = smoothstep(foliage_scene.spot_radiance_outer.w, foliage_scene.spot_direction_inner.w,
                dot(-direction, foliage_scene.spot_direction_inner.xyz));
            let edge = max(1. - pow(distance / range, 4.), 0.);
            var visibility = 1.;
            let p = foliage_spot_params.settings;
            if p.w != 0. {
                visibility = local_shadow_visibility(foliage_spot_depth, world + n * p.z,
                    foliage_spot_params.matrix, foliage_spot_params.rect, p.x, u32(p.y));
            }
            spot = foliage_direct(color, material, world, direction) * foliage_scene.spot_radiance_outer.xyz
                * cone * edge * edge * visibility / max(distance2, 0.25);
        }
    }
    var ambient = color.rgb * vec3<f32>(0.27, 0.41, 0.64) * (0.7 + 0.3 * n.y) * foliage_scene.sun_radiance.w * 0.7;
    let eye_delta = foliage_scene.eye.xyz - world;
    let v = eye_delta * inverseSqrt(max(dot(eye_delta, eye_delta), 1e-12));
    if environment_params.settings.w != 0. {
        ambient = environment_lighting(n, v, color.rgb, material.metallic, material.roughness) * foliage_scene.sun_radiance.w;
    }
    if local_probes.settings.x > 0. {
        let local = local_probe_lighting(world, n, v, color.rgb, material.metallic, material.roughness);
        ambient = ambient * (1. - local.w) + local.xyz * foliage_scene.sun_radiance.w;
    }
    return vec4<f32>(ambient * material.ao + direct + point + spot + foliage_clustered(color, material, world, pixel), 1.);
}
@fragment fn fs(input: Output, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let material = foliage_material(input, front);
    return lit_foliage(foliage_color(input), material.normal);
}
@fragment fn fs_shadow(input: Output) { let color = foliage_color(input); }
@fragment fn fs_motion(input: Output) -> @location(0) vec4<f32> {
    let color = foliage_color(input);
    if (input.history_valid < 0.5 || input.current_clip.w <= 0. || input.previous_clip.w <= 0.) { return vec4<f32>(0.); }
    let delta = (input.previous_clip.xy / input.previous_clip.w - input.current_clip.xy / input.current_clip.w) * vec2<f32>(0.5, -0.5);
    return vec4<f32>(delta, min(input.previous_depth, 65504.), 1.);
}

struct GeometryOutput {
    @location(0) color: vec4<f32>,
    @location(1) surface: vec4<f32>,
    @location(2) motion: vec4<f32>,
}
fn encode_normal(normal: vec3<f32>) -> vec2<f32> {
    let n = normal / max(abs(normal.x) + abs(normal.y) + abs(normal.z), 0.000001);
    var oct = n.xy;
    if n.z < 0. {
        let signs = select(vec2<f32>(-1.), vec2<f32>(1.), oct >= vec2<f32>(0.));
        oct = (vec2<f32>(1.) - abs(oct.yx)) * signs;
    }
    return oct;
}
@fragment fn fs_geometry(input: Output, @builtin(front_facing) front: bool) -> GeometryOutput {
    let material = foliage_material(input, front);
    let color = foliage_color(input);
    let normal = material.normal;
    var motion = vec4<f32>(0.);
    if input.history_valid >= 0.5 && input.current_clip.w > 0. && input.previous_clip.w > 0. {
        let current = input.current_clip.xy / input.current_clip.w - params.cutoff.yz;
        let delta = (input.previous_clip.xy / input.previous_clip.w - current) * vec2<f32>(0.5, -0.5);
        motion = vec4<f32>(delta, min(input.previous_depth, 65504.), 1.);
    }
    return GeometryOutput(foliage_fog(scene_foliage(color, material, input.world, input.clip.xy), input.world),
        vec4<f32>(encode_normal(normal), material.roughness, material.metallic), motion);
}
