struct Frame {
    vp: mat4x4f,
    eye: vec4f,
    right: vec4f,
    up: vec4f,
    projection: vec4f,
    sun_vp: mat4x4f,
    sun_direction: vec4f,
    sun_radiance: vec4f,
    point_position_radius: vec4f,
    point_radiance: vec4f,
    spot_position_range: vec4f,
    spot_direction_inner: vec4f,
    spot_radiance_outer: vec4f,
    previous_vp: mat4x4f,
    previous_view: mat4x4f,
    atmosphere: vec4f,
}
@group(0) @binding(0) var<uniform> frame: Frame;

@group(1) @binding(0) var sun_depth:texture_depth_2d;
struct ClusterParams {
    view: mat4x4f,
    dimensions: vec4<u32>,
    depth: vec4f,
}
struct ClusterPoint {
    position_radius: vec4f,
    radiance: vec4f,
}
@group(1) @binding(1) var<uniform> cluster_params: ClusterParams;
@group(1) @binding(2) var<storage, read> cluster_lights: array<ClusterPoint>;
@group(1) @binding(3) var<storage, read> cluster_offsets: array<u32>;
@group(1) @binding(4) var<storage, read> cluster_indices: array<u32>;
@group(2) @binding(0) var mesh_base_color: texture_2d<f32>;
@group(2) @binding(1) var mesh_sampler: sampler;
@group(2) @binding(2) var mesh_mr: texture_2d<f32>;
@group(2) @binding(3) var mesh_mr_sampler: sampler;
@group(2) @binding(4) var mesh_emissive: texture_2d<f32>;
@group(2) @binding(5) var mesh_emissive_sampler: sampler;
@group(2) @binding(6) var mesh_normal: texture_2d<f32>;
@group(2) @binding(7) var mesh_normal_sampler: sampler;
@group(2) @binding(8) var mesh_ao: texture_2d<f32>;
@group(2) @binding(9) var mesh_ao_sampler: sampler;
struct Surface {
    @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) color: vec4f,
    @location(3) local: vec3f,
    @location(4) uv: vec2f,
    @location(5) alpha: vec2f,
    @location(6) @interpolate(flat) double_sided: u32,
    @location(7) emissive: vec3f,
    @location(8) pbr: vec2f,
    @location(9) uv_mr: vec2f,
    @location(10) uv_emissive: vec2f,
    @location(11) uv_normal: vec2f,
    @location(12) uv_occlusion: vec2f,
    @location(13) map_factors: vec2f,
    @location(14) @interpolate(flat) material_id: u32,
}

fn rotate(q:vec4f, v:vec3f)->vec3f {
    let t = 2. * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// Vertical projected radius of a sphere, including off-axis perspective.
fn projected_sphere_pixels(vp: mat4x4f, center: vec3f, radius: f32, half_height: f32) -> f32 {
    let clip = vp * vec4f(center, 1.);
    let a = vec3f(vp[0].y, vp[1].y, vp[2].y);
    let b = vec3f(vp[0].w, vp[1].w, vp[2].w);
    let aa = dot(a, a);
    let bb = dot(b, b);
    let ab = dot(a, b);
    let denominator = clip.w * clip.w - radius * radius * bb;
    if denominator <= 0.00000001 { return 1e10; }
    let v = clip.w * a - clip.y * b;
    let discriminant = dot(v, v) - radius * radius * max(aa * bb - ab * ab, 0.);
    return radius * sqrt(max(discriminant, 0.)) / denominator * half_height;
}

// A signed marker carries the same center-based fade to both LODs.
fn lod_marker(center: vec3f, half_size: vec3f, far: bool) -> u32 {
    let low = frame.atmosphere.y;
    let high = frame.atmosphere.z;
    if high <= low { return 0u; }
    var fade = 0.;
    if frame.atmosphere.w > 0. {
        let radius = length(half_size);
        let clip = frame.vp * vec4f(center, 1.);
        let row_z = vec3f(frame.vp[0].z, frame.vp[1].z, frame.vp[2].z);
        if clip.w <= 0. || clip.z <= radius * length(row_z) {
            fade = 0.;
        } else {
            let pixels = projected_sphere_pixels(frame.vp, center, radius, frame.atmosphere.w);
            fade = 1. - smoothstep(low, high, pixels);
        }
    } else {
        fade = smoothstep(low, high, distance(center, frame.eye.xyz));
    }
    return bitcast<u32>(select(-(1. + fade), 1. + fade, far));
}

fn cube(id:u32,center:vec3f,half_size:vec3f,material:vec4f,rotation:vec4f)->Surface {
    let face = id / 6u;
    let axis = face / 2u;
    let sign = select(-1., 1., face % 2u == 0u);
    let uv = array(vec2f(-1,-1),vec2f(1,-1),vec2f(1,1),
                   vec2f(-1,-1),vec2f(1,1),vec2f(-1,1))[id % 6u];
    let basis = array(vec3f(1,0,0),vec3f(0,1,0),vec3f(0,0,1));
    let n = basis[axis] * sign;
    let p = n + basis[(axis+1u)%3u] * uv.x * sign + basis[(axis+2u)%3u] * uv.y;
    let world = center + rotate(rotation, p * half_size);
    return Surface(frame.vp * vec4f(world,1), world, rotate(rotation,n), material, p, vec2f(0.), vec2f(1.,0.), 0u, vec3f(0.), vec2f(0.,1.), vec2f(0.), vec2f(0.), vec2f(0.), vec2f(0.), vec2f(0.), lod_marker(center, half_size, false));
}

@vertex fn vs(@builtin(vertex_index) id:u32,@location(0) center:vec3f,@location(1) half_size:vec3f,@location(2) material:vec4f,@location(3) rotation:vec4f)->Surface{
    return cube(id,center,half_size,material,rotation);
}

@vertex fn billboard(@builtin(vertex_index) id:u32,@location(0) center:vec3f,@location(1) half_size:vec3f,@location(2) material:vec4f,@location(3) rotation:vec4f)->Surface {
    let corners = array<vec2f, 6>(vec2f(-1.,-1.), vec2f(1.,-1.), vec2f(1.,1.),
        vec2f(-1.,-1.), vec2f(1.,1.), vec2f(-1.,1.));
    let p = corners[id];
    let radius = length(half_size);
    let world = center + (frame.right.xyz * p.x + frame.up.xyz * p.y) * radius;
    let normal = normalize(frame.eye.xyz - center);
    return Surface(frame.vp * vec4f(world, 1.), world, normal, material, vec3f(p, 0.),
        p * 0.5 + 0.5, vec2f(1.,0.), 0u, vec3f(0.), vec2f(0.,1.),
        vec2f(0.), vec2f(0.), vec2f(0.), vec2f(0.), vec2f(0.), lod_marker(center, half_size, true));
}

@vertex fn shadow(@builtin(vertex_index) id:u32,@location(0) center:vec3f,@location(1) half_size:vec3f,@location(3) rotation:vec4f) -> @builtin(position) vec4f {
    let face=cube(id,center,half_size,vec4f(0.),rotation);
    return frame.sun_vp*vec4f(face.world,1.);
}

fn mesh_taper(position:vec3f, uv_mr:vec2f, uv_emissive:vec2f, uv_occlusion:vec2f)->vec3f {
    let root = vec3f(uv_mr.x, uv_emissive.x, uv_mr.y);
    let distance = length(position.xz - frame.eye.xz);
    let scale = 1. - smoothstep(uv_emissive.y, uv_occlusion.x, distance);
    return mix(root, position, scale);
}

@vertex fn mesh_vs(@builtin(instance_index) material_id:u32, @location(0) position:vec3f, @location(1) normal:vec3f, @location(2) material:vec4f, @location(3) uv:vec2f, @location(4) alpha:vec2f, @location(5) double_sided:u32, @location(6) emissive:vec3f, @location(7) pbr:vec2f, @location(8) uv_mr:vec2f, @location(9) uv_emissive:vec2f, @location(10) uv_normal:vec2f, @location(11) uv_occlusion:vec2f, @location(12) map_factors:vec2f, @location(13) previous_position:vec3f)->Surface {
    if ((double_sided & 0x80000000u) != 0u) {
        let tapered = mesh_taper(position, uv_mr, uv_emissive, uv_occlusion);
        return Surface(frame.vp * vec4f(tapered, 1.), tapered, normal, material, previous_position + tapered - position, uv, alpha, double_sided & 1u, emissive, pbr, vec2f(0.), vec2f(0.), uv_normal, vec2f(0.), map_factors, material_id);
    }
    return Surface(frame.vp * vec4f(position, 1.), position, normal, material, previous_position, uv, alpha, double_sided, emissive, pbr, uv_mr, uv_emissive, uv_normal, uv_occlusion, map_factors, material_id);
}

struct MeshShadowSurface {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
    @location(1) alpha: vec2f,
    @location(2) @interpolate(flat) double_sided: u32,
    @location(3) @interpolate(flat) material_id: u32,
}
@vertex fn mesh_shadow(@builtin(instance_index) material_id:u32, @location(0) position:vec3f, @location(3) uv:vec2f, @location(4) alpha:vec2f, @location(5) double_sided:u32, @location(8) uv_mr:vec2f, @location(9) uv_emissive:vec2f, @location(11) uv_occlusion:vec2f)->MeshShadowSurface {
    if ((double_sided & 0x80000000u) != 0u) {
        return MeshShadowSurface(frame.sun_vp * vec4f(mesh_taper(position, uv_mr, uv_emissive, uv_occlusion), 1.), uv, alpha, double_sided & 1u, material_id);
    }
    return MeshShadowSurface(frame.sun_vp * vec4f(position, 1.), uv, alpha, double_sided, material_id);
}
@fragment fn mesh_shadow_fs(s: MeshShadowSurface, @builtin(front_facing) front:bool) {
    if (!front && s.double_sided == 0u) { discard; }
    if (s.alpha.x * textureSample(mesh_base_color, mesh_sampler, s.uv).a < s.alpha.y) { discard; }
}

fn visibility(s:Surface)->f32{
    if cascade_params.settings.x > 0. {
        return shadow_visibility(s.world + s.normal * 0.065);
    }
    let clip=frame.sun_vp*vec4f(s.world+s.normal*0.065,1.);
    let uv=clip.xy*vec2f(0.5,-0.5)+0.5;
    if any(uv<vec2f(0.)) || any(uv>=vec2f(1.)) || clip.z<0. || clip.z>1. {return 1.;}
    let texel=vec2i(uv*vec2f(textureDimensions(sun_depth)));
    let limit=vec2i(textureDimensions(sun_depth))-vec2i(1);
    let radius=i32(frame.point_radiance.w);
    var sum=0.;
    for(var i=-radius;i<=radius;i++){
        for(var j=-radius;j<=radius;j++){
            let depth=textureLoad(sun_depth,clamp(texel+vec2i(i,j),vec2i(0),limit),0);
            sum+=select(0.,1.,clip.z-frame.sun_direction.w<=depth);
        }
    }
    let width=f32(radius*2+1);
    return sum/(width*width);
}

fn point_light(world: vec3f) -> vec4f {
    let radius = frame.point_position_radius.w;
    if (radius <= 0.) { return vec4f(0.); }
    let delta = frame.point_position_radius.xyz - world;
    let distance2 = dot(delta, delta);
    let distance = sqrt(distance2);
    let edge = max(1. - pow(distance / radius, 4.), 0.);
    let attenuation = edge * edge / max(distance2, 0.25);
    return vec4f(delta / max(distance, 0.001), attenuation);
}

fn spot_light(world: vec3f) -> vec4f {
    let range = frame.spot_position_range.w;
    if (range <= 0.) { return vec4f(0.); }
    let delta = frame.spot_position_range.xyz - world;
    let distance2 = dot(delta, delta);
    let distance = sqrt(distance2);
    let to_light = delta / max(distance, 0.001);
    let cone_angle = dot(-to_light, frame.spot_direction_inner.xyz);
    let cone = smoothstep(frame.spot_radiance_outer.w, frame.spot_direction_inner.w, cone_angle);
    let edge = max(1. - pow(distance / range, 4.), 0.);
    return vec4f(to_light, cone * edge * edge / max(distance2, 0.25));
}

fn shade_surface(s: Surface, albedo: vec3f) -> vec4f {
    let base_color = albedo * mix(1., 0.72, frame.eye.w);
    let l = frame.sun_direction.xyz;
    let v = normalize(frame.eye.xyz-s.world);
    let diffuse = max(0., dot(s.normal,l));
    let spec = pow(max(0., dot(s.normal,normalize(l+v))),32.);
    let sky = vec3f(0.27,0.41,0.64) * (0.7+0.3*s.normal.y) * frame.sun_radiance.w;
    let sun=visibility(s);
    let light = sky + frame.sun_radiance.xyz*diffuse*sun;
    let point = point_light(s.world);
    let point_diffuse = max(0., dot(s.normal, point.xyz));
    let point_spec = pow(max(0., dot(s.normal, normalize(point.xyz + v))), 32.);
    let spot = spot_light(s.world);
    let spot_visibility = spot_shadow_visibility(s);
    let spot_diffuse = max(0., dot(s.normal, spot.xyz));
    let spot_spec = pow(max(0., dot(s.normal, normalize(spot.xyz + v))), 32.);
    let planar = abs(s.local)*(1.-abs(s.normal));
    let edge = smoothstep(0.958,1.,max(planar.x,max(planar.y,planar.z)));
    let shade = base_color * (light + frame.point_radiance.xyz * point_diffuse * point.w
        + frame.spot_radiance_outer.xyz * spot_diffuse * spot.w * spot_visibility + s.color.a + 0.12*edge)
        + vec3f(0.23*spec*sun) + frame.point_radiance.xyz * (0.23 * point_spec * point.w)
        + frame.spot_radiance_outer.xyz * (0.23 * spot_spec * spot.w * spot_visibility) + s.emissive;
    let fog = 1.-exp(-frame.atmosphere.x*dot(s.world-frame.eye.xyz,s.world-frame.eye.xyz));
    return vec4f(mix(shade,vec3f(0.68,1.08,1.52),fog/(1.+s.color.a)),1.);
}

fn ggx_direct(n: vec3f, v: vec3f, l: vec3f, base_color: vec3f, metallic: f32, roughness: f32) -> vec3f {
    let nl = max(dot(n, l), 0.);
    let nv = max(dot(n, v), 0.);
    if nl <= 0. || nv <= 0. { return vec3f(0.); }
    let h = normalize(l + v);
    let nh = max(dot(n, h), 0.);
    let vh = max(dot(v, h), 0.);
    let alpha = roughness * roughness;
    let alpha2 = alpha * alpha;
    let denom = nh * nh * (alpha2 - 1.) + 1.;
    let distribution = alpha2 / (3.14159265 * denom * denom);
    let gv = 2. * nv / max(nv + sqrt(alpha2 + (1. - alpha2) * nv * nv), 0.000001);
    let gl = 2. * nl / max(nl + sqrt(alpha2 + (1. - alpha2) * nl * nl), 0.000001);
    let geometry = gv * gl;
    let f0 = mix(vec3f(0.04), base_color, metallic);
    let fresnel = f0 + (vec3f(1.) - f0) * pow(1. - vh, 5.);
    let diffuse = (vec3f(1.) - fresnel) * (1. - metallic) * base_color / 3.14159265;
    let dfg = environment_dfg(nv, roughness);
    let energy = max(dfg.x + dfg.y, 0.05);
    let compensation = vec3f(1.) + f0 * (1. / energy - 1.);
    let specular = fresnel * distribution * geometry / max(4. * nl * nv, 0.000001) * compensation;
    return (diffuse + specular) * nl;
}

fn clustered_direct(s: Surface, n: vec3f, v: vec3f, base: vec3f, metallic: f32, roughness: f32) -> vec3f {
    if (cluster_params.depth.w == 0.) { return vec3f(0.); }
    let depth = -(cluster_params.view * vec4f(s.world, 1.)).z;
    if (depth < cluster_params.depth.x || depth > cluster_params.depth.y) { return vec3f(0.); }
    let dims = cluster_params.dimensions;
    let tile = min(vec2<u32>(s.clip.xy) / dims.w, dims.xy - vec2<u32>(1));
    let fraction = log(depth / cluster_params.depth.x) * cluster_params.depth.z;
    let z = min(u32(max(fraction, 0.) * f32(dims.z)), dims.z - 1u);
    let cell = (z * dims.y + tile.y) * dims.x + tile.x;
    var result = vec3f(0.);
    for (var i = cluster_offsets[cell]; i < cluster_offsets[cell + 1u]; i++) {
        let light_index = cluster_indices[i];
        let light = cluster_lights[light_index];
        let delta = light.position_radius.xyz - s.world;
        let distance2 = dot(delta, delta);
        let distance = sqrt(distance2);
        let direction = delta / max(distance, 0.001);
        let edge = max(1. - pow(distance / light.position_radius.w, 4.), 0.);
        let attenuation = edge * edge / max(distance2, 0.25);
        result += ggx_direct(n, v, direction, base, metallic, roughness) * light.radiance.xyz * attenuation
            * point_shadow_visibility(s, light.radiance.w, light.position_radius.xyz);
    }
    return result;
}

fn shade_mesh(s: Surface, albedo: vec3f, ao: f32) -> vec4f {
    let base_color = albedo * mix(1., 0.72, frame.eye.w);
    let n = normalize(s.normal);
    let v = normalize(frame.eye.xyz - s.world);
    let metallic = clamp(s.pbr.x, 0., 1.);
    let roughness = mix(clamp(s.pbr.y, 0.045, 1.), 0.045, frame.eye.w);
    let f0 = mix(vec3f(0.04), base_color, metallic);
    let sky = vec3f(0.27, 0.41, 0.64) * (0.7 + 0.3 * n.y) * frame.sun_radiance.w;
    var ambient = sky * (base_color * (1. - metallic) * 0.7 + f0 * 0.15);
    if environment_params.settings.w != 0. {
        ambient = environment_lighting(n, v, base_color, metallic, roughness) * frame.sun_radiance.w;
    }
    if local_probes.settings.x > 0. {
        let local_probe = local_probe_lighting(s.world, n, v, base_color, metallic, roughness);
        ambient = ambient * (1. - local_probe.w) + local_probe.xyz * frame.sun_radiance.w;
    }
    let direct = ggx_direct(n, v, frame.sun_direction.xyz, base_color, metallic, roughness)
        * frame.sun_radiance.xyz * visibility(s);
    let point = point_light(s.world);
    let local = ggx_direct(n, v, point.xyz, base_color, metallic, roughness)
        * frame.point_radiance.xyz * point.w;
    let spot = spot_light(s.world);
    let cone = ggx_direct(n, v, spot.xyz, base_color, metallic, roughness)
        * frame.spot_radiance_outer.xyz * spot.w * spot_shadow_visibility(s);
    let shade = ambient * ao + direct + local + cone + clustered_direct(s, n, v, base_color, metallic, roughness)
        + base_color * s.color.a + s.emissive;
    let fog = 1. - exp(-frame.atmosphere.x * dot(s.world - frame.eye.xyz, s.world - frame.eye.xyz));
    return vec4f(mix(shade, vec3f(0.68, 1.08, 1.52), fog / (1. + s.color.a)), 1.);
}

struct GeometryOutput {
    @location(0) color: vec4f,
    @location(1) surface: vec4f,
    @location(2) motion: vec4f,
}

fn surface_motion(s: Surface, previous_world: vec3f) -> vec4f {
    let current = frame.vp * vec4f(s.world, 1.);
    let previous = frame.previous_vp * vec4f(previous_world, 1.);
    if current.w <= 0. || previous.w <= 0. { return vec4f(0.); }
    // History lives on the unjittered pixel grid.
    let current_ndc = current.xy / current.w - vec2f(frame.right.w, frame.up.w);
    let delta = (previous.xy / previous.w - current_ndc) * vec2f(0.5, -0.5);
    let depth = abs((frame.previous_view * vec4f(previous_world, 1.)).z);
    return vec4f(delta, min(depth, 65504.), 1.);
}

fn encode_surface(normal: vec3f, roughness: f32, metallic: f32) -> vec4f {
    let n = normal / max(abs(normal.x) + abs(normal.y) + abs(normal.z), 0.000001);
    var oct = n.xy;
    if n.z < 0. {
        let signs = select(vec2f(-1.), vec2f(1.), oct >= vec2f(0.));
        oct = (vec2f(1.) - abs(oct.yx)) * signs;
    }
    return vec4f(oct, roughness, metallic);
}

@fragment fn fs(s: Surface) -> GeometryOutput {
    return GeometryOutput(shade_surface(s, s.color.rgb), encode_surface(normalize(s.normal), 0.45, 0.), surface_motion(s, s.world));
}

// Box geometry uses the same clustered lights and shadow atlas as mesh materials.
fn lod_coverage(s: Surface) -> bool {
    if s.material_id == 0u { return true; }
    let marker = bitcast<f32>(s.material_id);
    let fade = abs(marker) - 1.;
    let p = vec2u(s.clip.xy) % vec2u(4u);
    var bayer = array<f32, 16>(0., 8., 2., 10., 12., 4., 14., 6., 3., 11., 1., 9., 15., 7., 13., 5.);
    let threshold = (bayer[p.y * 4u + p.x] + 0.5) / 16.;
    return select((threshold >= fade), (threshold < fade), (marker > 0.0));
}

@fragment fn box_fs(s: Surface) -> GeometryOutput {
    if !lod_coverage(s) { discard; }
    var material = s;
    material.pbr = vec2f(0., 0.45);
    return GeometryOutput(shade_mesh(material, material.color.rgb, 1.),
        encode_surface(normalize(material.normal), 0.45, 0.), surface_motion(material, material.world));
}

struct MeshEvaluation {
    color: vec3f,
    normal: vec3f,
    roughness: f32,
    metallic: f32,
    alpha: f32,
}

fn evaluate_mesh(s: Surface, front: bool) -> MeshEvaluation {
    let dp1 = dpdx(s.world);
    let dp2 = dpdy(s.world);
    let duv1 = dpdx(s.uv_normal);
    let duv2 = dpdy(s.uv_normal);
    if (!front && s.double_sided == 0u) { discard; }
    let texel = textureSample(mesh_base_color, mesh_sampler, s.uv);
    if (s.alpha.x * texel.a < s.alpha.y) { discard; }
    var face = s;
    if (!front) { face.normal = -face.normal; }
    let mr = textureSample(mesh_mr, mesh_mr_sampler, s.uv_mr);
    face.pbr *= vec2f(mr.b, mr.g);
    let emissive_tex = textureSample(mesh_emissive, mesh_emissive_sampler, s.uv_emissive);
    face.emissive *= emissive_tex.rgb;
    let normal_tex = textureSample(mesh_normal, mesh_normal_sampler, s.uv_normal);
    let normal_map = normalize(vec3f((normal_tex.rg * 2. - 1.) * s.map_factors.x, normal_tex.b * 2. - 1.));
    let ao_tex = textureSample(mesh_ao, mesh_ao_sampler, s.uv_occlusion);
    let ao = mix(1., ao_tex.r, s.map_factors.y);
    let n = normalize(face.normal);
    let up = select(vec3f(0., 1., 0.), vec3f(1., 0., 0.), abs(n.y) > 0.9);
    var t = normalize(cross(n, up));
    var b = cross(n, t);
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    if (abs(det) > 0.000001) {
        let raw_t = (dp1 * duv2.y - dp2 * duv1.y) / det;
        let ortho = raw_t - n * dot(raw_t, n);
        if (dot(ortho, ortho) > 0.0000000001) {
            t = normalize(ortho);
            let raw_b = (dp2 * duv1.x - dp1 * duv2.x) / det;
            b = cross(n, t) * select(-1., 1., dot(cross(n, t), raw_b) >= 0.);
        }
    }
    let tbn = mat3x3f(t, b, n);
    face.normal = normalize(tbn * normal_map);
    let color = shade_mesh(face, face.color.rgb * texel.rgb, ao);
    return MeshEvaluation(
        color.rgb,
        face.normal,
        mix(clamp(face.pbr.y, 0.045, 1.), 0.045, frame.eye.w),
        clamp(face.pbr.x, 0.045, 1.),
        s.alpha.x * texel.a,
    );
}

@fragment fn mesh_fs(s: Surface, @builtin(front_facing) front:bool) -> GeometryOutput {
    let mesh = evaluate_mesh(s, front);
    return GeometryOutput(vec4f(mesh.color, 1.),
        encode_surface(mesh.normal, mesh.roughness, mesh.metallic), surface_motion(s, s.local));
}

@fragment fn mesh_transparent_fs(s: Surface, @builtin(front_facing) front:bool) -> @location(0) vec4f {
    let mesh = evaluate_mesh(s, front);
    return vec4f(mesh.color, mesh.alpha);
}
