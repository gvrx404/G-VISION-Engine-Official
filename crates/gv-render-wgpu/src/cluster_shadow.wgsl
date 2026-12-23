struct PointShadowFace {
    matrix: mat4x4f,
    rect: vec4u,
}
struct PointShadowRecord {
    faces: array<PointShadowFace, 6>,
    settings: vec4f,
}
@group(1) @binding(9) var point_shadow_depth: texture_depth_2d;
@group(1) @binding(10) var<storage, read> point_shadows: array<PointShadowRecord>;

fn point_shadow_face(direction: vec3f) -> u32 {
    let a = abs(direction);
    if a.x >= a.y && a.x >= a.z {
        return select(1u, 0u, direction.x >= 0.);
    } else if a.y >= a.z {
        return select(3u, 2u, direction.y >= 0.);
    }
    return select(5u, 4u, direction.z >= 0.);
}

// Columns match the right, up and forward vectors of the CPU face projections.
fn point_shadow_basis(face: u32) -> mat3x3f {
    let axes = array<vec3f, 6>(vec3f(1.,0.,0.), vec3f(-1.,0.,0.), vec3f(0.,1.,0.),
        vec3f(0.,-1.,0.), vec3f(0.,0.,1.), vec3f(0.,0.,-1.));
    let ups = array<vec3f, 6>(vec3f(0.,-1.,0.), vec3f(0.,-1.,0.), vec3f(0.,0.,1.),
        vec3f(0.,0.,-1.), vec3f(0.,-1.,0.), vec3f(0.,-1.,0.));
    let forward = axes[face];
    let right = cross(forward, ups[face]);
    return mat3x3f(right, cross(right, forward), forward);
}

fn point_shadow_visibility(s: Surface, slot: f32, light_position: vec3f) -> f32 {
    if slot == 0. { return 1.; }
    let light_index = u32(slot) - 1u;
    let settings = point_shadows[light_index].settings;
    if settings.w == 0. { return 1.; }
    let world = s.world + s.normal * settings.z;
    let direction = world - light_position;
    let face = point_shadow_face(direction);
    let matrix = point_shadows[light_index].faces[face].matrix;
    let rect = point_shadows[light_index].faces[face].rect;
    let clip = matrix * vec4f(world, 1.);
    if clip.w <= 0. || rect.z == 0u || rect.w == 0u { return 1.; }
    let ndc = clip.xyz / clip.w;
    if ndc.z < 0. || ndc.z > 1. { return 1.; }
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let center = vec2i(vec2f(rect.xy) + uv * vec2f(rect.zw));
    let lo = vec2i(rect.xy);
    let hi = lo + vec2i(rect.zw) - vec2i(1);
    let basis = point_shadow_basis(face);
    let forward_distance = dot(direction, basis[2]);
    let radius = i32(min(u32(settings.y), 3u));
    var sum = 0.;
    var count = 0.;
    for (var y = -radius; y <= radius; y++) {
        for (var x = -radius; x <= radius; x++) {
            let pixel = center + vec2i(x, y);
            var depth_ref = ndc.z;
            var sample_pixel = pixel;
            if any(pixel < lo) || any(pixel > hi) {
                // Reproject taps crossing a cube edge into the adjacent face.
                let tap_uv = (vec2f(pixel - lo) + vec2f(0.5)) / vec2f(rect.zw);
                let ray = basis * vec3f(tap_uv.x * 2. - 1., 1. - tap_uv.y * 2., 1.);
                let adjacent = point_shadow_face(ray);
                let other_rect = point_shadows[light_index].faces[adjacent].rect;
                let other_matrix = point_shadows[light_index].faces[adjacent].matrix;
                let other_clip = other_matrix * vec4f(light_position + ray * forward_distance, 1.);
                if other_clip.w <= 0. { sum += 1.; count += 1.; continue; }
                let other_ndc = other_clip.xyz / other_clip.w;
                let other_uv = vec2f(other_ndc.x * 0.5 + 0.5, 0.5 - other_ndc.y * 0.5);
                let other_lo = vec2i(other_rect.xy);
                let other_hi = other_lo + vec2i(other_rect.zw) - vec2i(1);
                sample_pixel = clamp(vec2i(vec2f(other_rect.xy) + other_uv * vec2f(other_rect.zw)), other_lo, other_hi);
                depth_ref = other_ndc.z;
            }
            let depth = textureLoad(point_shadow_depth, sample_pixel, 0);
            sum += select(0., 1., depth_ref - settings.x <= depth);
            count += 1.;
        }
    }
    return sum / count;
}
