/// Sample a shadow tile whose interior rectangle is expressed in atlas pixels.
/// Positions outside the light frustum are considered lit.
fn local_shadow_visibility(atlas: texture_depth_2d, world: vec3f, light_vp: mat4x4f, rect: vec4u, bias: f32, radius: u32) -> f32 {
    let clip = light_vp * vec4f(world, 1.);
    if clip.w <= 0. || rect.z == 0u || rect.w == 0u { return 1.; }
    let ndc = clip.xyz / clip.w;
    if any(abs(ndc.xy) > vec2f(1.)) || ndc.z < 0. || ndc.z > 1. { return 1.; }
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let center = vec2i(vec2f(rect.xy) + uv * vec2f(rect.zw));
    let lo = vec2i(rect.xy);
    let hi = lo + vec2i(rect.zw) - vec2i(1);
    let r = i32(min(radius, 3u));
    var sum = 0.;
    var count = 0.;
    for (var y = -r; y <= r; y++) {
        for (var x = -r; x <= r; x++) {
            let pixel = clamp(center + vec2i(x, y), lo, hi);
            let depth = textureLoad(atlas, pixel, 0);
            sum += select(0., 1., ndc.z - max(bias, 0.) <= depth);
            count += 1.;
        }
    }
    return sum / count;
}
