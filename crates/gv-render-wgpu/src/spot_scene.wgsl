struct SpotShadowParams {
    matrix: mat4x4f,
    rect: vec4u,
    settings: vec4f,
}
@group(1) @binding(7) var spot_shadow_depth: texture_depth_2d;
@group(1) @binding(8) var<uniform> spot_shadow_params: SpotShadowParams;
fn spot_shadow_visibility(s: Surface) -> f32 {
    if spot_shadow_params.settings.w == 0. { return 1.; }
    let p = spot_shadow_params.settings;
    return local_shadow_visibility(spot_shadow_depth, s.world + s.normal * p.z,
        spot_shadow_params.matrix, spot_shadow_params.rect, p.x, u32(p.y));
}
