struct CascadeReceiverParams {
    view: mat4x4f,
    matrices: array<mat4x4f, 4>,
    splits: vec4f,
    settings: vec4f,
}
@group(1) @binding(5) var cascade_depth: texture_depth_2d_array;
@group(1) @binding(6) var<uniform> cascade_params: CascadeReceiverParams;

