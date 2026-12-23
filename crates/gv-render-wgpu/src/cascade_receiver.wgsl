struct CascadeReceiverParams {
    view: mat4x4f,
    matrices: array<mat4x4f, 4>,
    splits: vec4f,
    settings: vec4f,
}
@group(0) @binding(0) var cascade_depth: texture_depth_2d_array;
@group(0) @binding(1) var<uniform> cascade_params: CascadeReceiverParams;
