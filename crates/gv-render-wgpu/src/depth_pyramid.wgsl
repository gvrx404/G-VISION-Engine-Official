@group(0) @binding(0) var depth: texture_depth_2d;
@group(0) @binding(1) var output: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var previous: texture_2d<f32>;

@compute @workgroup_size(8, 8)
fn from_depth(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = id.xy;
    if (any(p >= textureDimensions(output))) { return; }
    let size = textureDimensions(depth);
    var farthest = 0.0;
    for (var y = 0u; y < 2u; y++) {
        for (var x = 0u; x < 2u; x++) {
            let q = p * 2u + vec2<u32>(x, y);
            if (all(q < size)) { farthest = max(farthest, textureLoad(depth, vec2<i32>(q), 0)); }
        }
    }
    textureStore(output, vec2<i32>(p), vec4<f32>(farthest, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn reduce(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = id.xy;
    if (any(p >= textureDimensions(output))) { return; }
    let size = textureDimensions(previous);
    var farthest = 0.0;
    for (var y = 0u; y < 2u; y++) {
        for (var x = 0u; x < 2u; x++) {
            let q = p * 2u + vec2<u32>(x, y);
            if (all(q < size)) { farthest = max(farthest, textureLoad(previous, vec2<i32>(q), 0).r); }
        }
    }
    textureStore(output, vec2<i32>(p), vec4<f32>(farthest, 0.0, 0.0, 0.0));
}
