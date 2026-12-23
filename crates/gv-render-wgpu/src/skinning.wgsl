struct SkinVertex {
    position: vec4<f32>,
    normal: vec4<f32>,
    joints: vec4<u32>,
    weights: vec4<f32>,
};
struct Joint {
    position: mat4x4<f32>,
    normal: mat4x4<f32>,
};
struct SkinnedVertex {
    position: vec4<f32>,
    normal: vec4<f32>,
};
@group(0) @binding(0) var<storage, read> source: array<SkinVertex>;
@group(0) @binding(1) var<storage, read> palette: array<Joint>;
@group(0) @binding(2) var<storage, read_write> output: array<SkinnedVertex>;
@group(0) @binding(3) var<storage, read> joint_map: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&source) {
        return;
    }
    let v = source[id.x];
    var p = vec4<f32>(0.0);
    var n = vec3<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        let weight = v.weights[i];
        let joint = palette[joint_map[v.joints[i]]];
        p += (joint.position * vec4<f32>(v.position.xyz, 1.0)) * weight;
        n += (joint.normal * vec4<f32>(v.normal.xyz, 0.0)).xyz * weight;
    }
    let length_squared = dot(n, n);
    var normal = vec3<f32>(0.0);
    if length_squared > 0.0 {
        normal = n * inverseSqrt(length_squared);
    }
    output[id.x] = SkinnedVertex(vec4<f32>(p.xyz, 1.0), vec4<f32>(normal, 0.0));
}
