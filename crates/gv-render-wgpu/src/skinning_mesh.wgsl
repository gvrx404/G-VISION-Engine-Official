struct SkinnedVertex {
    position: vec4<f32>,
    normal: vec4<f32>,
};
@group(0) @binding(0) var<storage, read> skin: array<SkinnedVertex>;
@group(0) @binding(1) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(2) var<storage, read_write> previous: array<u32>;
@group(0) @binding(3) var<uniform> first_vertex: u32;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&skin) {
        return;
    }
    let vertex = first_vertex + i;
    let base = vertex * MESH_STRIDE;
    // MeshVertex position and normal occupy the first six words.
    for (var k = 0u; k < 3u; k++) {
        previous[vertex * 3u + k] = mesh[base + k];
        mesh[base + k] = bitcast<u32>(skin[i].position[k]);
        mesh[base + 3u + k] = bitcast<u32>(skin[i].normal[k]);
    }
}
