struct BoxData { values: array<f32, 14> }
@group(0) @binding(0) var<storage, read> source: array<BoxData>;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read> args: array<u32>;
@group(0) @binding(3) var<storage, read_write> destination: array<BoxData>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= args[1]) { return; }
    destination[i] = source[indices[i]];
}
