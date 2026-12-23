struct BoxData { values: array<f32, 14> }
@group(0) @binding(0) var<storage, read> source: array<BoxData>;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read> args: array<u32>;
@group(0) @binding(3) var<storage, read_write> near_boxes: array<BoxData>;
@group(0) @binding(4) var<storage, read_write> far_boxes: array<BoxData>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let capacity = arrayLength(&indices) / 2u;
    if (i < args[1]) { near_boxes[i] = source[indices[i]]; }
    if (i < args[5]) { far_boxes[i] = source[indices[capacity + i]]; }
}
