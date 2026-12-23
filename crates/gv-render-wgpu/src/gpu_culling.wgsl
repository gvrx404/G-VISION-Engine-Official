struct Bounds { lo: vec4<f32>, hi: vec4<f32> }
struct Params { matrix: mat4x4<f32>, count: u32, pad0: u32, pad1: u32, pad2: u32 }
struct DrawArgs { vertices: u32, instances: atomic<u32>, first_vertex: u32, first_instance: u32 }
@group(0) @binding(0) var<storage, read> bounds: array<Bounds>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> visible: array<u32>;
@group(0) @binding(3) var<storage, read_write> args: DrawArgs;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= params.count) { return; }
    let box = bounds[i];
    if (box.lo.w != 0.0) {
        // Clip-space planes expressed in the bounds' coordinate system.
        let rows = transpose(params.matrix);
        var planes = array<vec4<f32>, 6>(
            rows[3] + rows[0], rows[3] - rows[0],
            rows[3] + rows[1], rows[3] - rows[1],
            rows[2], rows[3] - rows[2]);
        for (var plane = 0u; plane < 6u; plane++) {
            let p = planes[plane];
            let positive = select(box.lo.xyz, box.hi.xyz, p.xyz >= vec3<f32>(0.0));
            let distance = dot(p.xyz, positive) + p.w;
            // Retain boxes near a plane to cover floating-point rounding.
            let error = 0.000001 * max(1.0, dot(abs(p.xyz), abs(positive)) + abs(p.w));
            if (distance < -error) { return; }
        }
    }
    let slot = atomicAdd(&args.instances, 1u);
    visible[slot] = i;
}
