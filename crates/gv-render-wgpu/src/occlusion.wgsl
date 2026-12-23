struct Bounds { lo: vec4<f32>, hi: vec4<f32> }
struct Params { matrix: mat4x4<f32>, epsilon: f32, width: u32, height: u32, scale: u32 }
struct DrawArgs { vertices: u32, instances: atomic<u32>, first_vertex: u32, first_instance: u32 }
@group(0) @binding(0) var<storage, read> bounds: array<Bounds>;
@group(0) @binding(1) var<storage, read> candidates: array<u32>;
@group(0) @binding(2) var<storage, read> input_args: array<u32>;
@group(0) @binding(3) var<storage, read_write> visible: array<u32>;
@group(0) @binding(4) var<storage, read_write> args: DrawArgs;
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var depth: texture_2d<f32>;

fn occluded(box: Bounds) -> bool {
    if (box.lo.w == 0.0) { return false; }
    var lo = vec2<f32>(1.0);
    var hi = vec2<f32>(-1.0);
    var nearest = 1.0;
    for (var x = 0u; x < 2u; x++) {
        for (var y = 0u; y < 2u; y++) {
            for (var z = 0u; z < 2u; z++) {
                let p = params.matrix * vec4<f32>(
                    select(box.lo.x, box.hi.x, x == 1u),
                    select(box.lo.y, box.hi.y, y == 1u),
                    select(box.lo.z, box.hi.z, z == 1u), 1.0);
                if (p.w <= 0.0001 || p.z <= 0.0) { return false; }
                let ndc = p.xyz / p.w;
                lo = min(lo, ndc.xy);
                hi = max(hi, ndc.xy);
                nearest = min(nearest, ndc.z);
            }
        }
    }
    if (any(lo < vec2<f32>(-1.0)) || any(hi > vec2<f32>(1.0))) { return false; }
    let size = vec2<f32>(f32(params.width), f32(params.height)) / f32(params.scale);
    let a = vec2<f32>(lo.x * 0.5 + 0.5, 0.5 - hi.y * 0.5) * size;
    let b = vec2<f32>(hi.x * 0.5 + 0.5, 0.5 - lo.y * 0.5) * size;
    let limit = vec2<i32>(textureDimensions(depth)) - vec2<i32>(1);
    let first = clamp(vec2<i32>(floor(a)), vec2<i32>(0), limit);
    let last = clamp(vec2<i32>(floor(b)), vec2<i32>(0), limit);
    let extent = last - first + vec2<i32>(1);
    // Large rectangles remain visible until a coarser level is selected.
    if (extent.x * extent.y > 64) { return false; }
    var farthest = 0.0;
    for (var y = first.y; y <= last.y; y++) {
        for (var x = first.x; x <= last.x; x++) {
            farthest = max(farthest, textureLoad(depth, vec2<i32>(x, y), 0).r);
        }
    }
    return nearest > farthest + params.epsilon;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= input_args[1]) { return; }
    let candidate = candidates[id.x];
    if (!occluded(bounds[candidate])) {
        let slot = atomicAdd(&args.instances, 1u);
        visible[slot] = candidate;
    }
}
