struct Bounds { lo: vec4<f32>, hi: vec4<f32> }
struct Params {
    camera_near: vec4<f32>, far2: f32, capacity: u32, flags: u32, pad: u32,
    view_projection: mat4x4<f32>, scale: vec4<f32>,
}
struct DrawArgs { vertices: u32, instances: atomic<u32>, first_vertex: u32, first_instance: u32 }
@group(0) @binding(0) var<storage, read> bounds: array<Bounds>;
@group(0) @binding(1) var<storage, read> candidates: array<u32>;
@group(0) @binding(2) var<storage, read> input_args: array<u32>;
@group(0) @binding(3) var<storage, read_write> indices: array<u32>;
@group(0) @binding(4) var<storage, read_write> args: array<DrawArgs, 2>;
@group(0) @binding(5) var<storage, read_write> previous: array<u32>;
@group(0) @binding(6) var<uniform> params: Params;

// Vertical projected radius of a sphere, including off-axis perspective.
fn projected_sphere_pixels(vp: mat4x4f, center: vec3f, radius: f32, half_height: f32) -> f32 {
    let clip = vp * vec4f(center, 1.);
    let a = vec3f(vp[0].y, vp[1].y, vp[2].y);
    let b = vec3f(vp[0].w, vp[1].w, vp[2].w);
    let aa = dot(a, a);
    let bb = dot(b, b);
    let ab = dot(a, b);
    let denominator = clip.w * clip.w - radius * radius * bb;
    if denominator <= 0.00000001 { return 1e10; }
    let v = clip.w * a - clip.y * b;
    let discriminant = dot(v, v) - radius * radius * max(aa * bb - ab * ab, 0.);
    return radius * sqrt(max(discriminant, 0.)) / denominator * half_height;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= input_args[1]) { return; }
    let index = candidates[id.x];
    let box = bounds[index];
    var lod = 0u;
    var overlap = false;
    if (box.lo.w != 0.0) {
        let center = (box.lo.xyz + box.hi.xyz) * 0.5;
        let screen = (params.flags & 2u) != 0u;
        var metric2 = 0.;
        var near_plane = false;
        if screen {
            // Bounds enclose a quad with half-extent sqrt(2) times the sphere radius.
            let radius = (box.hi.x - box.lo.x) * 0.35355339;
            let clip = params.view_projection * vec4f(center, 1.);
            let row_z = vec3f(params.view_projection[0].z, params.view_projection[1].z, params.view_projection[2].z);
            near_plane = clip.w <= 0. || clip.z <= radius * length(row_z);
            let pixels = projected_sphere_pixels(params.view_projection, center, radius, params.scale.x);
            metric2 = pixels * pixels;
        } else {
            let delta = center - params.camera_near.xyz;
            metric2 = dot(delta, delta);
        }
        lod = previous[index];
        if screen {
            if metric2 > params.far2 { lod = 0u; }
            if metric2 < params.camera_near.w { lod = 1u; }
            overlap = (params.flags & 1u) != 0u && metric2 > params.camera_near.w && metric2 < params.far2 && !near_plane;
            if (params.flags & 1u) != 0u {
                if metric2 <= params.camera_near.w { lod = 1u; }
                if metric2 >= params.far2 { lod = 0u; }
            }
            if near_plane { lod = 0u; overlap = false; }
        } else {
            overlap = (params.flags & 1u) != 0u && metric2 > params.camera_near.w && metric2 < params.far2;
            if metric2 < params.camera_near.w { lod = 0u; }
            if metric2 > params.far2 { lod = 1u; }
            if (params.flags & 1u) != 0u {
                if metric2 <= params.camera_near.w { lod = 0u; }
                if metric2 >= params.far2 { lod = 1u; }
            }
        }
    }
    previous[index] = lod;
    let slot = atomicAdd(&args[lod].instances, 1u);
    indices[lod * params.capacity + slot] = index;
    if overlap {
        let other = 1u - lod;
        let other_slot = atomicAdd(&args[other].instances, 1u);
        indices[other * params.capacity + other_slot] = index;
    }
}
