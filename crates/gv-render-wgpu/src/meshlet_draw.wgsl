struct Camera { matrix: mat4x4<f32>, max_triangles: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> clusters: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> triangles: array<u32>;
@group(0) @binding(3) var<storage, read> visible: array<u32>;
@group(0) @binding(4) var<uniform> camera: Camera;

struct Vertex { @builtin(position) clip: vec4<f32>, @location(0) color: vec3<f32> }
@vertex fn vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Vertex {
    let cluster = clusters[visible[instance]];
    if (vertex >= cluster.y * 3u) { return Vertex(vec4<f32>(2., 2., 2., 1.), vec3<f32>(0.)); }
    let index = triangles[cluster.x + vertex];
    let p = positions[index];
    return Vertex(camera.matrix * p, vec3<f32>(0.4, 0.7, 0.9));
}
@fragment fn fs(input: Vertex) -> @location(0) vec4<f32> { return vec4<f32>(input.color, 1.); }
