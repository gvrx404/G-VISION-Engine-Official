@group(0) @binding(0) var<storage, read> visible: array<u32>;

struct Vertex {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec3<f32>,
}

@vertex fn vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Vertex {
    let id = visible[instance];
    let center = vec2<f32>(
        (f32(id % 1001u) + 0.5) / 1001.0 * 1.96 - 0.98,
        (f32(id / 1001u) + 0.5) / 1000.0 * 1.96 - 0.98);
    let corners = array<vec2<f32>, 3>(vec2<f32>(-0.0008, -0.0008),
        vec2<f32>(0.0008, -0.0008), vec2<f32>(0.0, 0.0008));
    let color = vec3<f32>(0.3 + 0.7 * f32(id % 17u) / 16.0, 0.7, 0.9);
    return Vertex(vec4<f32>(center + corners[vertex], 0.5, 1.0), color);
}

@fragment fn fs(input: Vertex) -> @location(0) vec4<f32> {
    return vec4<f32>(input.color, 1.0);
}
