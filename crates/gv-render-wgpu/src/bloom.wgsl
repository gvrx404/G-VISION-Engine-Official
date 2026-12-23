@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> params: vec4f;

@compute @workgroup_size(8, 8)
fn extract(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(destination);
    if any(id.xy >= size) { return; }
    let source_size = textureDimensions(source);
    var color = vec3f(0.);
    var count = 0.;
    for (var y = 0u; y < 2u; y++) {
        for (var x = 0u; x < 2u; x++) {
            let p = id.xy * 2u + vec2u(x, y);
            if all(p < source_size) {
                let sample = textureLoad(source, vec2i(p), 0);
                color += sample.rgb * sample.a;
                count += 1.;
            }
        }
    }
    color /= max(count, 1.);
    let brightness = max(max(color.r, color.g), color.b);
    let knee = max(params.y, 0.0001);
    let soft = clamp(brightness - params.x + knee, 0., 2. * knee);
    let contribution = max(brightness - params.x, soft * soft / (4. * knee)) / max(brightness, 0.0001);
    textureStore(destination, vec2i(id.xy), vec4f(color * contribution, 1.));
}

fn blur(pixel: vec2i, axis: vec2i) -> vec3f {
    let hi = vec2i(textureDimensions(source)) - vec2i(1);
    let weights = array<f32, 5>(0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    var color = textureLoad(source, clamp(pixel, vec2i(0), hi), 0).rgb * weights[0];
    for (var i = 1; i < 5; i++) {
        color += (textureLoad(source, clamp(pixel + axis * i, vec2i(0), hi), 0).rgb
            + textureLoad(source, clamp(pixel - axis * i, vec2i(0), hi), 0).rgb) * weights[i];
    }
    return color;
}

@compute @workgroup_size(8, 8)
fn horizontal(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= textureDimensions(destination)) { return; }
    textureStore(destination, vec2i(id.xy), vec4f(blur(vec2i(id.xy), vec2i(1, 0)), 1.));
}

@compute @workgroup_size(8, 8)
fn vertical(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= textureDimensions(destination)) { return; }
    textureStore(destination, vec2i(id.xy), vec4f(blur(vec2i(id.xy), vec2i(0, 1)), 1.));
}
