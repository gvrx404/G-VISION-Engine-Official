struct ExposureParams {
    limits: vec4f,
    meter: vec4f,
}
@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> histogram: array<atomic<u32>, 256>;
@group(0) @binding(2) var<storage, read_write> state: vec4f;
@group(0) @binding(3) var<uniform> params: ExposureParams;
const LOG_MIN: f32 = -12.;
const LOG_MAX: f32 = 16.;
var<workgroup> local_histogram: array<atomic<u32>, 256>;

@compute @workgroup_size(16, 16)
fn build_histogram(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) local: u32) {
    atomicStore(&local_histogram[local], 0u);
    workgroupBarrier();
    let size = textureDimensions(hdr);
    if all(id.xy < size) {
        let pixel = textureLoad(hdr, vec2i(id.xy), 0);
        // Background pixels do not contribute to scene metering.
        if pixel.a > 0. {
            let luminance = max(dot(pixel.rgb, vec3f(0.2126, 0.7152, 0.0722)), exp2(LOG_MIN));
            let value = clamp((log2(luminance) - LOG_MIN) / (LOG_MAX - LOG_MIN), 0., 0.999999);
            atomicAdd(&local_histogram[u32(value * 256.)], 1u);
        }
    }
    workgroupBarrier();
    let count = atomicLoad(&local_histogram[local]);
    if count > 0u { atomicAdd(&histogram[local], count); }
}

@compute @workgroup_size(1)
fn adapt() {
    var total = 0u;
    for (var i = 0u; i < 256u; i++) { total += atomicLoad(&histogram[i]); }
    if total == 0u { return; }
    let low = f32(total) * params.meter.y;
    let high = f32(total) * params.meter.z;
    var cursor = 0.;
    var weighted = 0.;
    var weight = 0.;
    for (var i = 0u; i < 256u; i++) {
        let next = cursor + f32(atomicLoad(&histogram[i]));
        let count = max(min(next, high) - max(cursor, low), 0.);
        let log_luminance = LOG_MIN + (f32(i) + 0.5) * (LOG_MAX - LOG_MIN) / 256.;
        weighted += count * log_luminance;
        weight += count;
        cursor = next;
    }
    if weight <= 0. { return; }
    let desired_ev = clamp(log2(params.meter.x) - weighted / weight, params.limits.x, params.limits.y);
    let speed = select(params.limits.w, params.limits.z, desired_ev > state.y);
    let blend = 1. - exp(-speed * params.meter.w);
    let ev = mix(state.y, desired_ev, blend);
    state = vec4f(exp2(ev), ev, f32(total), desired_ev);
}
