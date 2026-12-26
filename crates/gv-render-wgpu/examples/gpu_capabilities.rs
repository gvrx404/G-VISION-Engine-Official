use gv_render_wgpu::{GpuCapabilities, GpuContext};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuContext::headless()?;
    print_report(&gpu.capabilities());
    Ok(())
}

fn print_report(capabilities: &GpuCapabilities) {
    let adapter = &capabilities.adapter;
    let limits = &capabilities.limits;
    println!("GPU adapter capability report");
    println!("Adapter: {}", adapter.name);
    println!("Backend: {:?}", adapter.backend);
    println!("Device type: {:?}", adapter.device_type);
    println!("Driver: {} {}", adapter.driver, adapter.driver_info);
    println!(
        "Limits: max 2D texture {} px; max buffer {}; max storage binding {}; bind groups {}",
        limits.max_texture_dimension_2d,
        limits.max_buffer_size,
        limits.max_storage_buffer_binding_size,
        limits.max_bind_groups
    );
    for (name, feature) in [
        ("timestamp-query", wgpu::Features::TIMESTAMP_QUERY),
        ("BC texture compression", wgpu::Features::TEXTURE_COMPRESSION_BC),
        ("16-bit float shaders", wgpu::Features::SHADER_F16),
    ] {
        println!(
            "{name}: adapter {}, device {}",
            if capabilities.supported_features.contains(feature) { "supports" } else { "does not support" },
            if capabilities.enabled_features.contains(feature) { "enabled" } else { "not enabled" }
        );
    }
}
