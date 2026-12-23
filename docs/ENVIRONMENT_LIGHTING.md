# Environment lighting

The mesh forward path supports a baked HDR environment. The CPU baker accepts a function mapping unit directions to nonnegative linear RGB radiance. It produces a GGX-prefiltered cube mip chain, cosine-convolved nine-coefficient diffuse spherical harmonics and a split-sum BRDF table.

Create an `EnvironmentBake` with `EnvironmentBake::from_fn` and pass it to `ForwardRenderer::set_environment`. The intensity multiplier ranges from zero to 1000. Passing `None` restores the default ambient approximation. The environment affects mesh shading. Box shading and the background retain their existing lighting.

The mesh shader uses Smith GGX masking and a BRDF-table energy compensation term for direct specular light. Environment lighting combines the prefiltered cube, diffuse irradiance and a multiple-scattering approximation. The default BRDF table is available even when no environment is selected.

## Verification

Run `cargo test --locked -p gv-render environment` for the white-furnace and input validation tests.

Run `cargo run --locked --release -q -p gv-render-wgpu --example environment_lighting -- spheres.png` to render three roughness levels and write a PNG. The example reports bake and synchronized frame timings. The ignored GPU integration test checks environment intensity and invalid input handling.

## Limits

The reference bake runs on the CPU. Cube resolution is capped at 128 pixels per face and the sample count ranges from 16 to 4096. Diffuse SH can lose small, high-frequency features. The global environment and local reflection probes use CPU-provided bakes. Screen-space reflections remain open.

## Local reflection probes

Use `ForwardRenderer::set_reflection_probes` with up to four baked
`ReflectionProbe` values. Each probe has an axis-aligned influence volume,
a capture position, a smooth boundary fade and an intensity. Cubemaps in one
set must have the same face size. The shader box-projects the reflection ray,
blends overlapping probes and retains global lighting for uncovered weight.
An empty list restores global lighting. Changing the global environment
preserves the local probes.

The GPU uploads supplied bakes. Automatic scene capture, probe streaming and
dynamic recapture remain unimplemented. The forward mesh path supports probes.
The CPU reference and an ignored GPU readback test cover volume boundaries,
invalid updates and lighting changes. Run the GPU test with
`cargo test --locked -p gv-render-wgpu indexed_mesh_materials_render_and_update -- --ignored`.
