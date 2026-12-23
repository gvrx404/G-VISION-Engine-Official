# Screen-space ambient occlusion

Enable `ForwardRenderer::set_ambient_occlusion(Some(AmbientOcclusionConfig::default()))`.
Radius is measured in view-space units. Strength controls the final
occlusion and bias is an angular offset in radians.

The compute pass reads the opaque surface normals and depth. It samples four
slices on both sides, estimates horizon angles and integrates the visible
normal hemisphere. The projected sample radius is capped at 96 pixels.
Passing `None` disables the pass.

## Limits

This is a screen-space approximation. Hidden and off-screen geometry cannot
contribute. The current composite affects the full shaded scene, including
direct lighting. Separate indirect-light occlusion remains open.

## Verification

The ignored forward GPU test checks nearby darkening, invalid settings and
reset. Set `GV_AO=1` when running the release `gpu_benchmark` example to include
the pass in frame timing.
