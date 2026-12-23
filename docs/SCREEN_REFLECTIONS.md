# Screen-space reflections

Enable `ForwardRenderer::set_screen_reflections(Some(ReflectionConfig::default()))`.
Passing `None` disables the pass. Configuration validates maximum distance,
surface thickness, strength and maximum roughness.

The opaque geometry pass writes octahedral world normals, roughness and
metallic values to an additional RGBA16F attachment. The compute pass
reconstructs view positions from depth, marches reflected rays, refines
candidate hits and fades at screen edges and distance limits. The resolve
blends the visible HDR hit color using a Fresnel and roughness weight.
Local probes and the global environment remain available for misses.

## Limits

This is a single-frame screen-space approximation. Off-screen and occluded
geometry cannot be reflected. Thin geometry and depth discontinuities can
produce missed hits or artifacts. The reflection is blended with the full
shaded color and does not replace a separately stored specular term. Sprites
do not supply surface data. The surface attachment is allocated even when
reflections are disabled.

## Verification

Run `cargo test --locked -p gv-render-wgpu floor_reflects_visible_wall -- --ignored`
on a GPU adapter. The test renders a synthetic floor and wall, then checks
reflection output through GPU readback.
