# Volumetric height fog

`ForwardRenderer::set_volumetric_fog` enables a depth-limited, 24-step
single-scattering integration over opaque geometry. Density decays
exponentially above the configured base height. The Henyey–Greenstein
phase function controls directional scattering.

When the single directional shadow map is active, shadow sampling modulates
sunlight along the ray to produce light shafts. With cascaded shadows enabled,
the fog currently uses unshadowed sunlight. Ambient scattering remains in
shadowed regions. The composite preserves the HDR attachment's coverage alpha.

The implementation assumes a perspective camera. Background pixels and
transparent sprites are outside the current fog integration. It has no
temporal reprojection or multiple scattering.

The GPU test `volumetric_fog_changes_geometry_and_preserves_background`
checks the composite, invalid settings and restoration after disabling fog.
