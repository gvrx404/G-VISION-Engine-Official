# Atmosphere reference

The CPU reference in `gv_render::atmosphere` integrates single Rayleigh and
Mie scattering through a spherical atmosphere. Distances are meters and
scattering coefficients are inverse meters. The default solar irradiance is
normalized to one. The observer is on the local up axis, with directions in
east/up/north coordinates.

`sun_direction` accepts latitude, solar declination and local solar hour.
The cycle wraps at 24 hours. It omits atmospheric refraction and geographic
time corrections. `sky_radiance` clips rays against the planet and atmosphere
and accounts for solar occlusion by the planet. `sky_panorama` produces
linear HDR equirectangular pixels.

Run `cargo run --locked --release -p gv-render --example atmosphere_sweep`
for the deterministic 24-hour CPU sweep. The reference excludes multiple
scattering, ozone absorption, ground bounce and the solar disk.

The forward renderer exposes `set_atmosphere` for a CPU-baked HDR panorama.
A depth-tested background pass samples the panorama in world space. The scene
sun light remains independently configurable. Reconfiguring the atmosphere
rebuilds the panorama, so this path is intended for infrequent changes.

## Time of day

`set_atmosphere_cycle` bakes 2 to 48 evenly spaced solar hours into a
texture array. `set_solar_hour` interpolates adjacent layers and wraps at
midnight without rebaking. Interpolation approximates the scattering solution.
More samples improve twilight detail at the cost of bake time and upload
bandwidth. The fixed GPU allocation is 48 layers of 128 by 64 RGBA16F.

The GPU test `atmosphere_background_tracks_sun_and_preserves_geometry` verifies
that the background changes with the sun and leaves opaque geometry intact.
The `solar_cycle_interpolates_and_wraps` test checks a baked endpoint against
a static bake and verifies continuity across midnight.

`set_solar_time` updates the sky and direct scene sunlight using the latitude
and declination of the configured cycle. Its horizon fade and warm color
transition approximate ground-level sunlight.

The GPU test `solar_day_sweep_is_continuous` samples a fixed sky view every
five minutes for 24 hours and checks the midnight wrap. It covers the sky
background. Full scene and weather combinations require additional visual tests.

The GPU test `weather_scene_day_sweep` also samples a fixed scene with
sunlight, clouds, fog and wetness every five minutes. Its cloud wind is zero
and it excludes precipitation. Further moving-camera and animated-weather
coverage is needed.
