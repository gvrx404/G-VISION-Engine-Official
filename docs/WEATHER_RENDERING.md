# Weather rendering

The forward renderer supports a procedural cloud layer, global wetness and
camera-local precipitation. Enable an atmosphere before calling
`set_volumetric_clouds`. Set cloud advection time with `set_cloud_time`.
The cloud pass raymarches 32 steps through a world-space noise field and
composites over the sky. It currently excludes clouds in front of geometry
and uses a separate ping-pong history for temporal reprojection. Reprojection
uses the cloud layer midpoint and wind displacement. History is bounded
against the current sample and reset on resize, configuration changes or
time jumps above one second. This approximation can ghost at cloud edges.

`update_precipitation` generates deterministic rain streaks and snow
billboards in a camera-local volume using `gv_render::precipitation`.
It replaces the sprite batch. Use `upload_sprites` to supply a combined batch
when other sprites are needed. Particles wrap at volume boundaries.

`set_surface_wetness` darkens opaque albedo and reduces mesh roughness.
The effect is global and does not yet include puddle masks or accumulation.
A network weather sample can drive wetness with `sample.wetness / 65535.0`,
and precipitation and snow fraction with the same normalization.

See [weather state](WEATHER_STATE.md), [atmosphere](ATMOSPHERE.md) and
[volumetric fog](VOLUMETRIC_FOG.md) for scope and limits.
