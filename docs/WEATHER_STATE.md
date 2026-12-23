# Global weather state

`gv_net::weather::WeatherTransition` represents an authoritative transition
with a start tick, duration, procedural seed and two quantized samples.
Clients evaluate the transition at the server tick using integer smoothstep.
Late joiners can evaluate a snapshot directly.

The version 1 wire format is 49 bytes in little-endian order. It contains
one version byte, an eight-byte start tick, four-byte duration and seed,
and two 16-byte samples. Each sample stores cloud coverage, fog, precipitation,
snow fraction and wetness as unsigned normalized 16-bit values. Wind east
and north use signed centimeters per second. Temperature uses signed
hundredths of a degree Celsius.

A zero-duration transition changes at its start tick. Unknown versions and
incorrect payload sizes are rejected. The transport and authority checks
remain the caller's responsibility. Weather rendering can consume the
evaluated sample and seed.

Run `cargo run --locked -p gv-render-wgpu --example weather_preview` to
exercise the network payload through the forward renderer for 121 ticks.
The example maps quantized weather into cloud coverage, wind, fog, wetness
and precipitation. It renders headlessly and requires a compatible GPU.
Cloud history is retained for small weather changes.
