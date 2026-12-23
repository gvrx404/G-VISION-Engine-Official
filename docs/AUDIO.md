# Audio runtime

The `gv-audio` crate mixes PCM clips, spatial voices and routed buses into stereo output. WAVE decoding accepts a frame limit to bound allocation.

On Windows, enable `device-output` to use the CPAL output stream. The example lists device names or plays a short tone.

```powershell
cargo run --locked -p gv-audio --features device-output --example device_playback -- --list
cargo run --locked -p gv-audio --features device-output --example device_playback
cargo run --locked -p gv-audio --features device-output --example device_playback -- "Device name"
```

`DeviceOutput::open_named` requires a unique exact name. Keep mixer locks short because callback contention produces silence. `error_count` includes stream errors and lock misses. Reopening a disconnected device is currently the caller's responsibility.

`DeviceOutput::switch_device` retains the mixer and voices while switching to a device supporting the current mixer sample rate. Passing `None` selects the system default. A failed stream start attempts to resume the previous stream.

`has_stream_error` reports a CPAL stream error. The affected callback outputs silence until the caller switches devices. Switching after an error skips pausing the failed stream.

To audition a local WAVE file in Studio, run `cargo run --locked -p gv-editor --features audio --bin gv-studio` on Windows. Open Audio, enter the file path and select Load. Playback, pause, stop and volume controls are available in the panel.

You can also drop a WAVE file onto Studio to open it in Audio audition. Loading a dropped file does not start playback automatically.

The source-frame slider seeks during playback or sets the starting position before Play.

Use Refresh devices to list Windows outputs and Apply output to switch. After a stream error, select an output and apply it to retry while retaining mixer state.
