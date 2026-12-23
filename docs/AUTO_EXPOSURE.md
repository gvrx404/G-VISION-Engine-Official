# Automatic exposure

Enable `ForwardRenderer::set_auto_exposure(Some(AutoExposureConfig::default()))` to meter the HDR scene. Supply the elapsed frame time through `set_exposure_delta_seconds`. The default time step is 1/60 second.

The GPU builds a 256-bin log-luminance histogram, trims the configured percentiles and adapts the exposure offset exponentially. Background pixels are excluded. An empty frame preserves the previous exposure. Manual exposure compensation remains an additional offset.

The default limits are minus eight to plus eight stops. Brightening and darkening rates are expressed in inverse seconds. Passing `None` resets the adapted multiplier to one.

## Verification

Run `cargo test --locked -p gv-render-wgpu histogram_adapts_and_preserves_empty_frames -- --ignored --test-threads=1` on a GPU. The test checks a nonaligned image size, temporal adaptation, empty frames and invalid settings. The forward integration test verifies tonemapping and reset.

Set `GV_AUTO_EXPOSURE=1` for the release `gpu_benchmark` example to include histogram and adaptation passes in frame timing. The histogram uses a fixed log-luminance range from minus 12 to plus 16 stops.
