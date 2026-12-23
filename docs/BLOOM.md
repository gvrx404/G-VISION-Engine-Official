# HDR bloom

Enable `ForwardRenderer::set_bloom(Some(BloomConfig::default()))` to add a soft-threshold bloom before tone mapping. Set the threshold, knee and intensity through `BloomConfig`. Passing `None` disables the effect.

The GPU extracts bright scene pixels at half resolution and applies horizontal and vertical Gaussian blur. The result is sampled during tone mapping. Background pixels are excluded from extraction. Automatic exposure meters the original scene before bloom.

## Verification

The ignored forward GPU integration test checks bloom spill, invalid settings, resize and reset. Set `GV_BLOOM=1` when running the release `gpu_benchmark` example to include bloom in the frame timing.
