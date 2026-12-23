# Color grading

Use `ForwardRenderer::set_color_grade(Some(ColorGrade { ..Default::default() }))` to grade linear HDR colors after exposure and before tone mapping.

The grade provides RGB slope, offset and power controls followed by luminance-based saturation. Passing `None` restores the ungraded output. Values are validated before the GPU parameters are updated.

## Verification

The ignored forward GPU integration test checks grayscale output, invalid settings and reset. Set `GV_COLOR_GRADE=1` when running the release `gpu_benchmark` example to measure the grading path.
