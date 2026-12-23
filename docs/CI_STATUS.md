# CI status

The repository is public. On 2026-12-20, the [cross-platform CI run](https://github.com/gvrx404/G-VISION-Engine-Official/actions/runs/50650867473), [CPU benchmark](https://github.com/gvrx404/G-VISION-Engine-Official/actions/runs/50650867566) and [progress publisher](https://github.com/gvrx404/G-VISION-Engine-Official/actions/runs/50650867458) completed successfully.

Earlier private-repository runs could not start because GitHub reported an account payment or spending-limit restriction. The old red entries remain in the Actions history. The [successful Pages deployment](https://github.com/gvrx404/G-VISION-Engine-Official/actions/runs/50650530225) published the [live dashboard](https://gvrx404.github.io/G-VISION-Engine-Official/progress.html).

## Local verification

Windows workspace formatting, Clippy, tests, benchmark Python tests, switchyard tests and native navigation tests have also passed. GPU tests run separately on an RTX 3050. Hosted GPU benchmarking requires the configured dedicated runner.

Local progress generation uses `python tools/progress/render_status.py` and `python tools/progress/build_site.py`. The progress workflow publishes the generated page to GitHub Pages after pushes to main.

Hosted CPU traversal compares p50, p95 and p99 against the stored baseline. The hosted job allows the greater of twice the baseline or a 0.005 ms increase to account for microsecond-scale timing noise. The hosted job runs the CPU workload three times and compares the median of each run's percentiles. Reports retain all frame samples, measured ratios and limits. Dedicated GPU comparisons keep their existing thresholds. New pushes cancel superseded CI and benchmark runs for the same ref.
