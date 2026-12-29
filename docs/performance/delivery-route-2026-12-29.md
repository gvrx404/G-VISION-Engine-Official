# Delivery route profile — 2026-12-29

Measured with `tools/bench/measure_delivery_route.ps1` on four successful runs of the native delivery route. Each run completed delivery in 247 render samples over 31,595 fixed simulation ticks, after 15 warmup samples.

## Machine

- CPU: AMD Ryzen 5 7600X, 6 cores / 12 logical processors
- GPU: NVIDIA GeForce RTX 3050, driver 32.0.16.2147
- Render target: 1920 × 1080
- Workload: `delivery-slice-native-v1`

## Timings

| Measurement | p50 range | p95 range | Maximum range |
| --- | ---: | ---: | ---: |
| Fixed simulation tick | 0.0085–0.0086 ms | 0.0119–0.0125 ms | 0.1140–0.1323 ms |
| CPU render submission | 0.0880–0.0925 ms | 0.1155–0.1546 ms | 0.1506–0.2433 ms |
| GPU render pass | 0.5642–0.5652 ms | 0.7956–0.8038 ms | 0.9492–0.9841 ms |

## Memory

- Process peak working set range: 204,398,592–205,279,232 bytes
- Peak sampled private bytes range: 412,000,256–413,261,824 bytes, sampled every 50 ms
- Renderer tracked GPU payload: 95,051,260 bytes
- Offscreen color target: 8,294,400 bytes
- Renderer tracked CPU payload: 262,629 bytes

Each reported timing is below the 16.6 ms budget, but the GPU value measures render-pass timestamps and CPU submission is measured separately. This profile does not measure complete interactive frame time or certify 60 FPS. Renderer payload excludes driver allocations. These are four local runs; other concurrent workloads may affect memory sampling.

The dedicated GPU workflow compares fixed-tick, CPU submission and GPU-pass p95/max values, plus process and renderer memory, against a baseline built from these four runs. Its regression gate uses a 1.5× ratio and requires the RTX 3050 adapter and delivery workload to match.
