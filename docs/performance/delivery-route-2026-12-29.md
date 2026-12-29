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
- Peak sampled private bytes range: 412,000,256–413,204,480 bytes, sampled every 50 ms
- Renderer tracked GPU payload: 95,051,260 bytes
- Offscreen color target: 8,294,400 bytes
- Renderer tracked CPU payload: 262,629 bytes

Each reported timing is below the 16.6 ms budget, but the GPU value measures render-pass timestamps and CPU submission is measured separately. This profile does not measure complete interactive frame time or certify 60 FPS. Renderer payload excludes driver allocations. These are four local runs; other concurrent workloads may affect memory sampling.

The dedicated GPU workflow compares fixed-tick, CPU submission and GPU-pass p95/max values, plus process and renderer memory, against a baseline built from these four runs. Its regression gate uses a 1.5× ratio and requires the RTX 3050 adapter and delivery workload to match.

## Follow-up sample

A separate four-run follow-up batch was recorded after renderer payload accounting began including the skin transfer offset buffer. All runs completed delivery with the same route, resolution, adapter and sample count. Per-run timings and memory are stored in [the follow-up JSON](../../benchmarks/results/delivery-route-rtx3050-followups-2026-12-29.json). These samples are not part of the four-run regression baseline.

| Measurement | p50 range | p95 range | Maximum range |
| --- | ---: | ---: | ---: |
| Fixed simulation tick | 0.0085–0.0087 ms | 0.0122–0.0127 ms | 0.1097–0.1892 ms |
| CPU render submission | 0.0876–0.0905 ms | 0.1242–0.1301 ms | 0.1862–0.2833 ms |
| GPU render pass | 0.5622–0.5663 ms | 0.7946–0.8243 ms | 0.9492–0.9544 ms |

Across the four follow-ups, peak process working set ranged from 204,660,736–204,996,608 bytes and peak sampled private bytes ranged from 412,073,984–413,687,808 bytes. Renderer tracked GPU payload stayed at 95,051,264 bytes and renderer tracked CPU payload stayed at 262,629 bytes.
