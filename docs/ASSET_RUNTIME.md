# Asset Runtime Memory

`gv-assets::cache::AssetCache` keeps decoded payload bytes in `Arc<[u8]>` values.
Its resident budget limits bytes in the cache. An optional total budget also
counts replaced payloads that remain alive through external handles. Payload
accounting excludes allocator and map overhead.

Use `get_recent` or the `acquire_many` methods when a consumer needs to affect
least-recently-used ordering. Plain `get` is intentionally neutral. Call
`evict_lru` to trim unpinned entries, or `set_budgets` to update both limits and
trim immediately. `apply_load_with_lru_eviction` admits a completed dependency
load by evicting unpinned least-recently-used entries; callers can protect IDs.
The reload controller protects the active root dependency chain during
admission. Live handles remain pinned automatically. If a batch cannot fit, it
leaves resident entries in place. `AssetLoadReport` returns the eviction and
changed-entry counts with a post-admission memory snapshot. `AssetTrim` reports
resident and retired payload bytes and any remaining budget excess.
`AssetCache::stats` exposes live totals together with resident, pinned and
retired payload bytes. `ReloadController::last_load_report` exposes the latest
published reload's changed and evicted entry counts and its post-load memory
snapshot for runtime diagnostics.
Retired byte metrics exclude weak allocations whose final external handle has
already been dropped; `collect_retired` separately removes that dead bookkeeping.

Run the resident budget benchmark with:

```powershell
cargo run --locked --release -p gv-assets --example asset_cache_budget_benchmark
```

The [RTX 3050 result](../benchmarks/results/asset-cache-budget-rtx3050.json)
loaded 1,024 payloads of 16 KiB each, then trimmed 16 MiB of resident data to a
4 MiB budget. It evicted 768 unpinned entries and retained 32 pinned handles
(512 KiB). The measured trim p50 was 0.620 ms across seven local runs; the
largest recorded trim took 0.663 ms. The run reached the budget with no excess.
The admission scenario started at 4 MiB, added 32 more 16 KiB payloads, and
evicted 32 older unpinned assets to remain at 4 MiB and reported all 32 as changed. It preserved the explicitly
protected entry and all 32 pinned handles; admission p50 was 0.180 ms. A fully
pinned cache rejected an additional batch without evicting entries or advancing
its generation. Retired accounting reported 16 KiB while an old handle was live
and zero immediately after it was dropped. A pinned hot-reload replacement
evicted one unpinned payload to stay within the combined resident-plus-retired
limit; when that other asset was protected, the replacement was rejected
without changing the cache. The snapshot reported 16 KiB over budget while
both old and current payload handles were live, then zero excess after they
were dropped.
These timings describe a small CPU cache workload, not whole-process memory or
asset decode latency.

A later seven-run repeat is stored under `repeat_observation` in the same JSON
file. It measured 0.649 ms trim p50 and 0.185 ms admission p50, with no budget
excess and the protected-entry, atomic-rejection, and unchanged-reload checks
still passing. Timing varied between runs; the repeat is recorded as another
observation rather than a speedup claim.
