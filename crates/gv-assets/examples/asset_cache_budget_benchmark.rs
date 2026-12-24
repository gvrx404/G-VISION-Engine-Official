//! Measure LRU trimming of a resident asset payload cache.
use gv_assets::{cache::AssetCache, dependencies::DependencyLoad, AssetServer};
use std::{
    collections::{HashMap, HashSet},
    time::Instant,
};

const ASSETS: usize = 1024;
const PAYLOAD_BYTES: usize = 16 * 1024;
const RESIDENT_BUDGET: usize = 4 * 1024 * 1024;
const RUNS: usize = 7;
const ADMISSION_BASE_ASSETS: usize = 256;
const ADMISSION_NEW_ASSETS: usize = 32;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut server = AssetServer::default();
    let ids: Vec<_> = (0..ASSETS).map(|index| server.register(format!("benchmark/asset-{index:04}"))).collect();
    let mut elapsed_ms = Vec::with_capacity(RUNS);
    let mut final_stats = None;
    let mut final_evicted = 0;

    for _ in 0..RUNS {
        let mut cache = AssetCache::new(ASSETS * PAYLOAD_BYTES);
        let batch: HashMap<_, _> =
            ids.iter().enumerate().map(|(index, &id)| (id, vec![index as u8; PAYLOAD_BYTES])).collect();
        cache.replace_batch(batch)?;

        // Make the final 64 entries most-recently used and keep handles to 32.
        for &id in &ids[ASSETS - 64..] {
            let _ = cache.get_recent(id);
        }
        let pinned: Vec<_> = ids[ASSETS - 32..].iter().filter_map(|&id| cache.get_recent(id)).collect();

        let start = Instant::now();
        let trim = cache.set_budgets(RESIDENT_BUDGET, Some(RESIDENT_BUDGET));
        elapsed_ms.push(start.elapsed().as_secs_f64() * 1000.);
        if trim.over_budget != 0 || trim.resident_bytes > RESIDENT_BUDGET || trim.retired_bytes != 0 {
            return Err("asset cache did not trim to its configured budget".into());
        }
        final_evicted = trim.evicted;
        final_stats = Some(cache.stats());
        drop(pinned);
    }

    elapsed_ms.sort_unstable_by(f64::total_cmp);
    let percentile = |p: f64| elapsed_ms[((elapsed_ms.len() as f64 * p).ceil() as usize).saturating_sub(1)];
    let stats = final_stats.ok_or("no cache measurements")?;
    let mut admission_ms = Vec::with_capacity(RUNS);
    let mut admission_evicted = 0;
    let mut admission_stats = None;
    let mut protection_honored = false;
    for _ in 0..RUNS {
        let mut cache = AssetCache::with_total_budget(RESIDENT_BUDGET, RESIDENT_BUDGET);
        let initial: HashMap<_, _> = ids[..ADMISSION_BASE_ASSETS]
            .iter()
            .enumerate()
            .map(|(index, &id)| (id, vec![index as u8; PAYLOAD_BYTES]))
            .collect();
        cache.replace_batch(initial)?;
        let pinned: Vec<_> = ids[ADMISSION_BASE_ASSETS - 32..ADMISSION_BASE_ASSETS]
            .iter()
            .filter_map(|&id| cache.get_recent(id))
            .collect();
        let protected = HashSet::from([ids[0]]);
        let incoming: HashMap<_, _> = ids[ADMISSION_BASE_ASSETS..ADMISSION_BASE_ASSETS + ADMISSION_NEW_ASSETS]
            .iter()
            .enumerate()
            .map(|(index, &id)| (id, vec![index as u8; PAYLOAD_BYTES]))
            .collect();

        let start = Instant::now();
        let report = cache.apply_load_with_lru_eviction(DependencyLoad::Complete(incoming), &protected)?;
        admission_ms.push(start.elapsed().as_secs_f64() * 1000.);
        let trim = report.stats;
        if trim.over_budget_bytes != 0
            || trim.retired_bytes != 0
            || trim.resident_bytes != RESIDENT_BUDGET
            || trim.total_payload_bytes != RESIDENT_BUDGET
        {
            return Err("asset batch admission did not honor cache budgets".into());
        }
        admission_evicted = report.evicted_entries;
        if report.changed_entries != ADMISSION_NEW_ASSETS {
            return Err("asset batch admission reported an incorrect changed count".into());
        }
        protection_honored = cache.get(ids[0]).is_some();
        admission_stats = Some(trim);
        drop(pinned);
    }
    admission_ms.sort_unstable_by(f64::total_cmp);
    let admission = admission_stats.ok_or("no admission measurements")?;
    if admission_evicted != ADMISSION_NEW_ASSETS || !protection_honored {
        return Err("asset batch admission did not preserve the protected entry".into());
    }
    let mut full_cache = AssetCache::with_total_budget(RESIDENT_BUDGET, RESIDENT_BUDGET);
    let full_batch: HashMap<_, _> = ids[..ADMISSION_BASE_ASSETS]
        .iter()
        .enumerate()
        .map(|(index, &id)| (id, vec![index as u8; PAYLOAD_BYTES]))
        .collect();
    full_cache.replace_batch(full_batch)?;
    let all_handles = full_cache.acquire_many(&ids[..ADMISSION_BASE_ASSETS]).ok_or("full cache acquisition")?;
    let generation_before_rejection = full_cache.generation();
    let resident_before_rejection = full_cache.resident_bytes();
    let rejected = full_cache
        .apply_load_with_lru_eviction(
            DependencyLoad::Complete(HashMap::from([(ids[ADMISSION_BASE_ASSETS], vec![0; PAYLOAD_BYTES])])),
            &HashSet::new(),
        )
        .is_err();
    let failed_admission_atomic = rejected
        && full_cache.generation() == generation_before_rejection
        && full_cache.resident_bytes() == resident_before_rejection
        && full_cache.get(ids[0]).is_some()
        && full_cache.get(ids[ADMISSION_BASE_ASSETS]).is_none();
    if !failed_admission_atomic {
        return Err("rejected asset batch changed the resident cache".into());
    }
    drop(all_handles);
    let mut retired_cache = AssetCache::with_total_budget(PAYLOAD_BYTES * 2, PAYLOAD_BYTES * 3);
    retired_cache.replace_batch(HashMap::from([(ids[0], vec![1; PAYLOAD_BYTES])]))?;
    let old_handle = retired_cache.get(ids[0]).ok_or("retired payload handle")?;
    retired_cache.replace_batch(HashMap::from([(ids[0], vec![2; PAYLOAD_BYTES])]))?;
    let retired_bytes_with_handle = retired_cache.retired_bytes();
    let current_handle = retired_cache.get(ids[0]).ok_or("current payload handle")?;
    let constrained = retired_cache.set_budgets(PAYLOAD_BYTES, Some(PAYLOAD_BYTES));
    let constrained_stats = retired_cache.stats();
    let pinned_over_budget_reported = constrained.over_budget == PAYLOAD_BYTES
        && constrained_stats.total_payload_bytes == PAYLOAD_BYTES * 2
        && constrained_stats.over_budget_bytes == PAYLOAD_BYTES;
    drop(old_handle);
    drop(current_handle);
    let retired_bytes_after_drop = retired_cache.retired_bytes();
    let after_handles_drop = retired_cache.stats();
    if retired_bytes_with_handle != PAYLOAD_BYTES
        || retired_bytes_after_drop != 0
        || !pinned_over_budget_reported
        || after_handles_drop.total_payload_bytes != PAYLOAD_BYTES
        || after_handles_drop.over_budget_bytes != 0
    {
        return Err("retired asset memory accounting is stale".into());
    }
    let mut replacement_cache = AssetCache::with_total_budget(PAYLOAD_BYTES * 2, PAYLOAD_BYTES * 2);
    replacement_cache
        .replace_batch(HashMap::from([(ids[0], vec![1; PAYLOAD_BYTES]), (ids[1], vec![2; PAYLOAD_BYTES])]))?;
    let previous_generation = replacement_cache.get(ids[0]).ok_or("replacement handle")?;
    let replacement_report = replacement_cache.apply_load_with_lru_eviction(
        DependencyLoad::Complete(HashMap::from([(ids[0], vec![3; PAYLOAD_BYTES])])),
        &HashSet::new(),
    )?;
    let pinned_replacement_fit = replacement_report.evicted_entries == 1
        && previous_generation[0] == 1
        && replacement_cache.get(ids[0]).is_some_and(|data| data[0] == 3)
        && replacement_report.stats.total_payload_bytes == PAYLOAD_BYTES * 2
        && replacement_report.stats.over_budget_bytes == 0;
    if !pinned_replacement_fit {
        return Err("pinned replacement did not fit the total asset budget correctly".into());
    }
    let mut unchanged_cache = AssetCache::with_total_budget(PAYLOAD_BYTES, PAYLOAD_BYTES);
    let unchanged_payload = vec![7; PAYLOAD_BYTES];
    unchanged_cache.replace_batch(HashMap::from([(ids[0], unchanged_payload.clone())]))?;
    let unchanged_handle = unchanged_cache.get(ids[0]).ok_or("unchanged payload handle")?;
    let unchanged_generation = unchanged_cache.generation();
    let unchanged_report = unchanged_cache.apply_load_with_lru_eviction(
        DependencyLoad::Complete(HashMap::from([(ids[0], unchanged_payload)])),
        &HashSet::new(),
    )?;
    let unchanged_reload_preserved = unchanged_report.evicted_entries == 0
        && unchanged_cache.generation() == unchanged_generation
        && unchanged_report.stats.retired_bytes == 0
        && unchanged_handle.as_ptr() == unchanged_cache.get(ids[0]).ok_or("resident unchanged payload")?.as_ptr();
    if !unchanged_reload_preserved {
        return Err("unchanged asset reload replaced the resident allocation".into());
    }
    let mut protected_replacement_cache = AssetCache::with_total_budget(PAYLOAD_BYTES * 2, PAYLOAD_BYTES * 2);
    protected_replacement_cache
        .replace_batch(HashMap::from([(ids[0], vec![1; PAYLOAD_BYTES]), (ids[1], vec![2; PAYLOAD_BYTES])]))?;
    let held = protected_replacement_cache.get(ids[0]).ok_or("protected replacement handle")?;
    let before_generation = protected_replacement_cache.generation();
    let before_bytes = protected_replacement_cache.resident_bytes();
    let rejected_protected_replacement = protected_replacement_cache
        .apply_load_with_lru_eviction(
            DependencyLoad::Complete(HashMap::from([(ids[0], vec![3; PAYLOAD_BYTES])])),
            &HashSet::from([ids[1]]),
        )
        .is_err();
    let protected_rejection_atomic = rejected_protected_replacement
        && protected_replacement_cache.generation() == before_generation
        && protected_replacement_cache.resident_bytes() == before_bytes
        && protected_replacement_cache.get(ids[1]).is_some()
        && held[0] == 1
        && protected_replacement_cache.get(ids[0]).is_some_and(|data| data[0] == 1);
    if !protected_rejection_atomic {
        return Err("protected pinned replacement rejection was not atomic".into());
    }
    println!(
        "{{\"runs\":{RUNS},\"assets\":{ASSETS},\"payload_bytes_each\":{PAYLOAD_BYTES},\"initial_resident_bytes\":{},\"resident_budget_bytes\":{RESIDENT_BUDGET},\"evicted_assets\":{final_evicted},\"resident_after_trim_bytes\":{},\"pinned_resident_bytes\":{},\"retired_bytes\":{},\"total_payload_bytes\":{},\"over_budget_bytes\":{},\"trim_p50_ms\":{:.6},\"trim_p95_ms\":{:.6},\"trim_max_ms\":{:.6},\"admission_base_assets\":{ADMISSION_BASE_ASSETS},\"admission_new_assets\":{ADMISSION_NEW_ASSETS},\"admission_changed_assets\":{},\"admission_evicted_assets\":{admission_evicted},\"admission_resident_after_bytes\":{},\"admission_pinned_resident_bytes\":{},\"admission_total_payload_bytes\":{},\"admission_over_budget_bytes\":{},\"protected_entry_retained\":{protection_honored},\"admission_p50_ms\":{:.6},\"admission_p95_ms\":{:.6},\"failed_admission_atomic\":{failed_admission_atomic},\"retired_bytes_with_handle\":{retired_bytes_with_handle},\"retired_bytes_after_handle_drop\":{retired_bytes_after_drop},\"pinned_over_budget_reported\":{pinned_over_budget_reported},\"over_budget_after_handles_drop\":{},\"pinned_replacement_fit\":{pinned_replacement_fit},\"unchanged_reload_preserved\":{unchanged_reload_preserved},\"protected_replacement_rejection_atomic\":{protected_rejection_atomic}}}",
        ASSETS * PAYLOAD_BYTES,
        stats.resident_bytes,
        stats.pinned_resident_bytes,
        stats.retired_bytes,
        stats.total_payload_bytes,
        stats.over_budget_bytes,
        percentile(0.5),
        percentile(0.95),
        elapsed_ms[elapsed_ms.len() - 1],
        ADMISSION_NEW_ASSETS,
        admission.resident_bytes,
        admission.pinned_resident_bytes,
        admission.total_payload_bytes,
        admission.over_budget_bytes,
        admission_ms[admission_ms.len() / 2],
        admission_ms[admission_ms.len() - 1],
        after_handles_drop.over_budget_bytes
    );
    Ok(())
}
