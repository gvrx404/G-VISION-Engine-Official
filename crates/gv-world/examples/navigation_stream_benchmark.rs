//! Measure background tile activation and linked route queries on a synthetic chain.
use glam::{DVec2, DVec3};
use gv_world::{
    partition::{Cell, CellManifest, WorldPartition},
    partition_navigation::{AsyncNavigation, NavigationLink, NavigationLinks, NavigationTile},
    partition_stream::PartitionStream,
};
use std::{
    collections::BTreeMap,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let count: usize = std::env::args().nth(1).unwrap_or_else(|| "128".into()).parse()?;
    if !(2..=512).contains(&count) {
        return Err("tile count must be 2..=512".into());
    }
    let path = std::env::temp_dir()
        .join(format!("gv-nav-bench-{}.gvs", SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()));
    let links_per_edge: usize = std::env::args().nth(2).unwrap_or_else(|| "1".into()).parse()?;
    if !(1..=16).contains(&links_per_edge) || (count - 1) * links_per_edge > 4096 {
        return Err("invalid links per edge or total link count".into());
    }
    let result = run(count, links_per_edge, &path);
    let _ = std::fs::remove_file(path);
    result
}

fn run(count: usize, links_per_edge: usize, path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let name = |i: usize| format!("tile{i:04}");
    let origin = |i: usize| DVec3::new(i as f64 * 10., 0., 0.);
    let mut pack = BTreeMap::new();
    for i in 0..count {
        let tile = NavigationTile {
            origin: origin(i),
            radius: 0.4,
            vertices: vec![[0., 0., 0.], [0., 0., 10.], [10., 0., 10.], [10., 0., 0.]],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
        };
        pack.insert(name(i), tile.encode().ok_or("tile encode")?);
    }
    let links: Vec<_> = (0..count - 1)
        .flat_map(|i| (0..links_per_edge).map(move |j| (i, j)))
        .map(|(i, j)| NavigationLink {
            a: name(i),
            a_point: origin(i) + DVec3::new(9., 0., 2. + 6. * j as f64 / links_per_edge as f64),
            b: name(i + 1),
            b_point: origin(i + 1) + DVec3::new(1., 0., 2. + 6. * j as f64 / links_per_edge as f64),
        })
        .collect();
    for (i, chunk) in links.chunks(64).enumerate() {
        pack.insert(format!("links{i:04}"), NavigationLinks::encode(chunk).ok_or("link encode")?);
    }
    let names: Vec<_> = pack.keys().cloned().collect();
    std::fs::write(path, gv_assets::stream_pack::encode(&pack)?)?;
    let cell = Cell { x: 0, z: 0 };
    let partition = WorldPartition::new(
        DVec2::ZERO,
        10.,
        vec![(cell, CellManifest { assets: names.clone(), ..Default::default() })],
    )
    .ok_or("partition")?;
    let mut stream = PartitionStream::new(partition, path.to_owned(), 4, 64, 8_000_000, 64_000).ok_or("stream")?;
    let deadline = Instant::now() + Duration::from_secs(60);
    while stream.stats().resident < names.len() {
        if Instant::now() >= deadline {
            return Err("stream timeout".into());
        }
        stream.update(&[cell], 64, 64).ok_or("update")?;
        std::thread::sleep(Duration::from_millis(1));
    }
    let mut nav = AsyncNavigation::new(4, 16).ok_or("workers")?;
    let start = Instant::now();
    let mut activated = 0;
    while activated < count {
        if Instant::now() >= deadline {
            return Err("bake timeout".into());
        }
        let updates = nav.sync(&stream, 16, 16);
        if !updates.rejected.is_empty() {
            return Err("bake rejected".into());
        }
        activated += updates.activated.iter().filter(|s| s.starts_with("tile")).count();
        std::thread::sleep(Duration::from_millis(1));
    }
    let bake_ms = start.elapsed().as_secs_f64() * 1000.;
    let mut times = Vec::new();
    let mut warm = Vec::new();
    let mut points = 0;
    for _ in 0..10 {
        nav.navigation().clear_route_cache();
        let start = Instant::now();
        let route = nav
            .navigation()
            .route_with_streamed_links(
                &name(0),
                origin(0) + DVec3::new(1., 0., 5.),
                &name(count - 1),
                origin(count - 1) + DVec3::new(9., 0., 5.),
            )
            .ok_or("route failed")?;
        times.push(start.elapsed().as_secs_f64() * 1000.);
        points = route.len();
    }
    for _ in 0..10 {
        let start = Instant::now();
        std::hint::black_box(
            nav.navigation()
                .route_with_streamed_links(
                    &name(0),
                    origin(0) + DVec3::new(1., 0., 5.),
                    &name(count - 1),
                    origin(count - 1) + DVec3::new(9., 0., 5.),
                )
                .ok_or("warm route failed")?,
        );
        warm.push(start.elapsed().as_secs_f64() * 1000.);
    }
    times.sort_by(f64::total_cmp);
    warm.sort_by(f64::total_cmp);
    let (limited, stats) = nav.navigation().route_with_budget(
        &name(0),
        origin(0) + DVec3::new(1., 0., 5.),
        &name(count - 1),
        origin(count - 1) + DVec3::new(9., 0., 5.),
        &links,
        usize::MAX,
    );
    if limited.is_none() || stats.budget_exhausted {
        return Err("instrumented route failed".into());
    }
    nav.navigation().clear_route_cache();
    let start_point = origin(0) + DVec3::new(1., 0., 5.);
    let end_point = origin(count - 1) + DVec3::new(9., 0., 5.);
    let (limited, budget_stats) =
        nav.navigation().route_with_streamed_links_and_budget(&name(0), start_point, &name(count - 1), end_point, 0);
    if limited.is_some() || !budget_stats.budget_exhausted || budget_stats.native_queries != 0 {
        return Err("zero-query budget was not respected".into());
    }
    nav.navigation()
        .route_with_streamed_links(&name(0), start_point, &name(count - 1), end_point)
        .ok_or("route cache population failed")?;
    let (cached, cache_stats) =
        nav.navigation().route_with_streamed_links_and_budget(&name(0), start_point, &name(count - 1), end_point, 0);
    if cached.is_none() || !cache_stats.cache_hit || cache_stats.native_queries != 0 {
        return Err("cached route required native queries".into());
    }
    // Vary endpoints with the exact-route cache disabled to measure reuse of
    // the resident link graph independently of cached route results.
    nav.navigation().set_route_cache_capacity(0);
    let mut graph_times = Vec::new();
    for i in 0..10 {
        let start = Instant::now();
        let (route, stats) = nav.navigation().route_with_streamed_links_and_budget(
            &name(0),
            start_point + DVec3::X * (i as f64 * 0.01),
            &name(count - 1),
            end_point,
            usize::MAX,
        );
        if route.is_none() || stats.cache_hit || stats.budget_exhausted {
            return Err("uncached graph route failed".into());
        }
        graph_times.push(start.elapsed().as_secs_f64() * 1000.);
    }
    graph_times.sort_by(f64::total_cmp);
    eprintln!("Uncached routes with reused link graph: p50 {:.3} ms, p95 {:.3} ms", graph_times[4], graph_times[9]);
    println!("{{\"tiles\":{count},\"links\":{},\"links_per_edge\":{links_per_edge},\"workers\":4,\"queries\":10,\"route_points\":{points},\"native_queries\":{},\"expanded_nodes\":{},\"lower_bound_pruned\":{},\"goal_bound_pruned\":{},\"bake_wall_ms\":{bake_ms:.3},\"route_p50_ms\":{:.3},\"route_p95_ms\":{:.3},\"warm_p50_ms\":{:.6},\"warm_p95_ms\":{:.6},\"pass\":true}}", links.len(), stats.native_queries, stats.expanded_nodes, stats.lower_bound_pruned, stats.goal_bound_pruned, times[4], times[9], warm[4], warm[9]);
    Ok(())
}
