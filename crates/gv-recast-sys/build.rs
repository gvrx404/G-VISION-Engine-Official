#[cfg(not(feature = "native"))]
fn main() {}
#[cfg(feature = "native")]
fn main() {
    use std::{path::PathBuf, process::Command};
    const PIN: &str = "6dc1667f580357e8a2154c28b7867bea7e8ad3a7";
    println!("cargo:rerun-if-env-changed=RECAST_SOURCE_DIR");
    let root = std::env::var_os("RECAST_SOURCE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("../../third_party/recastnavigation"));
    let rev = Command::new("git")
        .current_dir(&root)
        .args(["rev-parse", "HEAD"])
        .output()
        .expect("fetch Recast v1.6.0 as described in docs/NATIVE_INTEGRATIONS.md");
    assert_eq!(String::from_utf8_lossy(&rev.stdout).trim(), PIN, "wrong Recast commit");
    println!("cargo:rerun-if-changed={}", root.join(".git/HEAD").display());
    println!("cargo:rerun-if-changed=native");
    let mut build = cc::Build::new();
    build.cpp(true).std("c++17").flag_if_supported("/EHsc").file("native/recast_shim.cpp");
    for project in ["Recast", "Detour", "DetourCrowd", "DetourTileCache"] {
        let dir = root.join(project);
        println!("cargo:rerun-if-changed={}", dir.display());
        build.include(dir.join("Include"));
        let mut src: Vec<_> = dir
            .join("Source")
            .read_dir()
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|s| s == "cpp"))
            .collect();
        src.sort();
        build.files(src);
    }
    build.compile("gv_recast");
}
