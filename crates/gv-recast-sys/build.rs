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
    if !root.join(".git").exists()
        || !["Recast", "Detour", "DetourCrowd", "DetourTileCache"]
            .iter()
            .all(|project| root.join(project).join("Include").is_dir() && root.join(project).join("Source").is_dir())
    {
        panic!(
            "Recast source checkout is missing or incomplete at {}; initialize the pinned checkout or set RECAST_SOURCE_DIR (see docs/NATIVE_INTEGRATIONS.md)",
            root.display()
        );
    }
    let rev = Command::new("git")
        .current_dir(&root)
        .args(["rev-parse", "HEAD"])
        .output()
        .unwrap_or_else(|error| panic!("Unable to run git for Recast checkout {}: {error}", root.display()));
    if !rev.status.success() {
        panic!("Unable to read Recast revision at {}: {}", root.display(), String::from_utf8_lossy(&rev.stderr).trim());
    }
    let actual = String::from_utf8_lossy(&rev.stdout).trim().to_owned();
    assert_eq!(actual, PIN, "wrong Recast commit at {} (expected {PIN})", root.display());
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
