#[cfg(not(feature = "native"))]
fn main() {}
#[cfg(feature = "native")]
fn main() {
    use std::{
        path::{Path, PathBuf},
        process::Command,
    };
    fn files(path: &Path, sources: &mut Vec<PathBuf>) {
        for entry in path.read_dir().unwrap() {
            let p = entry.unwrap().path();
            if p.is_dir() {
                files(&p, sources)
            } else if p.extension().is_some_and(|s| s == "cpp") {
                sources.push(p)
            }
        }
    }
    const PIN: &str = "e77f175595e64cb44218cc9d9d56fc365ad0e36a";
    let key = "JOLT_SOURCE_DIR";
    println!("cargo:rerun-if-env-changed={key}");
    let root =
        std::env::var_os(key).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("../../third_party/JoltPhysics"));
    if !root.join(".git").exists() || !root.join("Jolt").is_dir() {
        panic!(
            "Jolt source checkout is missing or incomplete at {}; initialize the pinned checkout or set JOLT_SOURCE_DIR (see docs/NATIVE_INTEGRATIONS.md)",
            root.display()
        );
    }
    let rev = Command::new("git")
        .current_dir(&root)
        .args(["rev-parse", "HEAD"])
        .output()
        .unwrap_or_else(|error| panic!("Unable to run git for Jolt checkout {}: {error}", root.display()));
    if !rev.status.success() {
        panic!("Unable to read Jolt revision at {}: {}", root.display(), String::from_utf8_lossy(&rev.stderr).trim());
    }
    let actual = String::from_utf8_lossy(&rev.stdout).trim().to_owned();
    assert_eq!(actual, PIN, "wrong JoltPhysics revision at {} (expected {PIN})", root.display());
    let dir = root.join("Jolt");
    println!("cargo:rerun-if-changed={}", root.join(".git/HEAD").display());
    println!("cargo:rerun-if-changed={}", dir.display());
    println!("cargo:rerun-if-changed=native/jolt_shim.h");
    println!("cargo:rerun-if-changed=native/jolt_shim.cpp");
    let mut sources = Vec::new();
    files(&dir, &mut sources);
    sources.sort();
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .warnings(false)
        .debug(false)
        .define("NDEBUG", None)
        .include(root)
        .files(sources)
        .file("native/jolt_shim.cpp");
    if build.get_compiler().is_like_msvc() {
        build.flag("/EHsc").flag("/bigobj").flag("/utf-8");
    }
    build.compile("gv_jolt");
}
