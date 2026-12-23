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
    const PIN: &str = "b5700082b49bc5f919610880dafddc90211a9a4e";
    let key = "EFFEKSEER_SOURCE_DIR";
    println!("cargo:rerun-if-env-changed={key}");
    let root = std::env::var_os(key).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("../../third_party/Effekseer"));
    let rev = Command::new("git")
        .current_dir(&root)
        .args(["rev-parse", "HEAD"])
        .output()
        .expect("see docs/NATIVE_INTEGRATIONS.md for source setup");
    assert_eq!(String::from_utf8_lossy(&rev.stdout).trim(), PIN, "wrong Effekseer revision");
    let dir = root.join("Dev/Cpp/Effekseer");
    println!("cargo:rerun-if-changed={}", root.join(".git/HEAD").display());
    println!("cargo:rerun-if-changed={}", dir.display());
    println!("cargo:rerun-if-changed=native");
    println!("cargo:rerun-if-env-changed=LIBCLANG_PATH");
    let sdk = Path::new("../../target/clang-sdk/clang/native");
    if std::env::var_os("LIBCLANG_PATH").is_none() && sdk.is_dir() {
        std::env::set_var("LIBCLANG_PATH", std::env::current_dir().unwrap().join(sdk));
    }
    bindgen::Builder::default()
        .header("native/effekseer_shim.h")
        .allowlist_function("gv_.*")
        .generate()
        .unwrap()
        .write_to_file(PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("bindings.rs"))
        .unwrap();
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
        .include(dir)
        .files(sources)
        .file("native/effekseer_shim.cpp");
    if build.get_compiler().is_like_msvc() {
        build.flag("/EHsc").flag("/bigobj").flag("/utf-8");
    }
    build.compile("gv_effekseer");
}
