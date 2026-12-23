use std::process::Command;

#[test]
fn lod_gate_reports_json_and_rejects_invalid_arguments() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/lod_check.gltf");
    let run = |samples: &str, tolerance: &str| {
        Command::new(env!("CARGO_BIN_EXE_gv-cook"))
            .arg("--lod-check")
            .arg(&fixture)
            .args(["0", "0", "0", "0", "1", samples, tolerance])
            .output()
            .unwrap()
    };
    let output = run("3", "2.0");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["passed"], true);
    assert_eq!(report["samples"], 3);
    assert_eq!(report["retained_joints"], 1);
    assert!((report["max_error"].as_f64().unwrap() - 1.).abs() < 1e-5);
    let failed = run("3", "0.1");
    assert_eq!(failed.status.code(), Some(1));
    let failed_report: serde_json::Value = serde_json::from_slice(&failed.stdout).unwrap();
    assert_eq!(failed_report["passed"], false);
    assert_eq!(run("1", "0.1").status.code(), Some(2));
    assert_eq!(run("3", "NaN").status.code(), Some(2));
    let required = Command::new(env!("CARGO_BIN_EXE_gv-cook"))
        .arg("--lod-check")
        .arg(&fixture)
        .args(["0", "0", "0", "0", "2", "3", "0.001", "1"])
        .output()
        .unwrap();
    assert!(required.status.success(), "{}", String::from_utf8_lossy(&required.stderr));
    let required_report: serde_json::Value = serde_json::from_slice(&required.stdout).unwrap();
    assert_eq!(required_report["retained_indices"], serde_json::json!([0, 1]));
}
