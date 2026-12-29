use std::collections::BTreeSet;
use std::path::Path;

pub(super) fn check_project_startup(path: &Path) -> Result<String, String> {
    let (root, scene) = super::open_project_scene(path)?;
    gv_viewport::prepare_project_scene(&root, &scene)
        .map_err(|error| format!("Project asset preflight failed: {error}"))?;
    let mesh_count = scene.objects.iter().filter_map(|object| object.mesh.as_deref()).collect::<BTreeSet<_>>().len();
    Ok(format!(
        "Opened project {} · {} scene object(s) · {} mesh asset(s)",
        root.display(),
        scene.objects.len(),
        mesh_count
    ))
}
