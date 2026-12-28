use super::{studio_mesh, Object};

#[cfg(not(feature = "native"))]
pub fn box_world(objects: &[Object], meshes: &studio_mesh::MeshLibrary) -> Option<gv_physics::box_world::BoxWorld> {
    let local_half_extents = objects
        .iter()
        .map(|object| object.mesh.as_deref().and_then(|name| meshes.local_half_extents(name)))
        .collect::<Vec<_>>();
    gv_runtime::box_world_for_scene(objects, &local_half_extents)
}

#[cfg(not(feature = "native"))]
pub fn start_box_session(
    objects: &[Object],
    meshes: &studio_mesh::MeshLibrary,
) -> Result<gv_runtime::PlaySession, String> {
    let world = box_world(objects, meshes).ok_or_else(|| "Invalid primitive physics geometry".to_owned())?;
    gv_runtime::PlaySession::new(objects, world, std::time::Duration::from_nanos(7_812_500), 8)
}

#[cfg(not(feature = "native"))]
pub fn advance_box_session(
    session: &mut gv_runtime::PlaySession,
    objects: &mut [Object],
    fixed_steps: u32,
    fixed_delta: std::time::Duration,
) -> Result<(), Option<(usize, usize)>> {
    for _ in 0..fixed_steps {
        match session.tick_fixed(objects, fixed_delta) {
            super::studio_script::TickResult::PausedAt { object, node } => return Err(Some((object, node))),
            super::studio_script::TickResult::Failed => return Err(None),
            super::studio_script::TickResult::Complete => {}
        }
    }
    Ok(())
}
