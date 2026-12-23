//! ECS sphere character movement against engine-owned static meshes.
use crate::{step_characters_with_resolver, MovementInput};
use glam::Vec3;
use gv_physics::{
    sphere_motion::{SphereMotion, SphereMovementContact, SphereQueries},
    triangle_mesh::MeshQueryScratch,
};

/// Motor positions are sphere centers. A downward probe determines grounding.
/// Failed overlap recovery leaves the affected motor unchanged.
pub fn step_sphere_characters(
    world: &mut gv_ecs::World,
    mesh: &(impl SphereQueries + ?Sized),
    motion: SphereMotion,
    min_ground_normal_y: f32,
    dt: f32,
    scratch: &mut MeshQueryScratch,
    input: impl FnMut(gv_ecs::Entity) -> MovementInput,
) -> bool {
    if !min_ground_normal_y.is_finite() || !(0. ..=1.).contains(&min_ground_normal_y) {
        return false;
    }
    step_characters_with_resolver(world, dt, input, |_, from, proposed| {
        resolve_sphere(mesh, motion, min_ground_normal_y, from, proposed, scratch)
    })
}

/// Select collision queries per character, including its recovery and ground probe.
/// The selector may return a filtered scene for characters with different layers.
pub fn step_sphere_characters_with_queries<'a>(
    world: &mut gv_ecs::World,
    mut queries: impl FnMut(gv_ecs::Entity) -> &'a dyn SphereQueries,
    motion: SphereMotion,
    min_ground_normal_y: f32,
    dt: f32,
    scratch: &mut MeshQueryScratch,
    input: impl FnMut(gv_ecs::Entity) -> MovementInput,
) -> bool {
    if !min_ground_normal_y.is_finite() || !(0. ..=1.).contains(&min_ground_normal_y) {
        return false;
    }
    step_characters_with_resolver(world, dt, input, |entity, from, proposed| {
        resolve_sphere(queries(entity), motion, min_ground_normal_y, from, proposed, scratch)
    })
}

/// Collision shape and grounding limits for an individual character.
#[derive(Debug, Clone, Copy)]
pub struct SphereCharacterConfig {
    pub motion: SphereMotion,
    pub min_ground_normal_y: f32,
}

impl SphereCharacterConfig {
    pub fn is_valid(self) -> bool {
        self.motion.is_valid() && (0. ..=1.).contains(&self.min_ground_normal_y)
    }
}

/// Resolve each character with its own shape and collision queries.
/// Missing or invalid configurations leave that character unchanged.
pub fn step_sphere_characters_with_config<'a>(
    world: &mut gv_ecs::World,
    mut config: impl FnMut(gv_ecs::Entity) -> Option<(SphereCharacterConfig, &'a dyn SphereQueries)>,
    dt: f32,
    scratch: &mut MeshQueryScratch,
    input: impl FnMut(gv_ecs::Entity) -> MovementInput,
) -> bool {
    step_characters_with_resolver(world, dt, input, |entity, from, proposed| {
        let (config, mesh) = config(entity)?;
        if !config.is_valid() {
            return None;
        }
        resolve_sphere(mesh, config.motion, config.min_ground_normal_y, from, proposed, scratch)
    })
}

/// Resolve per-character movement and publish contacts for successful moves.
/// The callback runs after resolution and receives the owning entity.
pub fn step_sphere_characters_with_contacts<'a>(
    world: &mut gv_ecs::World,
    mut config: impl FnMut(gv_ecs::Entity) -> Option<(SphereCharacterConfig, &'a dyn SphereQueries)>,
    dt: f32,
    scratch: &mut MeshQueryScratch,
    input: impl FnMut(gv_ecs::Entity) -> MovementInput,
    mut contact: impl FnMut(gv_ecs::Entity, SphereMovementContact),
) -> bool {
    let mut contacts = Vec::new();
    step_characters_with_resolver(world, dt, input, |entity, from, proposed| {
        contacts.clear();
        let (config, mesh) = config(entity)?;
        if !config.is_valid() {
            return None;
        }
        let result =
            config.motion.move_with_contacts(mesh, from, proposed - from, scratch, |event| contacts.push(event))?;
        if !result.recovered {
            return None;
        }
        let grounded = proposed.y <= from.y
            && mesh
                .sweep(
                    result.position,
                    result.position - Vec3::Y * (config.motion.skin * 3.),
                    config.motion.radius,
                    scratch,
                )
                .is_some_and(|hit| hit.normal.y >= config.min_ground_normal_y);
        for event in contacts.drain(..) {
            contact(entity, event);
        }
        Some((result.position, grounded))
    })
}

fn resolve_sphere(
    mesh: &(impl SphereQueries + ?Sized),
    motion: SphereMotion,
    min_ground_normal_y: f32,
    from: Vec3,
    proposed: Vec3,
    scratch: &mut MeshQueryScratch,
) -> Option<(Vec3, bool)> {
    let result = motion.move_on_mesh(mesh, from, proposed - from, scratch)?;
    if !result.recovered {
        return None;
    }
    let grounded = proposed.y <= from.y
        && mesh
            .sweep(result.position, result.position - Vec3::Y * (motion.skin * 3.), motion.radius, scratch)
            .is_some_and(|hit| hit.normal.y >= min_ground_normal_y);
    Some((result.position, grounded))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CharacterMotor;
    use gv_physics::triangle_mesh::TriangleMesh;

    #[test]
    fn character_contacts_are_published_with_entity_ids() {
        let floor = TriangleMesh::new(
            &[Vec3::new(-10., 0., -10.), Vec3::new(10., 0., -10.), Vec3::new(0., 0., 10.)],
            &[0, 1, 2],
        )
        .unwrap();
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(
            entity,
            CharacterMotor {
                position: Vec3::Y * 0.25,
                velocity: Vec3::ZERO,
                speed: 1.,
                jump_speed: 4.,
                grounded: false,
            },
        );
        world.insert(entity, gv_ecs::Transform::default());
        let config = SphereCharacterConfig {
            motion: SphereMotion { radius: 0.5, skin: 0.01, max_recovery: 1., iterations: 4 },
            min_ground_normal_y: 0.7,
        };
        let mut events = Vec::new();
        assert!(step_sphere_characters_with_contacts(
            &mut world,
            |_| Some((config, &floor)),
            1. / 60.,
            &mut MeshQueryScratch::default(),
            |_| MovementInput { wish_direction: Vec3::ZERO, jump: false },
            |id, event| events.push((id, event)),
        ));
        assert!(events.iter().any(|(id, event)| *id == entity && matches!(event, SphereMovementContact::Recovery(_))));
    }

    #[test]
    fn per_character_shapes_and_invalid_configs_are_isolated() {
        let floor = TriangleMesh::new(
            &[Vec3::new(-10., 0., -10.), Vec3::new(10., 0., -10.), Vec3::new(0., 0., 10.)],
            &[0, 1, 2],
        )
        .unwrap();
        let mut world = gv_ecs::World::new();
        let entities = [world.spawn(), world.spawn(), world.spawn()];
        for entity in entities {
            world.insert(
                entity,
                CharacterMotor {
                    position: Vec3::Y * 2.,
                    velocity: Vec3::ZERO,
                    speed: 1.,
                    jump_speed: 4.,
                    grounded: false,
                },
            );
            world.insert(entity, gv_ecs::Transform::default());
        }
        let mut scratch = MeshQueryScratch::default();
        for _ in 0..60 {
            assert!(step_sphere_characters_with_config(
                &mut world,
                |entity| {
                    let radius = if entity == entities[0] {
                        0.5
                    } else if entity == entities[1] {
                        1.
                    } else {
                        -1.
                    };
                    Some((
                        SphereCharacterConfig {
                            motion: SphereMotion { radius, skin: 0.01, max_recovery: 1., iterations: 4 },
                            min_ground_normal_y: 0.7,
                        },
                        &floor,
                    ))
                },
                1. / 60.,
                &mut scratch,
                |_| MovementInput { wish_direction: Vec3::ZERO, jump: false },
            ));
        }
        let y = |entity| world.get::<CharacterMotor>(entity).unwrap().position.y;
        assert!((y(entities[0]) - 0.51).abs() < 0.03);
        assert!((y(entities[1]) - 1.01).abs() < 0.03);
        assert_eq!(y(entities[2]), 2.);
    }

    #[test]
    fn characters_can_use_different_collision_layers() {
        use gv_physics::{sphere_motion::FilteredStaticScene, static_scene::StaticMeshScene};
        let floor = TriangleMesh::new(
            &[Vec3::new(-10., 0., -10.), Vec3::new(10., 0., -10.), Vec3::new(0., 0., 10.)],
            &[0, 1, 2],
        )
        .unwrap();
        let scene = StaticMeshScene::new([(1, floor)]).unwrap();
        let solid = FilteredStaticScene::new(&scene, |_| true);
        let ghost = FilteredStaticScene::new(&scene, |_| false);
        let mut world = gv_ecs::World::new();
        let entities = [world.spawn(), world.spawn()];
        for entity in entities {
            world.insert(
                entity,
                CharacterMotor {
                    position: Vec3::Y * 0.6,
                    velocity: Vec3::ZERO,
                    speed: 1.,
                    jump_speed: 4.,
                    grounded: false,
                },
            );
            world.insert(entity, gv_ecs::Transform::default());
        }
        let motion = SphereMotion { radius: 0.5, skin: 0.01, max_recovery: 1., iterations: 4 };
        let mut scratch = MeshQueryScratch::default();
        for _ in 0..60 {
            assert!(step_sphere_characters_with_queries(
                &mut world,
                |entity| if entity == entities[0] { &solid } else { &ghost },
                motion,
                0.7,
                1. / 60.,
                &mut scratch,
                |_| MovementInput { wish_direction: Vec3::ZERO, jump: false },
            ));
        }
        assert!(world.get::<CharacterMotor>(entities[0]).unwrap().grounded);
        assert!(world.get::<CharacterMotor>(entities[1]).unwrap().position.y < 0.);
    }

    #[test]
    fn ecs_character_lands_and_moves_on_static_mesh() {
        let mesh = TriangleMesh::new(
            &[Vec3::new(-10., 0., -10.), Vec3::new(10., 0., -10.), Vec3::new(0., 0., 10.)],
            &[0, 1, 2],
        )
        .unwrap();
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(
            entity,
            CharacterMotor { position: Vec3::Y * 2., velocity: Vec3::ZERO, speed: 1., jump_speed: 4., grounded: false },
        );
        world.insert(entity, gv_ecs::Transform::default());
        let motion = SphereMotion { radius: 0.5, skin: 0.01, max_recovery: 1., iterations: 4 };
        let mut scratch = MeshQueryScratch::default();
        for _ in 0..60 {
            assert!(step_sphere_characters(&mut world, &mesh, motion, 0.7, 1. / 60., &mut scratch, |_| {
                MovementInput { wish_direction: Vec3::X, jump: false }
            }));
        }
        let motor = world.get::<CharacterMotor>(entity).unwrap();
        assert!(motor.grounded && motor.position.y >= 0.5 && motor.position.x > 0.9);
        assert_eq!(world.get::<gv_ecs::Transform>(entity).unwrap().translation, motor.position);
    }
}
