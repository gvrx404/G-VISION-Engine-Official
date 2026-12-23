//! ECS character movement against streamed world collision.
use crate::{step_characters_with_resolver, MovementInput};
use glam::DVec3;
use gv_physics::{sphere_motion::SphereMotion, triangle_mesh::MeshQueryScratch};
use gv_world::{partition_collision::PartitionCollision, partition_terrain::PartitionTerrain};

/// Limits for sampling resident terrain under an animated foot.
#[derive(Debug, Clone, Copy)]
pub struct FootGroundProbe {
    pub max_drop: f32,
    pub max_rise: f32,
    pub min_normal_y: f32,
}

/// Inputs for a terrain-grounded character pose evaluation.
pub struct GroundedTerrainFrame<'a> {
    pub terrain: &'a PartitionTerrain,
    pub skeleton: &'a gv_animation::Skeleton,
    pub pose: &'a [gv_animation::Transform],
    pub model_to_world: glam::Mat4,
    pub seconds: f32,
    pub weight: f32,
    pub probe: FootGroundProbe,
}

/// Sample resident terrain and solve the character's foot constraints.
/// Missing terrain releases the corresponding contact.
pub fn solve_grounded_terrain_into(
    legs: &mut gv_animation::grounded_ik::GroundedLegs,
    frame: GroundedTerrainFrame<'_>,
    surfaces: &mut Vec<Option<gv_animation::grounded_ik::GroundSample>>,
    output: &mut Vec<gv_animation::Transform>,
    scratch: &mut gv_animation::grounded_ik::GroundedScratch,
) -> Result<(), gv_animation::AnimationError> {
    use gv_animation::grounded_ik::GroundedFrame;
    output.clear();
    surfaces.clear();
    frame.probe.validate()?;
    let mut error = None;
    legs.sample_surfaces_into(
        frame.skeleton,
        frame.pose,
        frame.model_to_world,
        surfaces,
        scratch,
        |_, foot| match frame.probe.sample(frame.terrain, foot) {
            Ok(sample) => sample,
            Err(err) => {
                error = Some(err);
                None
            }
        },
    )?;
    if let Some(error) = error {
        surfaces.clear();
        return Err(error);
    }
    legs.solve_into(
        GroundedFrame {
            skeleton: frame.skeleton,
            pose: frame.pose,
            model_to_world: frame.model_to_world,
            surfaces,
            seconds: frame.seconds,
            weight: frame.weight,
        },
        output,
        scratch,
    )
}

/// Sample ready collision surfaces and solve grounded foot constraints.
/// Collision queries use caller-owned scratch storage.
pub fn solve_grounded_collision_into(
    legs: &mut gv_animation::grounded_ik::GroundedLegs,
    frame: GroundedTerrainFrame<'_>,
    collision: &PartitionCollision,
    surfaces: &mut Vec<Option<gv_animation::grounded_ik::GroundSample>>,
    output: &mut Vec<gv_animation::Transform>,
    scratch: &mut gv_animation::grounded_ik::GroundedScratch,
    query: &mut MeshQueryScratch,
) -> Result<(), gv_animation::AnimationError> {
    use gv_animation::grounded_ik::GroundedFrame;
    output.clear();
    surfaces.clear();
    frame.probe.validate()?;
    let mut error = None;
    legs.sample_surfaces_into(
        frame.skeleton,
        frame.pose,
        frame.model_to_world,
        surfaces,
        scratch,
        |_, foot| match frame.probe.sample_collision(frame.terrain, collision, foot, query) {
            Ok(sample) => sample,
            Err(err) => {
                error = Some(err);
                None
            }
        },
    )?;
    if let Some(error) = error {
        surfaces.clear();
        return Err(error);
    }
    legs.solve_into(
        GroundedFrame {
            skeleton: frame.skeleton,
            pose: frame.pose,
            model_to_world: frame.model_to_world,
            surfaces,
            seconds: frame.seconds,
            weight: frame.weight,
        },
        output,
        scratch,
    )
}

impl FootGroundProbe {
    fn validate(self) -> Result<(), gv_animation::AnimationError> {
        if !self.max_drop.is_finite()
            || self.max_drop < 0.
            || !self.max_rise.is_finite()
            || self.max_rise < 0.
            || !self.min_normal_y.is_finite()
            || !(0. ..=1.).contains(&self.min_normal_y)
        {
            return Err(gv_animation::AnimationError::Transform);
        }
        Ok(())
    }

    /// Probe ready collision geometry along a vertical segment. Pending
    /// collision and unloaded regions return no sample.
    pub fn sample_collision(
        self,
        terrain: &PartitionTerrain,
        collision: &PartitionCollision,
        foot: glam::Vec3,
        scratch: &mut MeshQueryScratch,
    ) -> Result<Option<gv_animation::grounded_ik::GroundSample>, gv_animation::AnimationError> {
        use gv_animation::AnimationError;
        self.validate()?;
        if !foot.is_finite() {
            return Err(AnimationError::Transform);
        }
        let start = foot.as_dvec3() + DVec3::Y * f64::from(self.max_rise);
        let end = foot.as_dvec3() - DVec3::Y * f64::from(self.max_drop);
        let distance = f64::from(self.max_rise) + f64::from(self.max_drop);
        if distance > f64::from(f32::MAX) || !collision.segment_ready(terrain, start, end, 0.) {
            return Ok(None);
        }
        let Some(hit) = collision.raycast(start, -DVec3::Y, distance as f32, scratch) else {
            return Ok(None);
        };
        if hit.normal.y < self.min_normal_y {
            return Ok(None);
        }
        let height = hit.point.y as f32;
        if !height.is_finite() || !hit.normal.is_finite() {
            return Err(AnimationError::Transform);
        }
        Ok(Some(gv_animation::grounded_ik::GroundSample { height, normal: hit.normal, velocity: glam::Vec3::ZERO }))
    }

    /// Sample the resident terrain triangle. Holes, unloaded regions and
    /// surfaces outside the probe range return no sample.
    pub fn sample(
        self,
        terrain: &PartitionTerrain,
        foot: glam::Vec3,
    ) -> Result<Option<gv_animation::grounded_ik::GroundSample>, gv_animation::AnimationError> {
        use gv_animation::AnimationError;
        self.validate()?;
        if !foot.is_finite() {
            return Err(AnimationError::Transform);
        }
        let Some((height, normal)) = terrain.surface_at(f64::from(foot.x), f64::from(foot.z)) else {
            return Ok(None);
        };
        let height = height as f32;
        let normal = normal.as_vec3();
        if !height.is_finite() || !normal.is_finite() {
            return Err(AnimationError::Transform);
        }
        let delta = foot.y - height;
        if delta > self.max_drop || delta < -self.max_rise || normal.y < self.min_normal_y {
            return Ok(None);
        }
        Ok(Some(gv_animation::grounded_ik::GroundSample { height, normal, velocity: glam::Vec3::ZERO }))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StreamedCharacterConfig {
    pub motion: SphereMotion,
    pub min_ground_normal_y: f32,
}

impl StreamedCharacterConfig {
    pub fn is_valid(self) -> bool {
        self.motion.is_valid() && (0. ..=1.).contains(&self.min_ground_normal_y)
    }
}

/// Shared access to the streaming service between fixed simulation ticks.
#[cfg(feature = "async-streamed-collision")]
#[derive(Clone)]
pub struct StreamedWorldHandle(
    pub std::sync::Arc<std::sync::Mutex<gv_world::streamed_collision_world::StreamedCollisionWorld>>,
);

/// Streaming work requested for a frame. Roots and budgets are owned by the caller.
#[cfg(feature = "async-streamed-collision")]
#[derive(Clone)]
pub struct StreamedWorldRequest {
    pub roots: Vec<gv_world::partition::Cell>,
    pub edited: Vec<gv_terrain::RegionId>,
    pub budgets: gv_world::streamed_collision_world::StreamedCollisionBudgets,
    pub camera: Option<gv_terrain::RegionId>,
}

/// Enable persistence for scheduled streaming updates. Keep one store per world revision.
#[cfg(feature = "async-streamed-collision")]
pub struct StreamedPersistence {
    pub store: std::sync::Mutex<gv_world::terrain_edit_store::TerrainEditStore>,
    pub budgets: gv_world::streamed_collision_world::TerrainPersistenceBudgets,
}

/// Outcome of the most recent scheduled streaming update.
#[cfg(feature = "async-streamed-collision")]
#[derive(Debug)]
pub enum StreamedUpdateState {
    Advanced,
    WaitingForSaves { remaining: usize, failures: Vec<(gv_terrain::RegionId, String)> },
}

/// Update streaming in a schedule and publish the latest frame report as a resource.
/// Blocked saves retain the previous frame report and publish a waiting state.
/// Invalid roots are rejected before persistence writes.
#[cfg(feature = "async-streamed-collision")]
pub fn register_streamed_world_system(schedule: &mut gv_ecs::schedule::Schedule) -> bool {
    schedule.add("streamed world update", |world, _| {
        let request = world.resource::<StreamedWorldRequest>().ok_or("missing streamed world request")?.clone();
        let handle = world.resource::<StreamedWorldHandle>().ok_or("missing streamed world")?.clone();
        let mut streamed = handle.0.lock().map_err(|_| "streamed world lock poisoned")?;
        let report = if let Some(persistence) = world.resource::<StreamedPersistence>() {
            let mut store = persistence.store.lock().map_err(|_| "terrain store lock poisoned")?;
            let result = streamed.update_preserving_edits(
                &request.roots,
                &request.edited,
                request.budgets,
                request.camera,
                &mut store,
                persistence.budgets,
            );
            drop(store);
            match result {
                Ok(report) => report,
                Err(blocked) => {
                    world.insert_resource(StreamedUpdateState::WaitingForSaves {
                        remaining: blocked.remaining,
                        failures: blocked.failures.into_iter().map(|(id, error)| (id, error.to_string())).collect(),
                    });
                    return Ok(());
                }
            }
        } else {
            if streamed.dirty_count() != 0 {
                return Err("dirty terrain requires a streamed persistence store".into());
            }
            streamed.update(&request.roots, &request.edited, request.budgets, request.camera)
        }
        .ok_or("invalid streamed world roots")?;
        world.insert_resource(report);
        world.insert_resource(StreamedUpdateState::Advanced);
        Ok(())
    })
}

/// Register fixed-step movement using a retained CharacterFrame and streaming handle.
/// The caller updates streaming between ticks and releases its lock before running the schedule.
#[cfg(feature = "async-streamed-collision")]
pub fn register_streamed_character_system(
    schedule: &mut gv_ecs::schedule::Schedule,
    config: StreamedCharacterConfig,
) -> bool {
    let mut scratch = MeshQueryScratch::default();
    schedule.add("streamed character movement", move |world, _| {
        if !config.is_valid() {
            return Err("invalid streamed character configuration".into());
        }
        let handle = world.resource::<StreamedWorldHandle>().ok_or("missing streamed world")?.clone();
        let streamed = handle.0.lock().map_err(|_| "streamed world lock poisoned")?;
        let frame = world.remove_resource::<crate::CharacterFrame>().ok_or("missing character frame")?;
        let valid = step_async_streamed_characters(world, &streamed, config, frame.dt, &mut scratch, |entity| {
            frame
                .inputs
                .get(&entity)
                .copied()
                .unwrap_or(MovementInput { wish_direction: glam::Vec3::ZERO, jump: false })
        });
        world.insert_resource(frame);
        if valid {
            Ok(())
        } else {
            Err("invalid character time step".into())
        }
    })
}

/// Register action-based movement. Edge events are consumed after a valid tick.
#[cfg(feature = "async-streamed-collision")]
pub fn register_streamed_action_system(
    schedule: &mut gv_ecs::schedule::Schedule,
    config: StreamedCharacterConfig,
) -> bool {
    let mut scratch = MeshQueryScratch::default();
    schedule.add("streamed action movement", move |world, _| {
        if !config.is_valid() {
            return Err("invalid streamed character configuration".into());
        }
        let handle = world.resource::<StreamedWorldHandle>().ok_or("missing streamed world")?.clone();
        let streamed = handle.0.lock().map_err(|_| "streamed world lock poisoned")?;
        let mut actions = world.remove_resource::<crate::CharacterActions>().ok_or("missing character actions")?;
        let valid = step_async_streamed_characters(world, &streamed, config, actions.dt, &mut scratch, |entity| {
            actions
                .frames
                .get(&entity)
                .map_or(MovementInput { wish_direction: glam::Vec3::ZERO, jump: false }, |f| f.movement())
        });
        if valid {
            for frame in actions.frames.values_mut() {
                frame.pressed.clear();
                frame.released.clear();
            }
        }
        world.insert_resource(actions);
        if valid {
            Ok(())
        } else {
            Err("invalid character time step".into())
        }
    })
}

/// Rebase streamed collision, root transforms and character motors at a frame boundary.
/// Other local systems, including external physics, must be handled by the caller.
/// A failed validation or collision rebuild leaves the origin and ECS unchanged.
pub fn rebase_streamed_characters(
    origin: &mut gv_core::world_origin::WorldOrigin,
    world: &mut gv_ecs::World,
    terrain: &PartitionTerrain,
    collision: &mut PartitionCollision,
    plan: gv_core::world_origin::OriginRebase,
) -> Result<(), &'static str> {
    if collision.origin() != origin.position() || !crate::can_rebase_character_origins(origin, world, plan) {
        return Err("inconsistent origin or invalid character rebase");
    }
    collision.rebase(terrain, plan.destination())?;
    // The exclusive world and origin borrows keep the validated state unchanged.
    assert!(crate::rebase_character_origins(origin, world, plan));
    Ok(())
}

/// Switch the coordinated streaming world to the new origin. Collision is
/// unavailable until its background rebuild completes. Other physics caches
/// remain the caller's responsibility.
#[cfg(feature = "async-streamed-collision")]
pub fn rebase_async_streamed_characters(
    origin: &mut gv_core::world_origin::WorldOrigin,
    world: &mut gv_ecs::World,
    streamed: &mut gv_world::streamed_collision_world::StreamedCollisionWorld,
    plan: gv_core::world_origin::OriginRebase,
) -> Result<(), &'static str> {
    if streamed.collision().origin() != origin.position() || !crate::can_rebase_character_origins(origin, world, plan) {
        return Err("inconsistent origin or invalid character rebase");
    }
    streamed.rebase(plan.destination())?;
    assert!(crate::rebase_character_origins(origin, world, plan));
    Ok(())
}

/// Step characters using the terrain and collision from the same streaming frame.
#[cfg(feature = "async-streamed-collision")]
pub fn step_async_streamed_characters(
    world: &mut gv_ecs::World,
    streamed: &gv_world::streamed_collision_world::StreamedCollisionWorld,
    config: StreamedCharacterConfig,
    dt: f32,
    scratch: &mut MeshQueryScratch,
    input: impl FnMut(gv_ecs::Entity) -> MovementInput,
) -> bool {
    step_streamed_sphere_characters(world, streamed.terrain(), streamed.collision(), config, dt, scratch, input)
}

/// Motor positions and ECS transforms use the collision scene's local origin.
/// Characters whose swept regions are unavailable retain their previous state.
pub fn step_streamed_sphere_characters(
    world: &mut gv_ecs::World,
    terrain: &PartitionTerrain,
    collision: &PartitionCollision,
    config: StreamedCharacterConfig,
    dt: f32,
    scratch: &mut MeshQueryScratch,
    input: impl FnMut(gv_ecs::Entity) -> MovementInput,
) -> bool {
    if !config.is_valid() {
        return false;
    }
    step_characters_with_resolver(world, dt, input, |_, from, proposed| {
        resolve_streamed_motion(terrain, collision, config, scratch, from, proposed)
    })
}

/// Step streamed characters with independent collision shapes and slope limits.
/// Missing or invalid configurations leave the corresponding motor unchanged.
pub fn step_streamed_sphere_characters_with_config(
    world: &mut gv_ecs::World,
    terrain: &PartitionTerrain,
    collision: &PartitionCollision,
    dt: f32,
    scratch: &mut MeshQueryScratch,
    input: impl FnMut(gv_ecs::Entity) -> MovementInput,
    mut config: impl FnMut(gv_ecs::Entity) -> Option<StreamedCharacterConfig>,
) -> bool {
    step_characters_with_resolver(world, dt, input, |entity, from, proposed| {
        resolve_streamed_motion(terrain, collision, config(entity)?, scratch, from, proposed)
    })
}

/// Apply animated movement against installed streamed collision.
/// Missing swept or probe regions reject the move without changing ECS state.
pub fn apply_root_motion_streamed(
    world: &mut gv_ecs::World,
    entity: gv_ecs::Entity,
    terrain: &PartitionTerrain,
    collision: &PartitionCollision,
    config: StreamedCharacterConfig,
    delta: gv_animation::RootMotion,
    scratch: &mut MeshQueryScratch,
) -> Result<(), crate::root_motion::ApplyError> {
    crate::root_motion::apply_with_resolver(world, entity, delta, |_, from, proposed| {
        resolve_streamed_motion(terrain, collision, config, scratch, from, proposed)
    })
}

/// Apply root motion using the coordinated world's current terrain and collision.
#[cfg(feature = "async-streamed-collision")]
pub fn apply_root_motion_async_streamed(
    world: &mut gv_ecs::World,
    entity: gv_ecs::Entity,
    streamed: &gv_world::streamed_collision_world::StreamedCollisionWorld,
    config: StreamedCharacterConfig,
    delta: gv_animation::RootMotion,
    scratch: &mut MeshQueryScratch,
) -> Result<(), crate::root_motion::ApplyError> {
    apply_root_motion_streamed(world, entity, streamed.terrain(), streamed.collision(), config, delta, scratch)
}

fn resolve_streamed_motion(
    terrain: &PartitionTerrain,
    collision: &PartitionCollision,
    config: StreamedCharacterConfig,
    scratch: &mut MeshQueryScratch,
    from: glam::Vec3,
    proposed: glam::Vec3,
) -> Option<(glam::Vec3, bool)> {
    let StreamedCharacterConfig { motion, min_ground_normal_y } = config;
    if !config.is_valid() {
        return None;
    }
    let origin = collision.origin();
    let start = origin + from.as_dvec3();
    let result = collision.move_sphere(terrain, motion, start, proposed - from, scratch).ok()?;
    if !result.recovered {
        return None;
    }
    let mut grounded = false;
    if proposed.y <= from.y {
        let probe = result.position - DVec3::Y * f64::from(motion.skin * 3.);
        if !collision.segment_ready(terrain, result.position, probe, f64::from(motion.radius)) {
            return None;
        }
        grounded = collision
            .sweep_sphere(result.position, probe, motion.radius, scratch)
            .is_some_and(|hit| hit.normal.y >= min_ground_normal_y);
    }
    Some(((result.position - origin).as_vec3(), grounded))
}

/// Advance animation against streamed collision. Missing collision restores
/// playback and clears the pose and marker outputs.
#[allow(clippy::too_many_arguments)]
pub fn advance_character_streamed<'a>(
    world: &mut gv_ecs::World,
    entity: gv_ecs::Entity,
    terrain: &PartitionTerrain,
    collision: &PartitionCollision,
    config: StreamedCharacterConfig,
    scratch: &mut MeshQueryScratch,
    clock: &mut gv_animation::player::PlaybackClock,
    delta: f64,
    clip: &gv_animation::AnimationClip,
    skeleton: &gv_animation::Skeleton,
    root: usize,
    events: &'a gv_animation::events::EventTrack,
    event_limit: usize,
    pose: &mut Vec<gv_animation::Transform>,
    markers: &mut Vec<gv_animation::events::EventOccurrence<'a>>,
) -> Result<gv_animation::RootMotion, crate::root_motion::ApplyError> {
    crate::root_motion::advance_character(
        world,
        entity,
        clock,
        delta,
        clip,
        skeleton,
        root,
        events,
        event_limit,
        pose,
        markers,
        |_, from, proposed| resolve_streamed_motion(terrain, collision, config, scratch, from, proposed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CharacterMotor;

    #[test]
    fn invalid_motion_rejects_frame_before_reading_input() {
        let terrain = PartitionTerrain::new(3).unwrap();
        let collision = PartitionCollision::new(DVec3::ZERO).unwrap();
        let mut world = gv_ecs::World::new();
        let config = StreamedCharacterConfig {
            motion: SphereMotion { radius: f32::NAN, skin: 0.01, max_recovery: 0.1, iterations: 4 },
            min_ground_normal_y: 0.7,
        };
        assert!(!step_streamed_sphere_characters(
            &mut world,
            &terrain,
            &collision,
            config,
            1. / 60.,
            &mut Default::default(),
            |_| panic!("invalid configuration must not consume input"),
        ));
    }
    use glam::Vec3;

    #[test]
    fn streamed_character_lands_on_installed_terrain() {
        use glam::{DVec2, UVec2};
        use gv_terrain::{IVec2Compat, RegionId, TerrainRegion};
        use gv_world::{
            partition::{Cell, CellManifest, WorldPartition},
            partition_collision::PartitionCollision,
            partition_stream::PartitionStream,
            partition_terrain::PartitionTerrain,
        };
        use std::{
            collections::BTreeMap,
            time::{Duration, Instant, SystemTime, UNIX_EPOCH},
        };
        let id = RegionId(IVec2Compat { x: 0, y: 0 });
        let mut region = TerrainRegion::new(id, UVec2::splat(5));
        region.heights.fill(3.);
        let path = std::env::temp_dir()
            .join(format!("gv-character-{}.pack", SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()));
        let pack = gv_assets::stream_pack::encode(&BTreeMap::from([(
            "terrain".to_owned(),
            gv_terrain::region_codec::encode(&region).unwrap(),
        )]))
        .unwrap();
        std::fs::write(&path, pack).unwrap();
        let cell = Cell { x: 0, z: 0 };
        let partition = WorldPartition::new(
            DVec2::ZERO,
            1.,
            vec![(cell, CellManifest { assets: vec!["terrain".into()], ..Default::default() })],
        )
        .unwrap();
        let mut stream = PartitionStream::new(partition, path.clone(), 1, 2, 4096, 2048).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while stream.assets().count() == 0 && Instant::now() < deadline {
            stream.update(&[cell], 2, 2).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut terrain = PartitionTerrain::new(5).unwrap();
        let changes = terrain.sync(&stream, 1);
        let mut collision = PartitionCollision::new(DVec3::ZERO).unwrap();
        assert_eq!(collision.update(&terrain, &changes, &[], 1).installed, 1);
        {
            let mut world = gv_ecs::World::new();
            let entities = [world.spawn(), world.spawn()];
            for entity in entities {
                world.insert(
                    entity,
                    CharacterMotor {
                        position: Vec3::new(2., 5., 2.),
                        velocity: Vec3::ZERO,
                        speed: 1.,
                        jump_speed: 4.,
                        grounded: false,
                    },
                );
                world.insert(entity, gv_ecs::Transform::default());
            }
            let config = StreamedCharacterConfig {
                motion: SphereMotion { radius: 0.5, skin: 0.01, max_recovery: 1., iterations: 4 },
                min_ground_normal_y: 0.7,
            };
            assert!(step_streamed_sphere_characters_with_config(
                &mut world,
                &terrain,
                &collision,
                0.1,
                &mut MeshQueryScratch::default(),
                |_| MovementInput { wish_direction: Vec3::X, jump: false },
                |entity| (entity == entities[0]).then_some(config),
            ));
            assert!(world.get::<CharacterMotor>(entities[0]).unwrap().position.x > 2.);
            assert_eq!(world.get::<CharacterMotor>(entities[1]).unwrap().position, Vec3::new(2., 5., 2.));
        }
        let mut query = MeshQueryScratch::default();
        let probe = FootGroundProbe { max_drop: 0.5, max_rise: 0.2, min_normal_y: 0.7 };
        {
            use gv_animation::{
                foot_plant::ContactSettings,
                grounded_ik::{GroundedLegs, GroundedScratch, Leg},
                Joint, Skeleton, Transform,
            };
            let skeleton = Skeleton::new(vec![
                Joint { name: "hip".into(), parent: None, rest: Transform::IDENTITY },
                Joint {
                    name: "knee".into(),
                    parent: Some(0),
                    rest: Transform { translation: -Vec3::Y, ..Transform::IDENTITY },
                },
                Joint {
                    name: "foot".into(),
                    parent: Some(1),
                    rest: Transform { translation: -Vec3::Y, ..Transform::IDENTITY },
                },
            ])
            .unwrap();
            let settings = ContactSettings {
                enter_height: 0.05,
                exit_height: 0.1,
                enter_speed: 0.2,
                exit_speed: 0.4,
                enter_seconds: 0.,
                exit_seconds: 0.,
            };
            let mut legs = GroundedLegs::new(
                &skeleton,
                vec![Leg { chain: [0, 1, 2], pole_model: Vec3::Z, local_up: Vec3::Y }],
                settings,
                0.,
                0.,
            )
            .unwrap();
            let pose = skeleton.rest_pose();
            let (mut surfaces, mut output, mut scratch) = (Vec::new(), Vec::new(), GroundedScratch::default());
            for _ in 0..2 {
                let frame = GroundedTerrainFrame {
                    terrain: &terrain,
                    skeleton: &skeleton,
                    pose: &pose,
                    model_to_world: glam::Mat4::from_translation(Vec3::new(2., 5., 2.)),
                    seconds: 0.1,
                    weight: 1.,
                    probe,
                };
                solve_grounded_terrain_into(&mut legs, frame, &mut surfaces, &mut output, &mut scratch).unwrap();
            }
            assert_eq!(surfaces[0].unwrap().height, 3.);
            let mut errors = Vec::new();
            scratch
                .foot_errors_into(&skeleton, &output, glam::Mat4::from_translation(Vec3::new(2., 5., 2.)), &mut errors)
                .unwrap();
            assert_eq!(errors.len(), 1);
            let frame = GroundedTerrainFrame {
                terrain: &terrain,
                skeleton: &skeleton,
                pose: &pose,
                model_to_world: glam::Mat4::from_translation(Vec3::new(2., 5., 2.)),
                seconds: 0.1,
                weight: 1.,
                probe,
            };
            solve_grounded_collision_into(
                &mut legs,
                frame,
                &collision,
                &mut surfaces,
                &mut output,
                &mut scratch,
                &mut query,
            )
            .unwrap();
            assert_eq!(surfaces[0].unwrap().height, 3.);
            let pending = PartitionCollision::new(DVec3::ZERO).unwrap();
            let frame = GroundedTerrainFrame {
                terrain: &terrain,
                skeleton: &skeleton,
                pose: &pose,
                model_to_world: glam::Mat4::from_translation(Vec3::new(2., 5., 2.)),
                seconds: 0.1,
                weight: 1.,
                probe,
            };
            solve_grounded_collision_into(
                &mut legs,
                frame,
                &pending,
                &mut surfaces,
                &mut output,
                &mut scratch,
                &mut query,
            )
            .unwrap();
            assert!(surfaces[0].is_none());
        }
        let sample = probe.sample(&terrain, Vec3::new(2., 3.1, 2.)).unwrap().unwrap();
        assert_eq!(sample.height, 3.);
        assert_eq!(sample.normal, Vec3::Y);
        assert!(probe.sample(&terrain, Vec3::new(2., 4., 2.)).unwrap().is_none());
        assert!(probe.sample(&terrain, Vec3::new(20., 3., 2.)).unwrap().is_none());
        assert!(probe.sample(&terrain, Vec3::NAN).is_err());

        let probe = FootGroundProbe { max_drop: 0.5, max_rise: 0.2, min_normal_y: 0.7 };
        let hit = probe.sample_collision(&terrain, &collision, Vec3::new(2., 3.1, 2.), &mut query).unwrap().unwrap();
        assert!((hit.height - 3.).abs() < 1e-5);
        assert!(hit.normal.y > 0.99);
        assert!(probe.sample_collision(&terrain, &collision, Vec3::new(20., 3., 2.), &mut query).unwrap().is_none());
        let pending = PartitionCollision::new(DVec3::ZERO).unwrap();
        assert!(probe.sample_collision(&terrain, &pending, Vec3::new(2., 3.1, 2.), &mut query).unwrap().is_none());

        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(
            entity,
            CharacterMotor {
                position: Vec3::new(2., 5., 2.),
                velocity: Vec3::ZERO,
                speed: 1.,
                jump_speed: 4.,
                grounded: false,
            },
        );
        world.insert(entity, gv_ecs::Transform::default());
        let config = StreamedCharacterConfig {
            motion: SphereMotion { radius: 0.5, skin: 0.01, max_recovery: 0.1, iterations: 4 },
            min_ground_normal_y: 0.7,
        };
        let animated = world.spawn();
        world.insert(animated, gv_ecs::Transform { translation: Vec3::new(2., 3.51, 2.), ..Default::default() });
        let delta = gv_animation::RootMotion { translation: Vec3::X * 0.5, rotation: glam::Quat::IDENTITY };
        apply_root_motion_streamed(&mut world, animated, &terrain, &collision, config, delta, &mut Default::default())
            .unwrap();
        assert!((world.get::<gv_ecs::Transform>(animated).unwrap().translation.x - 2.5).abs() < 0.01);
        world.despawn(animated);
        for _ in 0..60 {
            step_streamed_sphere_characters(
                &mut world,
                &terrain,
                &collision,
                config,
                1. / 60.,
                &mut Default::default(),
                |_| MovementInput { wish_direction: Vec3::ZERO, jump: false },
            );
        }
        let motor = world.get::<CharacterMotor>(entity).unwrap();
        assert!(motor.grounded && motor.position.y >= 3.5 && motor.position.y < 3.53);
        let before = motor.position;
        let mut origin = gv_core::world_origin::WorldOrigin::new(10., 10.).unwrap();
        let plan = origin.plan_rebase(DVec3::X * 12.).unwrap();
        rebase_streamed_characters(&mut origin, &mut world, &terrain, &mut collision, plan).unwrap();
        assert_eq!(origin.position(), DVec3::X * 10.);
        assert_eq!(collision.origin(), origin.position());
        assert_eq!(world.get::<CharacterMotor>(entity).unwrap().position, before - Vec3::X * 10.);
        assert!(rebase_streamed_characters(&mut origin, &mut world, &terrain, &mut collision, plan).is_err());
        let hit = collision
            .sweep_sphere(DVec3::new(2., 5., 2.), DVec3::new(2., 1., 2.), 0.5, &mut Default::default())
            .unwrap();
        assert!((hit.point.y - 3.).abs() < 1e-5);
        #[cfg(feature = "async-streamed-collision")]
        {
            use gv_world::{
                partition_collision::AsyncPartitionCollision,
                streamed_collision_world::{StreamedCollisionBudgets, StreamedCollisionWorld},
            };
            let mut background =
                AsyncPartitionCollision::new(DVec3::ZERO, std::sync::Arc::new(gv_jobs::JobPool::new(1)), 2).unwrap();
            background.update(&terrain, &changes, &[], 0, 0);
            let mut streamed = StreamedCollisionWorld::new(stream, terrain, background);
            let mut origin = gv_core::world_origin::WorldOrigin::new(10., 10.).unwrap();
            let mut ecs = gv_ecs::World::new();
            let character = ecs.spawn();
            ecs.insert(character, gv_ecs::Transform::default());
            let plan = origin.plan_rebase(DVec3::X * 12.).unwrap();
            rebase_async_streamed_characters(&mut origin, &mut ecs, &mut streamed, plan).unwrap();
            assert_eq!(streamed.collision().origin(), origin.position());
            assert!(!streamed.collision().ready(id));
            assert!(rebase_async_streamed_characters(&mut origin, &mut ecs, &mut streamed, plan).is_err());
            let budgets = StreamedCollisionBudgets {
                asset_submit: 2,
                asset_complete: 2,
                terrain_decode: 1,
                collision_submit: 1,
                collision_complete: 1,
            };
            let deadline = Instant::now() + Duration::from_secs(5);
            while !streamed.collision().ready(id) && Instant::now() < deadline {
                streamed.update(&[cell], &[], budgets, Some(id)).unwrap();
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(streamed.collision().ready(id));
            let local = Vec3::new(-8., 5., 2.);
            ecs.get_mut::<gv_ecs::Transform>(character).unwrap().translation = local;
            ecs.insert(
                character,
                CharacterMotor { position: local, velocity: Vec3::ZERO, speed: 1., jump_speed: 4., grounded: false },
            );
            for _ in 0..60 {
                assert!(step_async_streamed_characters(
                    &mut ecs,
                    &streamed,
                    config,
                    1. / 60.,
                    &mut Default::default(),
                    |_| MovementInput { wish_direction: Vec3::ZERO, jump: false },
                ));
            }
            let motor = ecs.get::<CharacterMotor>(character).unwrap();
            assert!(motor.grounded && motor.position.y >= 3.5 && motor.position.y < 3.53);
            assert_eq!(ecs.get::<gv_ecs::Transform>(character).unwrap().translation, motor.position);
            let delta = gv_animation::RootMotion { translation: Vec3::X * 0.25, rotation: glam::Quat::IDENTITY };
            apply_root_motion_async_streamed(&mut ecs, character, &streamed, config, delta, &mut Default::default())
                .unwrap();
            let motor = ecs.get::<CharacterMotor>(character).unwrap();
            assert_eq!(ecs.get::<gv_ecs::Transform>(character).unwrap().translation, motor.position);
            assert!((motor.position.x + 7.75).abs() < 0.01);
            let handle = StreamedWorldHandle(std::sync::Arc::new(std::sync::Mutex::new(streamed)));
            ecs.insert_resource(handle);
            ecs.insert_resource(StreamedWorldRequest { roots: vec![cell], edited: vec![], budgets, camera: Some(id) });
            let mut streaming_schedule = gv_ecs::schedule::Schedule::default();
            assert!(register_streamed_world_system(&mut streaming_schedule));
            streaming_schedule.run(&mut ecs).unwrap();
            assert!(ecs.resource::<gv_world::streamed_collision_world::StreamedCollisionFrame>().is_some());
            ecs.resource_mut::<StreamedWorldRequest>().unwrap().roots =
                vec![gv_world::partition::Cell { x: 99, z: 99 }];
            assert!(streaming_schedule.run(&mut ecs).is_err());
            assert!(ecs.resource::<gv_world::streamed_collision_world::StreamedCollisionFrame>().is_some());
            ecs.resource_mut::<StreamedWorldRequest>().unwrap().roots = vec![cell];
            let store_dir = path.with_extension("terrain-store");
            let store =
                gv_world::terrain_edit_store::TerrainEditStore::for_revision(&store_dir, "test", 100, 1_000_000)
                    .unwrap();
            ecs.resource::<StreamedWorldHandle>()
                .unwrap()
                .0
                .lock()
                .unwrap()
                .edit_region(id, |region| region.heights.fill(3.1))
                .unwrap();
            assert!(streaming_schedule.run(&mut ecs).is_err());
            ecs.insert_resource(StreamedPersistence {
                store: std::sync::Mutex::new(store),
                budgets: gv_world::streamed_collision_world::TerrainPersistenceBudgets { save: 0, restore: 1 },
            });
            streaming_schedule.run(&mut ecs).unwrap();
            assert!(matches!(
                ecs.resource::<StreamedUpdateState>(),
                Some(StreamedUpdateState::WaitingForSaves { remaining: 1, .. })
            ));
            ecs.resource_mut::<StreamedPersistence>().unwrap().budgets.save = 1;
            streaming_schedule.run(&mut ecs).unwrap();
            assert!(matches!(ecs.resource::<StreamedUpdateState>(), Some(StreamedUpdateState::Advanced)));
            assert!(store_dir.starts_with(std::env::temp_dir()));
            std::fs::remove_dir_all(store_dir).unwrap();
            ecs.insert_resource(crate::CharacterFrame { dt: 1. / 60., inputs: Default::default() });
            let mut schedule = gv_ecs::schedule::Schedule::default();
            assert!(register_streamed_character_system(&mut schedule, config));
            assert!(!register_streamed_character_system(&mut schedule, config));
            schedule.run(&mut ecs).unwrap();
            assert!(ecs.resource::<crate::CharacterFrame>().is_some());
            ecs.resource_mut::<crate::CharacterFrame>().unwrap().dt = f32::NAN;
            let position = ecs.get::<CharacterMotor>(character).unwrap().position;
            assert!(schedule.run(&mut ecs).is_err());
            assert!(ecs.resource::<crate::CharacterFrame>().is_some());
            assert_eq!(ecs.get::<CharacterMotor>(character).unwrap().position, position);
            let mut actions = crate::CharacterActions { dt: f32::NAN, frames: Default::default() };
            actions.frames.insert(
                character,
                crate::action_state::ActionFrame {
                    held: vec![crate::Action::MoveForward],
                    pressed: vec![crate::Action::Jump],
                    released: vec![crate::Action::Fire],
                },
            );
            ecs.insert_resource(actions);
            let mut action_schedule = gv_ecs::schedule::Schedule::default();
            assert!(register_streamed_action_system(&mut action_schedule, config));
            assert!(action_schedule.run(&mut ecs).is_err());
            assert_eq!(ecs.resource::<crate::CharacterActions>().unwrap().frames[&character].pressed.len(), 1);
            ecs.resource_mut::<crate::CharacterActions>().unwrap().dt = 1. / 60.;
            action_schedule.run(&mut ecs).unwrap();
            let frame = &ecs.resource::<crate::CharacterActions>().unwrap().frames[&character];
            assert!(frame.pressed.is_empty() && frame.released.is_empty());
            assert_eq!(frame.held, [crate::Action::MoveForward]);
        }
        #[cfg(not(feature = "async-streamed-collision"))]
        drop(stream);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn missing_collision_rejects_animated_motion() {
        let terrain = PartitionTerrain::new(3).unwrap();
        let collision = PartitionCollision::new(DVec3::ZERO).unwrap();
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        world.insert(entity, gv_ecs::Transform::default());
        let config = StreamedCharacterConfig {
            motion: SphereMotion { radius: 0.5, skin: 0.01, max_recovery: 1., iterations: 4 },
            min_ground_normal_y: 0.7,
        };
        let delta = gv_animation::RootMotion { translation: Vec3::X, rotation: glam::Quat::IDENTITY };
        assert!(apply_root_motion_streamed(
            &mut world,
            entity,
            &terrain,
            &collision,
            config,
            delta,
            &mut Default::default()
        )
        .is_err());
        assert_eq!(*world.get::<gv_ecs::Transform>(entity).unwrap(), gv_ecs::Transform::default());
        use gv_animation::{
            events::EventTrack, player::PlaybackClock, AnimationClip, Joint, Keyframe, Playback, Skeleton, Transform,
        };
        let skeleton =
            Skeleton::new(vec![Joint { name: "root".into(), parent: None, rest: Transform::IDENTITY }]).unwrap();
        let clip = AnimationClip::new(
            1.,
            vec![vec![
                Keyframe { time: 0., local: Transform::IDENTITY },
                Keyframe { time: 1., local: Transform { translation: Vec3::X, ..Transform::IDENTITY } },
            ]],
        )
        .unwrap();
        let events = EventTrack::new(1., vec![]).unwrap();
        let mut clock = PlaybackClock::for_clip(&clip, Playback::Loop).unwrap();
        let checkpoint = clock.state();
        let mut pose = Vec::new();
        let mut markers = Vec::new();
        assert!(advance_character_streamed(
            &mut world,
            entity,
            &terrain,
            &collision,
            config,
            &mut Default::default(),
            &mut clock,
            0.5,
            &clip,
            &skeleton,
            0,
            &events,
            4,
            &mut pose,
            &mut markers
        )
        .is_err());
        assert_eq!(clock.state(), checkpoint);
        assert!(pose.is_empty() && markers.is_empty());
        assert_eq!(*world.get::<gv_ecs::Transform>(entity).unwrap(), gv_ecs::Transform::default());
    }

    #[test]
    fn missing_collision_preserves_motor_and_transform() {
        let terrain = PartitionTerrain::new(3).unwrap();
        let collision = PartitionCollision::new(DVec3::ZERO).unwrap();
        let mut world = gv_ecs::World::new();
        let entity = world.spawn();
        let motor =
            CharacterMotor { position: Vec3::Y, velocity: Vec3::ZERO, speed: 2., jump_speed: 4., grounded: false };
        world.insert(entity, motor);
        world.insert(entity, gv_ecs::Transform::default());
        let motion = SphereMotion { radius: 0.5, skin: 0.01, max_recovery: 1., iterations: 4 };
        assert!(step_streamed_sphere_characters(
            &mut world,
            &terrain,
            &collision,
            StreamedCharacterConfig { motion, min_ground_normal_y: 0.7 },
            1. / 60.,
            &mut Default::default(),
            |_| MovementInput { wish_direction: Vec3::X, jump: false },
        ));
        assert_eq!(world.get::<CharacterMotor>(entity).unwrap().position, motor.position);
        assert_eq!(world.get::<gv_ecs::Transform>(entity).unwrap().translation, Vec3::ZERO);
    }
}
