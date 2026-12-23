//! Bounded sphere movement against static triangle meshes.
use crate::static_scene::StaticMeshScene;
use crate::triangle_mesh::{MeshQueryScratch, MeshSweepHit, SphereContact, TriangleMesh};

/// Static collision queries used by sphere movement. Returned normals must be unit length.
pub trait SphereQueries {
    fn contact(&self, center: Vec3, radius: f32, scratch: &mut MeshQueryScratch) -> Option<SphereContact>;
    fn sweep(&self, start: Vec3, end: Vec3, radius: f32, scratch: &mut MeshQueryScratch) -> Option<MeshSweepHit>;
}

impl SphereQueries for TriangleMesh {
    fn contact(&self, center: Vec3, radius: f32, scratch: &mut MeshQueryScratch) -> Option<SphereContact> {
        self.sphere_contact_with_scratch(center, radius, scratch)
    }

    fn sweep(&self, start: Vec3, end: Vec3, radius: f32, scratch: &mut MeshQueryScratch) -> Option<MeshSweepHit> {
        self.sweep_sphere_with_scratch(start, end, radius, scratch)
    }
}

impl SphereQueries for StaticMeshScene {
    fn contact(&self, center: Vec3, radius: f32, scratch: &mut MeshQueryScratch) -> Option<SphereContact> {
        self.sphere_contact(center, radius, scratch).map(|hit| hit.contact)
    }

    fn sweep(&self, start: Vec3, end: Vec3, radius: f32, scratch: &mut MeshQueryScratch) -> Option<MeshSweepHit> {
        self.sweep_sphere(start, end, radius, scratch).map(|hit| hit.hit)
    }
}
/// Apply one collision filter consistently during recovery and sliding.
/// The predicate should remain stable throughout a movement call.
pub struct FilteredStaticScene<'a, F> {
    scene: &'a StaticMeshScene,
    include: F,
}

impl<'a, F: Fn(u64) -> bool> FilteredStaticScene<'a, F> {
    pub fn new(scene: &'a StaticMeshScene, include: F) -> Self {
        Self { scene, include }
    }
}

impl<F: Fn(u64) -> bool> SphereQueries for FilteredStaticScene<'_, F> {
    fn contact(&self, center: Vec3, radius: f32, scratch: &mut MeshQueryScratch) -> Option<SphereContact> {
        self.scene.sphere_contact_filtered(center, radius, scratch, &self.include).map(|hit| hit.contact)
    }

    fn sweep(&self, start: Vec3, end: Vec3, radius: f32, scratch: &mut MeshQueryScratch) -> Option<MeshSweepHit> {
        self.scene.sweep_sphere_filtered(start, end, radius, scratch, &self.include).map(|hit| hit.hit)
    }
}

use glam::Vec3;

#[derive(Debug, Clone, Copy)]
pub struct SphereMotion {
    pub radius: f32,
    pub skin: f32,
    pub max_recovery: f32,
    pub iterations: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct SphereMove {
    pub position: Vec3,
    /// Remaining displacement when the iteration budget was exhausted.
    pub remaining: Vec3,
    pub last_normal: Option<Vec3>,
    pub recovered: bool,
}

/// A validated contact encountered during movement.
#[derive(Debug, Clone, Copy)]
pub enum SphereMovementContact {
    Recovery(SphereContact),
    Sweep(MeshSweepHit),
}

impl SphereMotion {
    /// Check the shared limits used by static and streamed movement.
    pub fn is_valid(self) -> bool {
        self.radius.is_finite()
            && self.radius > 0.
            && self.skin.is_finite()
            && self.skin > 0.
            && self.max_recovery.is_finite()
            && self.max_recovery >= 0.
            && (1..=16).contains(&self.iterations)
    }

    /// Recover initial overlap and slide along contacts. Invalid inputs fail
    /// without changing the caller's position.
    pub fn move_on_mesh(
        self,
        mesh: &(impl SphereQueries + ?Sized),
        start: Vec3,
        displacement: Vec3,
        scratch: &mut MeshQueryScratch,
    ) -> Option<SphereMove> {
        self.move_with_contacts(mesh, start, displacement, scratch, |_| {})
    }

    /// Report validated recovery and sweep contacts in encounter order.
    /// The callback may receive contacts even if a later query fails.
    pub fn move_with_contacts(
        self,
        mesh: &(impl SphereQueries + ?Sized),
        start: Vec3,
        displacement: Vec3,
        scratch: &mut MeshQueryScratch,
        mut contact_event: impl FnMut(SphereMovementContact),
    ) -> Option<SphereMove> {
        if !start.is_finite() || !displacement.is_finite() || !self.is_valid() {
            return None;
        }
        let mut position = start;
        let mut recovery = 0.;
        let mut last_normal = None;
        for _ in 0..self.iterations {
            let Some(contact) = mesh.contact(position, self.radius, scratch) else { break };
            if !contact.penetration.is_finite()
                || !contact.point.is_finite()
                || !contact.normal.is_finite()
                || !contact.normal.is_normalized()
            {
                return None;
            }
            if contact.penetration <= 0. {
                break;
            }
            contact_event(SphereMovementContact::Recovery(contact));
            let correction = contact.penetration + self.skin;
            if recovery + correction > self.max_recovery {
                return Some(SphereMove { position, remaining: displacement, last_normal, recovered: false });
            }
            position += contact.normal * correction;
            if !position.is_finite() {
                return None;
            }
            recovery += correction;
            last_normal = Some(contact.normal);
        }
        if let Some(contact) = mesh.contact(position, self.radius, scratch) {
            if !contact.penetration.is_finite()
                || !contact.point.is_finite()
                || !contact.normal.is_finite()
                || !contact.normal.is_normalized()
            {
                return None;
            }
            if contact.penetration > 0. {
                return Some(SphereMove { position, remaining: displacement, last_normal, recovered: false });
            }
        }
        let mut remaining = displacement;
        for _ in 0..self.iterations {
            if remaining == Vec3::ZERO {
                remaining = Vec3::ZERO;
                break;
            }
            let end = position + remaining;
            if !end.is_finite() {
                return None;
            }
            let Some(hit) = mesh.sweep(position, end, self.radius, scratch) else {
                position = end;
                remaining = Vec3::ZERO;
                break;
            };
            if !hit.fraction.is_finite()
                || !hit.point.is_finite()
                || !(0. ..=1.).contains(&hit.fraction)
                || !hit.normal.is_finite()
                || !hit.normal.is_normalized()
            {
                return None;
            }
            contact_event(SphereMovementContact::Sweep(hit));
            position += remaining * hit.fraction;
            position += hit.normal * self.skin;
            if !position.is_finite() {
                return None;
            }
            remaining *= 1. - hit.fraction;
            let inward = remaining.dot(hit.normal);
            if inward < 0. {
                remaining -= hit.normal * inward;
            }
            last_normal = Some(hit.normal);
        }
        Some(SphereMove { position, remaining, last_normal, recovered: true })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn movement_reports_recovery_and_sweep_contacts() {
        let floor =
            TriangleMesh::new(&[Vec3::new(-5., 0., -5.), Vec3::new(5., 0., -5.), Vec3::new(0., 0., 5.)], &[0, 1, 2])
                .unwrap();
        let motion = SphereMotion { radius: 0.5, skin: 0.01, max_recovery: 1., iterations: 4 };
        let mut scratch = MeshQueryScratch::default();
        let mut events = Vec::new();
        let recovered =
            motion.move_with_contacts(&floor, Vec3::Y * 0.25, Vec3::ZERO, &mut scratch, |e| events.push(e)).unwrap();
        assert!(recovered.recovered);
        assert!(matches!(events.as_slice(), [SphereMovementContact::Recovery(_)]));
        events.clear();
        let moved =
            motion.move_with_contacts(&floor, Vec3::Y * 2., -Vec3::Y * 3., &mut scratch, |e| events.push(e)).unwrap();
        assert!(moved.position.y >= 0.5);
        assert!(matches!(events.as_slice(), [SphereMovementContact::Sweep(_)]));
    }

    #[test]
    fn filtered_movement_uses_the_same_layers_for_recovery_and_sweeps() {
        let floor = crate::triangle_mesh::TriangleMesh::new(
            &[Vec3::new(-5., 0., -5.), Vec3::new(5., 0., -5.), Vec3::new(0., 0., 5.)],
            &[0, 1, 2],
        )
        .unwrap();
        let scene = StaticMeshScene::new([(7, floor)]).unwrap();
        let solid = FilteredStaticScene::new(&scene, |id| id == 7);
        let ignored = FilteredStaticScene::new(&scene, |_| false);
        let motion = SphereMotion { radius: 0.5, skin: 0.01, max_recovery: 1., iterations: 4 };
        let mut scratch = MeshQueryScratch::default();
        let hit = motion.move_on_mesh(&solid, Vec3::Y * 2., -Vec3::Y * 3., &mut scratch).unwrap();
        assert!(hit.position.y >= 0.5);
        let pass = motion.move_on_mesh(&ignored, Vec3::Y * 2., -Vec3::Y * 3., &mut scratch).unwrap();
        assert_eq!(pass.position, -Vec3::Y);
        let overlap = motion.move_on_mesh(&ignored, Vec3::Y * 0.25, Vec3::ZERO, &mut scratch).unwrap();
        assert_eq!(overlap.position, Vec3::Y * 0.25);
    }

    #[test]
    fn invalid_query_results_are_rejected() {
        struct InvalidQuery;
        impl SphereQueries for InvalidQuery {
            fn contact(&self, _: Vec3, _: f32, _: &mut MeshQueryScratch) -> Option<SphereContact> {
                None
            }
            fn sweep(&self, _: Vec3, _: Vec3, _: f32, _: &mut MeshQueryScratch) -> Option<MeshSweepHit> {
                Some(MeshSweepHit { triangle: 0, fraction: f32::NAN, point: Vec3::ZERO, normal: Vec3::Y })
            }
        }
        let motion = SphereMotion { radius: 0.5, skin: 0.01, max_recovery: 1., iterations: 4 };
        assert!(motion.move_on_mesh(&InvalidQuery, Vec3::ZERO, Vec3::X, &mut MeshQueryScratch::default()).is_none());
    }

    #[test]
    fn non_unit_query_normals_are_rejected() {
        struct BadNormals(bool);
        impl SphereQueries for BadNormals {
            fn contact(&self, _: Vec3, _: f32, _: &mut MeshQueryScratch) -> Option<SphereContact> {
                self.0.then_some(SphereContact {
                    triangle: 0,
                    point: Vec3::ZERO,
                    normal: Vec3::Y * 2.,
                    penetration: 0.1,
                })
            }
            fn sweep(&self, _: Vec3, _: Vec3, _: f32, _: &mut MeshQueryScratch) -> Option<MeshSweepHit> {
                Some(MeshSweepHit { triangle: 0, fraction: 0.5, point: Vec3::ZERO, normal: Vec3::ZERO })
            }
        }
        let motion = SphereMotion { radius: 0.5, skin: 0.01, max_recovery: 1., iterations: 4 };
        for contact in [false, true] {
            assert!(motion
                .move_on_mesh(&BadNormals(contact), Vec3::ZERO, Vec3::X, &mut MeshQueryScratch::default())
                .is_none());
        }
    }

    #[test]
    fn invalid_final_contact_is_rejected() {
        use std::cell::Cell;
        struct ChangingQuery(Cell<u32>);
        impl SphereQueries for ChangingQuery {
            fn contact(&self, _: Vec3, _: f32, _: &mut MeshQueryScratch) -> Option<SphereContact> {
                let count = self.0.get();
                self.0.set(count + 1);
                (count > 0).then_some(SphereContact {
                    triangle: 0,
                    point: Vec3::ZERO,
                    normal: Vec3::Y,
                    penetration: f32::NAN,
                })
            }
            fn sweep(&self, _: Vec3, _: Vec3, _: f32, _: &mut MeshQueryScratch) -> Option<MeshSweepHit> {
                None
            }
        }
        let motion = SphereMotion { radius: 0.5, skin: 0.01, max_recovery: 1., iterations: 4 };
        assert!(motion
            .move_on_mesh(&ChangingQuery(Cell::new(0)), Vec3::ZERO, Vec3::X, &mut MeshQueryScratch::default())
            .is_none());
    }

    #[test]
    fn sub_skin_displacement_is_preserved() {
        let mesh = TriangleMesh::new(&[Vec3::ZERO, Vec3::X, Vec3::Z], &[0, 1, 2]).unwrap();
        let motion = SphereMotion { radius: 0.5, skin: 0.01, max_recovery: 1., iterations: 4 };
        let start = Vec3::Y * 2.;
        let delta = Vec3::X * 0.001;
        let result = motion.move_on_mesh(&mesh, start, delta, &mut MeshQueryScratch::default()).unwrap();
        assert_eq!(result.position, start + delta);
        assert_eq!(result.remaining, Vec3::ZERO);
    }

    #[test]
    fn slides_and_recovers_with_bounded_work() {
        let mesh = TriangleMesh::new(
            &[Vec3::new(-10., 0., -10.), Vec3::new(10., 0., -10.), Vec3::new(0., 0., 10.)],
            &[0, 1, 2],
        )
        .unwrap();
        let motion = SphereMotion { radius: 0.5, skin: 0.01, max_recovery: 1., iterations: 4 };
        let mut scratch = MeshQueryScratch::default();
        let result = motion.move_on_mesh(&mesh, Vec3::Y * 2., Vec3::new(1., -3., 0.), &mut scratch).unwrap();
        assert!(result.recovered);
        assert!((result.position.x - 1.).abs() < 0.01);
        assert!(result.position.y >= 0.5);
        let recovered = motion.move_on_mesh(&mesh, Vec3::Y * 0.25, Vec3::ZERO, &mut scratch).unwrap();
        assert!(recovered.recovered && recovered.position.y >= 0.5);
        let blocked = SphereMotion { max_recovery: 0.1, ..motion }
            .move_on_mesh(&mesh, Vec3::Y * 0.25, Vec3::ZERO, &mut scratch)
            .unwrap();
        assert!(!blocked.recovered);
        assert!(motion.move_on_mesh(&mesh, Vec3::NAN, Vec3::ZERO, &mut scratch).is_none());
    }
}
