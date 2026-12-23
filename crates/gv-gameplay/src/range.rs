//! Switchyard, a fixed-tick single-player aim drill.
use super::{CharacterMotor, MovementInput};
use glam::{Vec2, Vec3};
use gv_physics::{Bounds, Ray};

pub const HZ: u32 = 128;
pub const LIMIT: u32 = HZ * 45;
pub const COVER: [Bounds; 4] = [
    Bounds { center: Vec3::new(-4., 1., -3.), half: Vec3::new(1.4, 1., 0.65) },
    Bounds { center: Vec3::new(4., 1., -3.), half: Vec3::new(1.4, 1., 0.65) },
    Bounds { center: Vec3::new(0., 1.25, -9.), half: Vec3::new(1.8, 1.25, 0.65) },
    Bounds { center: Vec3::new(-6., 1., -13.), half: Vec3::new(1., 1., 1.) },
];

pub struct Drill {
    pub player: CharacterMotor,
    pub targets: [Option<Bounds>; 6],
    pub elapsed: u32,
    pub shots: u32,
    next_shot: u32,
}

impl Default for Drill {
    fn default() -> Self {
        Self {
            player: CharacterMotor {
                position: Vec3::Z * 5.,
                velocity: Vec3::ZERO,
                speed: 6.,
                jump_speed: 4.5,
                grounded: true,
            },
            targets: [
                [0., 1.6, -5.],
                [-7., 1.5, -7.],
                [7., 1.6, -9.],
                [-3., 1.5, -16.],
                [3., 2., -17.],
                [0., 1.6, -18.],
            ]
            .map(|p| Some(Bounds { center: p.into(), half: Vec3::new(0.46, 0.65, 0.12) })),
            elapsed: 0,
            shots: 0,
            next_shot: 0,
        }
    }
}

impl Drill {
    pub fn eye(&self) -> Vec3 {
        self.player.position + Vec3::Y * 1.6
    }
    pub fn remaining(&self) -> usize {
        self.targets.iter().flatten().count()
    }
    pub fn finished(&self) -> bool {
        self.remaining() == 0 || self.elapsed >= LIMIT
    }
    pub fn step(&mut self, axes: Vec2, yaw: f32, pitch: f32, jump: bool, fire: bool) {
        if self.finished() || !axes.is_finite() || !yaw.is_finite() || !pitch.is_finite() {
            return;
        }
        let (s, c) = yaw.sin_cos();
        let forward = Vec3::new(s, 0., -c);
        let wish_direction = axes.y * forward + axes.x * Vec3::new(c, 0., s);
        let old = self.player.position;
        self.player.step(MovementInput { wish_direction, jump }, 1. / HZ as f32);
        let desired = self.player.position;
        let mut p = Vec3::new(old.x, desired.y, old.z);
        for axis in [0, 2] {
            p[axis] = desired[axis].clamp(if axis == 0 { -8.6 } else { -19.6 }, 8.6);
            if COVER.iter().chain(self.targets.iter().flatten()).any(|b| {
                let d = (p - b.center).abs() - b.half;
                d.x < 0.33 && d.z < 0.33 && p.y < b.center.y + b.half.y && p.y + 1.8 > b.center.y - b.half.y
            }) {
                p[axis] = old[axis];
                self.player.velocity[axis] = 0.;
            }
        }
        self.player.position = p;
        if fire && self.elapsed >= self.next_shot {
            self.shots += 1;
            self.next_shot = self.elapsed + 16;
            let ray =
                Ray { origin: self.eye(), direction: forward * pitch.cos() + Vec3::Y * pitch.sin(), max_distance: 50. };
            let mut nearest = COVER.iter().filter_map(|b| b.hit(ray)).fold(ray.max_distance, f32::min);
            let mut hit = None;
            for (i, target) in self.targets.iter().enumerate() {
                if let Some(t) = target.and_then(|b| b.hit(ray)) {
                    if t < nearest {
                        nearest = t;
                        hit = Some(i)
                    }
                }
            }
            if let Some(i) = hit {
                self.targets[i] = None
            }
        }
        self.elapsed += 1;
    }
}

#[test]
fn cover_blocks_second_target_and_player() {
    let mut d = Drill::default();
    d.step(Vec2::ZERO, 0., 0., false, true);
    assert_eq!(d.remaining(), 5);
    for _ in 0..384 {
        d.step(Vec2::Y, 0., 0., false, true)
    }
    assert_eq!(d.shots, 25);
    assert_eq!(d.remaining(), 5);
    assert!((-8.1..-7.9).contains(&d.player.position.z));
}

#[test]
fn timeout_stops_input() {
    let mut d = Drill { elapsed: LIMIT, ..Default::default() };
    d.step(Vec2::Y, 0., 0., true, true);
    assert_eq!(d.shots, 0);
    assert_eq!(d.player.position, Vec3::Z * 5.);
}

#[test]
fn complete_by_flanking_both_sides() {
    let mut d = Drill::default();
    let run = |d: &mut Drill, axes: Vec2, n: usize| {
        for _ in 0..n {
            d.step(axes, 0., 0., false, false)
        }
    };
    let shoot = |d: &mut Drill, i: usize| {
        let aim = d.targets[i].unwrap().center - d.eye();
        d.step(Vec2::ZERO, aim.x.atan2(-aim.z), aim.normalize().y.asin(), false, true);
        assert!(d.targets[i].is_none(), "target {i} from {:?}", d.eye());
        run(d, Vec2::ZERO, 16);
    };
    shoot(&mut d, 0);
    run(&mut d, -Vec2::X, 164);
    shoot(&mut d, 1);
    run(&mut d, Vec2::Y, 265);
    run(&mut d, Vec2::X, 84);
    shoot(&mut d, 3);
    shoot(&mut d, 5);
    run(&mut d, Vec2::X, 244);
    shoot(&mut d, 2);
    shoot(&mut d, 4);
    assert!(d.finished());
    assert_eq!(d.shots, 6);
    assert!(d.elapsed < LIMIT);
    let end = d.elapsed;
    run(&mut d, Vec2::Y, 128);
    assert_eq!(d.elapsed, end);
    let fresh = Drill::default();
    assert_eq!((fresh.remaining(), fresh.elapsed, fresh.shots), (6, 0, 0));
}
