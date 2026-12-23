use super::{BoxInstance, Drill, Vec2, Vec3, CYAN, GOLD, HZ, LIMIT, STEEL};
use gv_physics::{Bounds, Ray};
use gv_terrain::{IVec2Compat, RegionId, TerrainRegion};

#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Range,
    Basin,
    Ridge,
}

pub enum Game {
    Range(Drill),
    Outside(Outside),
}

const ROUTE: [Vec2; 4] = [Vec2::new(0., 10.), Vec2::new(-12., 0.), Vec2::new(9., -10.), Vec2::new(0., -26.)];

pub struct Outside {
    mode: Mode,
    pos: Vec2,
    ticks: u32,
    objective: usize,
    health: i32,
    stamina: f32,
    terrain: TerrainRegion,
    opponents: Vec<Vec2>,
    walls: Vec<Bounds>,
    shots: u32,
    next_shot: u32,
}

fn world(p: Vec2, y: f32) -> Vec3 {
    Vec3::new(p.x, y, p.y)
}
fn horizontal(p: Vec3) -> Vec2 {
    Vec2::new(p.x, p.z)
}

impl Outside {
    fn new(mode: Mode) -> Self {
        let mut terrain = TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), glam::UVec2::splat(61));
        let mut opponents = Vec::new();
        if mode == Mode::Ridge {
            for z in 0..61 {
                for x in 0..61 {
                    let a = x as f32 - 30.;
                    let b = z as f32 - 30.;
                    terrain.heights[z * 61 + x] = (30. - b) * 0.115 + 1.65 * (a * 0.18).sin() * (b * 0.21).cos();
                }
            }
        } else {
            for i in 0..11 {
                opponents.push(Vec2::from_angle(i as f32 * std::f32::consts::TAU / 11.) * 26.)
            }
        }
        Self {
            mode,
            terrain,
            opponents,
            pos: Vec2::new(0., if mode == Mode::Ridge { 25. } else { 8. }),
            ticks: 0,
            objective: 0,
            health: 100,
            stamina: 100.,
            walls: Vec::with_capacity(8),
            shots: 0,
            next_shot: 0,
        }
    }
    fn height(&self, p: Vec2) -> f32 {
        let p = (p + 30.).clamp(Vec2::ZERO, Vec2::splat(59.999));
        let i = p.y as usize * 61 + p.x as usize;
        let h = &self.terrain.heights;
        let f = p.fract();
        let row = |i: usize| h[i] * (1. - f.x) + h[i + 1] * f.x;
        row(i) * (1. - f.y) + row(i + 61) * f.y
    }
    fn radius(&self) -> f32 {
        (30. - self.seconds() * 0.85).max(3.)
    }
    fn seconds(&self) -> f32 {
        self.ticks as f32 / HZ as f32
    }
    fn rain(&self) -> bool {
        (self.ticks / (HZ * 7)) % 2 == 1
    }
    fn won(&self) -> bool {
        if self.mode == Mode::Ridge {
            self.objective == ROUTE.len()
        } else {
            self.opponents.is_empty() && self.health > 0
        }
    }
    fn eye(&self) -> Vec3 {
        world(self.pos, self.height(self.pos) + 1.65)
    }
    fn bot(p: Vec2) -> Bounds {
        Bounds { center: world(p, 1.), half: Vec3::new(0.52, 1., 0.52) }
    }
    fn blocked(&self, p: Vec2) -> bool {
        self.walls.iter().any(|wall| ((horizontal(wall.center) - p).abs() - horizontal(wall.half)).max_element() < 0.36)
    }
    fn step(&mut self, axes: Vec2, yaw: f32, pitch: f32, action: bool, fire: bool) {
        self.ticks += 1;
        let dt = 1. / HZ as f32;
        let forward = Vec2::new(yaw.sin(), -yaw.cos());
        let movement = (forward * axes.y + forward.perp() * axes.x).clamp_length_max(1.);
        if self.mode == Mode::Ridge {
            let slope = (self.height(self.pos + movement) - self.height(self.pos)).max(0.);
            let boost = fire && self.stamina > 1. && movement.length_squared() > 0.;
            let pace = if boost { 7. } else { 3.8 };
            self.stamina = (self.stamina + dt * if boost { -21. } else { 7. }).clamp(0., 100.);
            let grip = if self.rain() { 0.72 } else { 1. };
            self.pos =
                (self.pos + movement * dt * pace * grip / (1. + slope * 2.)).clamp(Vec2::splat(-29.), Vec2::splat(29.));
            if self.pos.distance(ROUTE[self.objective]) < 1.8 {
                self.objective += 1
            }
            return;
        }
        let next = (self.pos + movement * dt * 6.).clamp(Vec2::splat(-29.), Vec2::splat(29.));
        if !self.blocked(next) {
            self.pos = next
        }
        if action && self.walls.len() < 8 {
            let p = self.pos + forward * 2.;
            let half =
                if forward.x.abs() > forward.y.abs() { Vec3::new(0.2, 1.2, 1.7) } else { Vec3::new(1.7, 1.2, 0.2) };
            self.walls.push(Bounds { center: world(p, 1.2), half });
        }
        if fire && self.ticks >= self.next_shot {
            self.next_shot = self.ticks + 20;
            self.shots += 1;
            let ray =
                Ray { origin: self.eye(), direction: world(forward * pitch.cos(), pitch.sin()), max_distance: 90. };
            let limit = self.walls.iter().filter_map(|b| b.hit(ray)).fold(90f32, f32::min);
            let hit = self
                .opponents
                .iter()
                .enumerate()
                .filter_map(|(i, &p)| Self::bot(p).hit(ray).map(|t| (i, t)))
                .filter(|(_, t)| *t < limit)
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((i, _)) = hit {
                self.opponents.swap_remove(i);
            }
        }
        let radius = self.radius();
        let hurt = self.ticks.is_multiple_of(HZ);
        if hurt && self.pos.length() > radius {
            self.health -= 12
        }
        for i in 0..self.opponents.len() {
            let p = self.opponents[i];
            let dst = if p.length() > radius - 1. { Vec2::ZERO } else { self.pos };
            let next = p + (dst - p).clamp_length_max(2.35 * dt);
            if !self.blocked(next) && next.distance(self.pos) > 0.95 {
                self.opponents[i] = next
            }
            if hurt && self.pos.distance(self.opponents[i]) < 1.25 {
                self.health -= 10
            }
        }
        if hurt {
            self.opponents.retain(|p| p.length() < radius + 2.)
        }
    }
}

impl Game {
    pub fn new(mode: Mode) -> Self {
        if mode == Mode::Range {
            Self::Range(Drill::default())
        } else {
            Self::Outside(Outside::new(mode))
        }
    }
    pub fn won(&self) -> bool {
        match self {
            Self::Range(d) => d.remaining() == 0,
            Self::Outside(g) => g.won(),
        }
    }
    pub fn bearing(&self, yaw: f32) -> Option<(i16, i16)> {
        let Self::Outside(g) = self else { return None };
        if g.mode != Mode::Ridge {
            return None;
        }
        let delta = *ROUTE.get(g.objective)? - g.pos;
        let angle = delta.x.atan2(-delta.y) - yaw;
        Some((angle.sin().atan2(angle.cos()).to_degrees().round() as i16, delta.length().ceil() as i16))
    }
    pub fn stats(&self) -> String {
        match self {
            Self::Range(d) => format!("{} / 6 TARGETS    {} SHOTS", 6 - d.remaining(), d.shots),
            Self::Outside(g) if g.mode == Mode::Ridge => format!(
                "{} / 4 GATES    {}    {:.0}% STAMINA",
                g.objective,
                if g.rain() { "RAIN" } else { "CLEAR" },
                g.stamina
            ),
            Self::Outside(g) => {
                format!("{} RIVALS    {} HP    {} WALLS", g.opponents.len(), g.health.max(0), 8 - g.walls.len())
            }
        }
    }
    pub fn finished(&self) -> bool {
        match self {
            Self::Range(d) => d.finished(),
            Self::Outside(g) => g.won() || g.health <= 0 || g.ticks >= LIMIT,
        }
    }
    pub fn step(&mut self, axes: Vec2, yaw: f32, pitch: f32, jump: bool, fire: bool) {
        if self.finished() {
            return;
        }
        match self {
            Self::Range(d) => d.step(axes, yaw, pitch, jump, fire),
            Self::Outside(g) => g.step(axes, yaw, pitch, jump, fire),
        }
    }
    pub fn eye(&self) -> Vec3 {
        match self {
            Self::Range(d) => d.eye(),
            Self::Outside(g) => g.eye(),
        }
    }
    pub fn revision(&self) -> usize {
        match self {
            Self::Range(d) => d.remaining(),
            Self::Outside(g) if g.mode == Mode::Ridge => 10 + 2 * g.objective + usize::from(g.rain()),
            Self::Outside(g) => g.ticks as usize + 10,
        }
    }
    pub fn status(&self) -> (u32, u32, u32) {
        match self {
            Self::Range(d) => (d.elapsed / HZ, d.remaining() as u32, d.shots),
            Self::Outside(g) => (g.ticks / HZ, g.opponents.len() as u32 + g.objective as u32, g.shots),
        }
    }
    pub fn title(&self, active: bool) -> String {
        let (name, info, controls, won) = match self {
            Self::Range(d) => (
                "SWITCHYARD",
                format!("{} of 6  /  {} shots", 6 - d.remaining(), d.shots),
                "Space jump · Click fire",
                d.remaining() == 0,
            ),
            Self::Outside(g) if g.mode == Mode::Ridge => (
                "NORTH RIDGE",
                format!(
                    "{} of 4  /  {}  /  {:.0}% stamina",
                    g.objective,
                    if g.rain() { "Rain" } else { "Clear" },
                    g.stamina
                ),
                "Reach gold towers · Hold left click to sprint",
                g.won(),
            ),
            Self::Outside(g) => (
                "BASIN",
                format!(
                    "{} rivals  /  {} HP  /  {} walls  /  {:.0}m zone",
                    g.opponents.len(),
                    g.health.max(0),
                    8 - g.walls.len(),
                    g.radius()
                ),
                "Space build · Click fire",
                g.won(),
            ),
        };
        let hint = if won {
            "Cleared · R to restart"
        } else if self.finished() {
            "Round over · R to restart"
        } else if active {
            controls
        } else {
            "Click to play · R to reset"
        };
        format!("{name}    /    {info}    /    {} s    /    {hint}", LIMIT / HZ - self.status().0)
    }

    pub fn extract(&self, boxes: &mut Vec<BoxInstance>) {
        let g = match self {
            Self::Range(d) => return super::extract(d, boxes),
            Self::Outside(g) => g,
        };
        boxes.clear();
        let mut add = |p: Vec3, h: Vec3, m| {
            boxes.push(BoxInstance { center: p.into(), half_size: h.into(), material: m, rotation: [0., 0., 0., 1.] })
        };
        if g.mode == Mode::Ridge {
            for i in 0..61 * 61 {
                let x = (i % 61) as f32 - 30.;
                let z = (i / 61) as f32 - 30.;
                let h = g.terrain.heights[i];
                let color = if h > 6. {
                    [0.65, 0.79, 0.88, 0.]
                } else if g.rain() {
                    [0.045, 0.14, 0.15, 0.]
                } else {
                    [0.15, 0.32, 0.19, 0.]
                };
                add(Vec3::new(x, h - 1., z), Vec3::new(0.5, 1., 0.5), color);
                if i % 53 == 9 && ROUTE.iter().all(|p| p.distance(Vec2::new(x, z)) > 2.) {
                    add(Vec3::new(x, h + 0.8, z), Vec3::new(0.1, 1., 0.1), STEEL);
                    for j in 0..4 {
                        let r = 0.69 - j as f32 * 0.15;
                        add(
                            Vec3::new(x, h + 1.42 + j as f32 * 0.55, z),
                            Vec3::new(r, 0.37, r),
                            [0.014, 0.09 + j as f32 * 0.025, 0.067, 0.],
                        );
                    }
                }
            }
            if let Some(&goal) = ROUTE.get(g.objective) {
                let from = if g.objective == 0 { Vec2::new(0., 25.) } else { ROUTE[g.objective - 1] };
                for i in 1..16 {
                    let p = from.lerp(goal, i as f32 / 16.);
                    add(world(p, g.height(p) + 0.3), Vec3::splat(0.07), [1., 0.47, 0.02, 3.]);
                }
            }
            for (i, &p) in ROUTE.iter().enumerate() {
                let h = g.height(p);
                let material = if i == g.objective {
                    GOLD
                } else if i < g.objective {
                    CYAN
                } else {
                    STEEL
                };
                for s in [-1., 1.] {
                    add(world(p + Vec2::X * 1.5 * s, h + 2.5), Vec3::new(0.17, 3., 0.17), material);
                }
                add(world(p, h + 5.5), Vec3::new(1.7, 0.18, 0.18), material);
                if i == g.objective {
                    add(world(p, h + 10.), Vec3::new(0.06, 4.5, 0.06), [1., 0.38, 0.03, 3.])
                }
            }
        } else {
            add(Vec3::new(0., -0.25, 0.), Vec3::new(30., 0.25, 30.), [0.42, 0.23, 0.1, 0.]);
            for i in 0..64 {
                let angle = i as f32 * std::f32::consts::TAU / 64.;
                let r = Vec2::from_angle(angle);
                let p = r * (39. + (i * 17 % 11) as f32);
                let h = 4. + (angle * 7.).sin() * 2. + (i * i * 7 % 17) as f32 * 0.65;
                add(world(p, h / 2.), Vec3::new(4., h / 2., 4.), [0.56, 0.18, 0.09, 0.]);
                add(world(p, h), Vec3::new(4.14, 0.35, 4.14), [0.91, 0.54, 0.27, 0.]);
                add(world(r * 34., 0.55), Vec3::new(2., 0.65, 2.), STEEL);
            }
            for i in -29..30 {
                let z = i as f32;
                let x = (z * 0.4).sin() * 12.;
                add(Vec3::new(x, 0.005, z), Vec3::new(2., 0.005, 0.48), [0.32, 0.15, 0.065, 0.]);
            }
            for i in 0..144 {
                let radial = Vec2::from_angle(i as f32 * std::f32::consts::TAU / 144.);
                add(world(radial * g.radius(), 0.4), Vec3::new(0.07, 0.4, 0.07), CYAN);
            }
            for &p in &g.opponents {
                let b = Outside::bot(p);
                for sign in [-1., 1.] {
                    add(b.center + Vec3::new(sign * 0.21, -0.67, 0.), Vec3::new(0.13, 0.33, 0.19), STEEL);
                    add(b.center + Vec3::new(sign * 0.46, 0.08, 0.), Vec3::new(0.1, 0.26, 0.19), GOLD);
                }
                add(b.center, Vec3::new(0.36, 0.38, 0.24), [0.95, 0.02, 0.04, 0.8]);
                add(b.center + Vec3::Y * 0.67, Vec3::splat(0.28), STEEL);
                add(b.center + Vec3::Y * 0.66, Vec3::new(0.29, 0.065, 0.29), [1., 0.03, 0.01, 2.]);
            }
            for b in &g.walls {
                add(b.center, b.half, STEEL)
            }
        }
    }
}

#[test]
fn ridge_can_be_completed() {
    let mut game = Game::new(Mode::Ridge);
    for _ in 0..LIMIT {
        let Game::Outside(g) = &game else { unreachable!() };
        if g.won() {
            return;
        }
        let delta = ROUTE[g.objective] - g.pos;
        game.step(Vec2::new(delta.x, -delta.y), 0., 0., false, false);
    }
    panic!("course timed out")
}

#[test]
fn basin_blocks_rivals_and_limits_construction() {
    let mut g = Outside::new(Mode::Basin);
    let initial = g.radius();
    for _ in 0..12 {
        g.step(Vec2::ZERO, 0., 0., true, false)
    }
    assert_eq!(g.walls.len(), 8);
    assert!(g.blocked(g.pos - Vec2::Y * 2.));
    assert!(g.radius() < initial);
}

#[test]
fn basin_elimination_and_new_round() {
    let mut game = Game::new(Mode::Basin);
    for _ in 0..LIMIT {
        if game.finished() {
            break;
        }
        let Game::Outside(g) = &game else { unreachable!() };
        let dir = g.opponents[0] - g.pos;
        game.step(Vec2::ZERO, dir.x.atan2(-dir.y), 0., false, true);
    }
    assert!(game.won());
    assert_eq!(game.status().1, 0);
    let fresh = Game::new(Mode::Basin);
    assert_eq!(fresh.status(), (0, 11, 0));
    assert!(!fresh.finished());
}
