use glam::{IVec3, UVec2, Vec2, Vec3};
use gv_assets::mesh::{Mesh, Vertex};
use gv_terrain::{IVec2Compat, RegionId, TerrainRegion};
use gv_voxel::{ChunkId, VoxelChunk, VoxelMode};

pub const SIDE: u32 = 32;
pub const BLOCK_COLOR: Vec3 = Vec3::new(0.72, 0.43, 0.18);

#[derive(Clone)]
pub struct Cell {
    pub terrain: TerrainRegion,
    pub blocks: VoxelChunk,
}

impl Default for Cell {
    fn default() -> Self {
        Self {
            terrain: TerrainRegion::new(RegionId(IVec2Compat { x: 0, y: 0 }), UVec2::splat(SIDE)),
            blocks: VoxelChunk::new(ChunkId(IVec3::ZERO), VoxelMode::Block),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Tool {
    Raise,
    Lower,
    Grass,
    Stone,
    Hole,
    Fill,
    Build,
    Erase,
}

impl Cell {
    pub fn surface_color(&self, index: usize) -> Vec3 {
        let [grass, stone, _, _] = self.terrain.control[index];
        let grass = f32::from(grass) / 255.;
        let stone = f32::from(stone) / 255.;
        let weight = (grass + stone).max(1.);
        Vec3::new(0.29, 0.32, 0.27) * (1. - grass - stone).max(0.)
            + (Vec3::new(0.15, 0.36, 0.12) * grass + Vec3::new(0.44, 0.46, 0.5) * stone) / weight
    }

    /// Build the sculpted surface and exposed block faces for Studio rendering and collision.
    pub fn mesh(&self) -> Option<Mesh> {
        let (positions, faces) = self.terrain.geometry();
        let mut mesh = Mesh {
            vertices: Vec::new(),
            indices: Vec::new(),
            bounds_min: Vec3::splat(f32::INFINITY),
            bounds_max: Vec3::splat(f32::NEG_INFINITY),
            sections: Vec::new(),
        };
        let mut append = |points: [Vec3; 3], color: Vec3| {
            let normal = (points[1] - points[0]).cross(points[2] - points[0]).normalize_or_zero();
            for position in points {
                mesh.indices.push(mesh.vertices.len() as u32);
                mesh.vertices.push(Vertex {
                    position,
                    normal,
                    uv: Vec2::new(position.x, position.z),
                    uv_mr: Vec2::new(position.x, position.z),
                    uv_emissive: Vec2::new(position.x, position.z),
                    uv_normal: Vec2::new(position.x, position.z),
                    uv_occlusion: Vec2::new(position.x, position.z),
                    map_factors: [0., 0.],
                    color,
                    alpha: [1., 0.],
                    double_sided: false,
                    emissive: Vec3::ZERO,
                    pbr: [0., 1.],
                });
                mesh.bounds_min = mesh.bounds_min.min(position);
                mesh.bounds_max = mesh.bounds_max.max(position);
            }
        };
        for face in faces {
            append(face.map(|index| Vec3::from(positions[index as usize])), self.surface_color(face[0] as usize));
        }
        let mut world = gv_voxel::VoxelWorld::default();
        let id = self.blocks.id;
        world.insert(self.blocks.clone());
        world.faces(id, |quad, _| {
            let [a, b, c, d] = quad.map(Vec3::from);
            append([a, b, c], BLOCK_COLOR);
            append([a, c, d], BLOCK_COLOR);
        });
        (!mesh.indices.is_empty()).then_some(mesh)
    }

    pub fn block(&self, p: UVec2) -> bool {
        self.blocks.get(IVec3::new(p.x as i32, 0, p.y as i32)) == Some(1)
    }

    pub fn sculpt(&mut self, center: UVec2, radius: u32, elevation: f32) {
        if center.max_element() >= SIDE || !elevation.is_finite() {
            return;
        }
        let radius = radius.min(5);
        self.terrain.brush(center, radius, elevation, None);
        for y in center.y.saturating_sub(radius)..=center.y.saturating_add(radius).min(SIDE - 1) {
            for x in center.x.saturating_sub(radius)..=center.x.saturating_add(radius).min(SIDE - 1) {
                if UVec2::new(x, y).as_ivec2().distance_squared(center.as_ivec2()) <= (radius * radius) as i32 {
                    let height = &mut self.terrain.heights[(y * SIDE + x) as usize];
                    *height = height.clamp(-8., 8.);
                }
            }
        }
    }

    pub fn apply(&mut self, p: UVec2, tool: Tool, radius: u32) {
        if p.max_element() >= SIDE {
            return;
        }
        let r = radius.min(5);
        match tool {
            Tool::Raise | Tool::Lower => {
                self.sculpt(p, r, if tool == Tool::Raise { 0.5 } else { -0.5 });
            }
            Tool::Grass | Tool::Stone => {
                self.terrain.brush(p, r, 0., Some(if tool == Tool::Grass { [255, 0, 0, 0] } else { [0, 255, 0, 0] }));
            }
            Tool::Hole | Tool::Fill | Tool::Build | Tool::Erase => {
                for y in p.y.saturating_sub(r)..=p.y.saturating_add(r).min(SIDE - 1) {
                    for x in p.x.saturating_sub(r)..=p.x.saturating_add(r).min(SIDE - 1) {
                        if UVec2::new(x, y).as_ivec2().distance_squared(p.as_ivec2()) > (r * r) as i32 {
                            continue;
                        }
                        if matches!(tool, Tool::Build | Tool::Erase) {
                            self.blocks.set(IVec3::new(x as i32, 0, y as i32), i16::from(tool == Tool::Build));
                        } else {
                            self.terrain.holes[(y * SIDE + x) as usize] = tool == Tool::Hole
                        }
                    }
                }
            }
        }
    }

    /// One editable layer of block columns. Ten bytes per sample, little endian.
    pub fn encode(&self) -> Vec<u8> {
        let mut data = b"GVC1".to_vec();
        for i in 0..SIDE * SIDE {
            data.extend(self.terrain.heights[i as usize].to_le_bytes());
            data.extend(self.terrain.control[i as usize]);
            data.push(self.terrain.holes[i as usize] as u8);
            data.push(self.block(UVec2::new(i % SIDE, i / SIDE)) as u8);
        }
        data
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 4 + 10 * (SIDE * SIDE) as usize || &bytes[..4] != b"GVC1" {
            return None;
        }
        let mut cell = Self::default();
        for (i, s) in bytes[4..].as_chunks::<10>().0.iter().enumerate() {
            let h = f32::from_le_bytes(s[..4].try_into().ok()?);
            if !(-8.0..=8.0).contains(&h) || s[8] > 1 || s[9] > 1 {
                return None;
            }
            cell.terrain.heights[i] = h;
            cell.terrain.control[i].copy_from_slice(&s[4..8]);
            cell.terrain.holes[i] = s[8] != 0;
            cell.blocks.set(IVec3::new(i as i32 % 32, 0, i as i32 / 32), s[9] as i16);
        }
        Some(cell)
    }

    #[cfg(feature = "native")]
    pub fn route(&self) -> Option<Vec<[f32; 3]>> {
        self.route_between(UVec2::splat(2), UVec2::splat(29))
    }

    #[cfg(feature = "native")]
    pub fn route_between(&self, start: UVec2, goal: UVec2) -> Option<Vec<[f32; 3]>> {
        let mut terrain = self.terrain.clone();
        for i in 0..SIDE * SIDE {
            terrain.holes[i as usize] |= self.block(UVec2::new(i % SIDE, i / SIDE));
        }
        let (vertices, faces) = terrain.geometry();
        let endpoint = |p: UVec2| {
            if p.max_element() >= SIDE {
                return None;
            }
            let index = (p.y * SIDE + p.x) as usize;
            (!terrain.holes[index]).then(|| [p.x as f32, terrain.heights[index], p.y as f32])
        };
        let start = endpoint(start)?;
        let goal = endpoint(goal)?;
        let mut mesh = gv_nav::NavMesh::bake(&vertices, &faces, 0.4)?;
        let mut path = [[0.; 3]; 256];
        Some(mesh.path(start, goal, &mut path)?.to_owned())
    }
}

#[derive(Default)]
pub struct History {
    pub cell: Cell,
    past: std::collections::VecDeque<Cell>,
    future: Vec<Cell>,
    pending: Option<Cell>,
}
impl History {
    /// Begin a stroke without invalidating redo until a change is committed.
    pub fn begin_stroke(&mut self) {
        if self.pending.is_none() {
            self.pending = Some(self.cell.clone());
        }
    }

    /// Commit a stroke only if its serialized terrain changed.
    pub fn end_stroke(&mut self) {
        if let Some(before) = self.pending.take() {
            if before.encode() != self.cell.encode() {
                self.push_checkpoint(before);
            }
        }
    }

    fn push_checkpoint(&mut self, cell: Cell) {
        if self.past.len() == 32 {
            self.past.pop_front();
        }
        self.past.push_back(cell);
        self.future.clear();
    }

    pub fn checkpoint(&mut self) {
        self.end_stroke();
        self.push_checkpoint(self.cell.clone());
    }

    pub fn can_undo(&self) -> bool {
        !self.past.is_empty()
    }
    pub fn can_redo(&self) -> bool {
        !self.future.is_empty()
    }

    pub fn undo(&mut self) {
        self.end_stroke();
        if let Some(cell) = self.past.pop_back() {
            self.future.push(std::mem::replace(&mut self.cell, cell))
        }
    }
    pub fn redo(&mut self) {
        self.end_stroke();
        if let Some(cell) = self.future.pop() {
            self.past.push_back(std::mem::replace(&mut self.cell, cell))
        }
    }
}

#[test]
fn empty_strokes_preserve_redo_and_changed_strokes_branch() {
    let mut history = History::default();
    history.begin_stroke();
    history.cell.sculpt(UVec2::ONE, 0, 1.);
    history.end_stroke();
    history.undo();
    assert!(history.can_redo());
    history.begin_stroke();
    history.end_stroke();
    assert!(history.can_redo());
    history.begin_stroke();
    history.cell.apply(UVec2::ZERO, Tool::Hole, 0);
    history.end_stroke();
    assert!(!history.can_redo());
    assert!(history.can_undo());
    history.undo();
    assert!(!history.cell.terrain.holes[0]);
}

#[test]
fn edit_roundtrip_and_branch() {
    let mut h = History::default();
    h.checkpoint();
    for tool in [Tool::Build, Tool::Grass, Tool::Raise, Tool::Hole] {
        h.cell.apply(UVec2::ONE, tool, 1)
    }
    let mut bytes = h.cell.encode();
    assert_eq!(Cell::decode(&bytes).unwrap().encode(), bytes);
    h.undo();
    assert!(!h.cell.block(UVec2::ONE));
    h.redo();
    assert!(h.cell.block(UVec2::ONE));
    h.undo();
    h.checkpoint();
    h.redo();
    assert!(!h.cell.block(UVec2::ONE));
    bytes[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(Cell::decode(&bytes).is_none());
}

#[cfg(feature = "native")]
#[test]
fn bake_avoids_painted_blocks() {
    let mut cell = Cell::default();
    assert_eq!(cell.route().unwrap().len(), 2);
    cell.apply(UVec2::splat(16), Tool::Build, 3);
    assert!(cell.route().unwrap().len() > 2)
}

#[cfg(feature = "native")]
#[test]
fn custom_route_endpoints_reject_holes_and_coordinates_outside_the_cell() {
    let mut cell = Cell::default();
    let start = UVec2::new(3, 8);
    let goal = UVec2::new(12, 19);
    let path = cell.route_between(start, goal).unwrap();
    assert_eq!([path[0][0], path[0][2]], [3., 8.]);
    let last = path.last().unwrap();
    assert_eq!([last[0], last[2]], [12., 19.]);
    cell.apply(goal, Tool::Hole, 0);
    assert!(cell.route_between(start, goal).is_none());
    assert!(cell.route_between(start, UVec2::new(SIDE, 0)).is_none());
}

#[test]
fn cell_mesh_contains_holes_and_exposed_block_faces() {
    let mut cell = Cell::default();
    let full = cell.mesh().unwrap().indices.len();
    let location = UVec2::new(4, 4);
    cell.apply(location, Tool::Hole, 0);
    assert_eq!(cell.mesh().unwrap().indices.len(), full - 6);
    cell.apply(location, Tool::Build, 0);
    let mesh = Cell::decode(&cell.encode()).unwrap().mesh().unwrap();
    assert_eq!(mesh.indices.len(), full - 6 + 36);
    assert_eq!(mesh.bounds_max, Vec3::new(31., 1., 31.));
    assert!(mesh.vertices[..full - 6].iter().all(|vertex| vertex.normal == Vec3::Y));
}

#[test]
fn edge_brushes_only_change_their_footprint() {
    let mut cell = Cell::default();
    cell.terrain.heights[(SIDE * SIDE - 1) as usize] = 7.;
    cell.sculpt(UVec2::ZERO, 2, 100.);
    assert_eq!(cell.terrain.heights[0], 8.);
    assert_eq!(cell.terrain.heights[(SIDE * SIDE - 1) as usize], 7.);
    cell.apply(UVec2::ZERO, Tool::Hole, 1);
    assert!(cell.terrain.holes[0] && cell.terrain.holes[1] && cell.terrain.holes[SIDE as usize]);
    assert!(!cell.terrain.holes[SIDE as usize + 1]);
    let before = cell.encode();
    cell.sculpt(UVec2::splat(u32::MAX), 5, 1.);
    assert_eq!(cell.encode(), before);
}

#[test]
fn terrain_paint_and_elevation_survive_asset_round_trip() {
    let mut cell = Cell::default();
    cell.sculpt(UVec2::ONE, 0, 1.75);
    cell.apply(UVec2::ZERO, Tool::Grass, 0);
    cell.apply(UVec2::X, Tool::Stone, 0);
    let mesh = Cell::decode(&cell.encode()).unwrap().mesh().unwrap();
    assert!(mesh.vertices.iter().any(|vertex| vertex.position.y == 1.75));
    assert!(mesh.vertices[..6].iter().all(|vertex| vertex.color == Vec3::new(0.15, 0.36, 0.12)));
    assert!(mesh.vertices[6..12].iter().all(|vertex| vertex.color == Vec3::new(0.44, 0.46, 0.5)));
}

#[cfg(feature = "native")]
#[test]
fn terrain_collision_leaves_brush_holes_open() {
    let mut cell = Cell::default();
    cell.apply(UVec2::splat(4), Tool::Hole, 0);
    let mesh = cell.mesh().unwrap();
    let positions: Vec<_> = mesh.vertices.iter().map(|vertex| vertex.position).collect();
    let mut world = gv_jolt::Physics::new().unwrap();
    let body = world.add_static_mesh(Vec3::ZERO, glam::Quat::IDENTITY, &positions, &mesh.indices).unwrap();
    assert!(world.ray(Vec3::new(4.5, 2., 4.5), -Vec3::Y * 4.).is_none());
    assert_eq!(world.ray(Vec3::new(5.5, 2., 4.5), -Vec3::Y * 4.).unwrap().0, body);
}
