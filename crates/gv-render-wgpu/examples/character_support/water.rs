//! Animated water sampled from the engine's shared analytic surface.
use glam::{DVec2, DVec3};
use gv_render_wgpu::MeshVertex;
use gv_terrain::water::{WaterSurface, WaterVertices, Wave};

pub struct IslandWater {
    surface: WaterSurface,
    samples: WaterVertices,
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
}

const WATER_HALF_EXTENT: f64 = 200.0;
const CELLS: [u32; 2] = [512, 512];

impl IslandWater {
    #[allow(dead_code)] // Used by the separate character_view example.
    pub fn new() -> Option<Self> {
        Self::at_level(-3.)
    }

    pub fn at_level(sea_level: f64) -> Option<Self> {
        if !sea_level.is_finite() {
            return None;
        }
        let surface = WaterSurface::new(
            sea_level,
            vec![
                Wave { direction: DVec2::new(1., 0.3), amplitude: 0.020, wavelength: 5.4, speed: 1.0, phase: 0. },
                Wave { direction: DVec2::new(-0.4, 1.), amplitude: 0.007, wavelength: 3.6, speed: 1.4, phase: 1. },
                Wave { direction: DVec2::new(0.7, 1.), amplitude: 0.0025, wavelength: 2.2, speed: 1.8, phase: 0.7 },
            ],
        )?;
        let mesh =
            surface.grid(DVec2::splat(-WATER_HALF_EXTENT), DVec2::splat(WATER_HALF_EXTENT), CELLS, DVec3::ZERO, 0.)?;
        let vertices = mesh
            .positions
            .iter()
            .zip(&mesh.normals)
            .map(|(&position, &normal)| {
                let depth = (sea_level as f32
                    - crate::island::surface(position[0] as f64, position[2] as f64).height as f32)
                    .clamp(0., 2.)
                    / 2.;
                let color = glam::Vec3::new(0.10, 0.39, 0.34).lerp(glam::Vec3::new(0.018, 0.12, 0.17), depth);
                MeshVertex {
                    position,
                    normal,
                    material: [color.x, color.y, color.z, 0.],
                    alpha: [1., 0.],
                    pbr: [0.05, 0.18],
                    map_factors: [1., 0.],
                    ..bytemuck::Zeroable::zeroed()
                }
            })
            .collect();
        Some(Self { surface, samples: WaterVertices::default(), vertices, indices: mesh.indices })
    }

    pub fn update(&mut self, seconds: f64) -> Option<()> {
        self.surface.grid_vertices_into(
            DVec2::splat(-WATER_HALF_EXTENT),
            DVec2::splat(WATER_HALF_EXTENT),
            CELLS,
            DVec3::ZERO,
            seconds,
            &mut self.samples,
        )?;
        for ((vertex, position), normal) in
            self.vertices.iter_mut().zip(&self.samples.positions).zip(&self.samples.normals)
        {
            vertex.position = *position;
            vertex.normal = *normal;
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn animation_preserves_topology_and_changes_surface() {
        let mut water = IslandWater::new().unwrap();
        let indices = water.indices.clone();
        let before = water.vertices[1000].position;
        water.update(1.).unwrap();
        assert_ne!(before, water.vertices[1000].position);
        assert_eq!(indices, water.indices);
        assert!(water.indices.iter().all(|&i| (i as usize) < water.vertices.len()));
        assert!(water.vertices.iter().all(|v| (glam::Vec3::from_array(v.normal).length() - 1.).abs() < 0.001));
        assert!(water.update(f64::NAN).is_none());
    }
}
