//! Conservative view-space light assignment for a clustered forward renderer.
use glam::{Mat4, Vec3, Vec4};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterConfig {
    pub width: u32,
    pub height: u32,
    pub tile_size: u32,
    pub depth_slices: u32,
    /// Positive view-space distances for a right-handed camera looking along -Z.
    pub near: f32,
    pub far: f32,
    pub max_links: usize,
}

impl ClusterConfig {
    /// Validate grid dimensions and count cells before reserving any storage.
    pub fn layout(self) -> Result<([u32; 3], usize), ClusterError> {
        if self.width == 0
            || self.height == 0
            || self.tile_size == 0
            || self.depth_slices == 0
            || !self.near.is_finite()
            || !self.far.is_finite()
            || self.near <= 0.
            || self.far <= self.near
            || !(self.far / self.near).is_finite()
            || (self.far / self.near).ln() <= 0.
        {
            return Err(ClusterError::InvalidConfig);
        }
        let dims = [self.width.div_ceil(self.tile_size), self.height.div_ceil(self.tile_size), self.depth_slices];
        let count = dims
            .iter()
            .try_fold(1usize, |n, &v| n.checked_mul(v as usize))
            .filter(|&n| n <= 1_000_000)
            .ok_or(ClusterError::CapacityExceeded)?;
        Ok((dims, count))
    }

    /// Map a framebuffer pixel and positive view depth to the shader's
    /// linear cluster index. Out-of-range samples have no cluster.
    pub fn cell_index(self, pixel: [u32; 2], depth: f32) -> Option<usize> {
        if self.width == 0
            || self.height == 0
            || self.tile_size == 0
            || self.depth_slices == 0
            || pixel[0] >= self.width
            || pixel[1] >= self.height
            || !self.near.is_finite()
            || !self.far.is_finite()
            || self.near <= 0.
            || self.far <= self.near
            || !depth.is_finite()
            || depth < self.near
            || depth > self.far
        {
            return None;
        }
        let log_range = (self.far / self.near).ln();
        if !log_range.is_finite() || log_range <= 0. {
            return None;
        }
        let dims = [self.width.div_ceil(self.tile_size), self.height.div_ceil(self.tile_size), self.depth_slices];
        let z = (((depth / self.near).ln() / log_range) * self.depth_slices as f32) as u32;
        let x = pixel[0] / self.tile_size;
        let y = pixel[1] / self.tile_size;
        (z.min(dims[2] - 1) as usize)
            .checked_mul(dims[1] as usize)?
            .checked_add(y as usize)?
            .checked_mul(dims[0] as usize)?
            .checked_add(x as usize)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ClusterLight {
    pub position: Vec3,
    pub radius: f32,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ClusterError {
    InvalidConfig,
    InvalidCamera,
    InvalidLight,
    CapacityExceeded,
    AllocationFailed,
}

#[derive(Debug, Default)]
pub struct LightClusters {
    pub dimensions: [u32; 3],
    /// Exclusive offsets into light_indices, with one final sentinel.
    pub offsets: Vec<u32>,
    /// Indices into the input light list, ordered within each cluster.
    pub light_indices: Vec<u32>,
    config: Option<ClusterConfig>,
}

/// Reusable temporary storage for repeated camera-dependent cluster assignment.
#[derive(Default)]
pub struct ClusterWorkspace {
    ranges: Vec<(u32, [u32; 3], [u32; 3])>,
    counts: Vec<u32>,
    cursors: Vec<u32>,
}

impl ClusterWorkspace {
    /// Retained CPU capacity used by repeated cluster rebuilds.
    pub fn capacity_bytes(&self) -> u64 {
        (self.ranges.capacity() as u64)
            .saturating_mul(std::mem::size_of::<(u32, [u32; 3], [u32; 3])>() as u64)
            .saturating_add((self.counts.capacity() as u64).saturating_mul(std::mem::size_of::<u32>() as u64))
            .saturating_add((self.cursors.capacity() as u64).saturating_mul(std::mem::size_of::<u32>() as u64))
    }
}

impl LightClusters {
    /// Retained CPU capacity for packed cluster assignment data.
    pub fn capacity_bytes(&self) -> u64 {
        (self.offsets.capacity() as u64)
            .saturating_mul(std::mem::size_of::<u32>() as u64)
            .saturating_add((self.light_indices.capacity() as u64).saturating_mul(std::mem::size_of::<u32>() as u64))
    }

    /// Return the light indices for a framebuffer sample. The supplied
    /// configuration must match the one used to build this grid.
    pub fn lights_at(&self, config: ClusterConfig, pixel: [u32; 2], depth: f32) -> Option<&[u32]> {
        let built = self.config?;
        if config.width != built.width
            || config.height != built.height
            || config.tile_size != built.tile_size
            || config.depth_slices != built.depth_slices
            || config.near != built.near
            || config.far != built.far
            || config.tile_size == 0
            || self.dimensions
                != [
                    config.width.div_ceil(config.tile_size),
                    config.height.div_ceil(config.tile_size),
                    config.depth_slices,
                ]
        {
            return None;
        }
        let index = config.cell_index(pixel, depth)?;
        let start = *self.offsets.get(index)? as usize;
        let end = *self.offsets.get(index.checked_add(1)?)? as usize;
        self.light_indices.get(start..end)
    }

    pub fn build(
        config: ClusterConfig,
        view: Mat4,
        projection: Mat4,
        lights: &[ClusterLight],
    ) -> Result<Self, ClusterError> {
        let mut result = Self::default();
        result.rebuild(config, view, projection, lights, &mut ClusterWorkspace::default())?;
        Ok(result)
    }

    /// Rebuild in place, retaining allocations across camera changes. On error,
    /// the previous cluster result remains available.
    pub fn rebuild(
        &mut self,
        config: ClusterConfig,
        view: Mat4,
        projection: Mat4,
        lights: &[ClusterLight],
        workspace: &mut ClusterWorkspace,
    ) -> Result<(), ClusterError> {
        let (dims, count) = config.layout()?;
        if !view.is_finite()
            || !projection.is_finite()
            || !view.w_axis.w.is_finite()
            || view.w_axis.w != 1.
            || view.x_axis.w != 0.
            || view.y_axis.w != 0.
            || view.z_axis.w != 0.
        {
            return Err(ClusterError::InvalidCamera);
        }
        if lights.len() > u32::MAX as usize {
            return Err(ClusterError::CapacityExceeded);
        }
        // A rigid view preserves sphere radii.
        let axes = [view.x_axis.truncate(), view.y_axis.truncate(), view.z_axis.truncate()];
        if axes.iter().any(|v| (v.length_squared() - 1.).abs() > 0.0001)
            || axes[0].dot(axes[1]).abs() > 0.0001
            || axes[0].dot(axes[2]).abs() > 0.0001
            || axes[1].dot(axes[2]).abs() > 0.0001
        {
            return Err(ClusterError::InvalidCamera);
        }
        let slice = |depth: f32| {
            let t = (depth.clamp(config.near, config.far) / config.near).ln() / (config.far / config.near).ln();
            ((t * config.depth_slices as f32) as u32).min(config.depth_slices - 1)
        };
        let tile = |ndc: f32, size: u32, tiles: u32| {
            (((ndc.clamp(-1., 1.) * 0.5 + 0.5) * size as f32) as u32 / config.tile_size).min(tiles - 1)
        };
        let ClusterWorkspace { ranges, counts, cursors } = workspace;
        ranges.clear();
        counts.clear();
        cursors.clear();
        ranges.try_reserve(lights.len()).map_err(|_| ClusterError::AllocationFailed)?;
        counts.try_reserve(count).map_err(|_| ClusterError::AllocationFailed)?;
        cursors.try_reserve(count).map_err(|_| ClusterError::AllocationFailed)?;
        counts.resize(count, 0);
        let mut links = 0usize;
        for (id, light) in lights.iter().enumerate() {
            if !light.position.is_finite() || !light.radius.is_finite() || light.radius <= 0. {
                return Err(ClusterError::InvalidLight);
            }
            let center = view.transform_point3(light.position);
            let depth = -center.z;
            let lo = depth - light.radius;
            let hi = depth + light.radius;
            if !center.is_finite() || !lo.is_finite() || !hi.is_finite() {
                return Err(ClusterError::InvalidLight);
            }
            if hi < config.near || lo > config.far {
                continue;
            }
            let mut min = [f32::INFINITY; 2];
            let mut max = [f32::NEG_INFINITY; 2];
            let mut full = lo <= config.near;
            for x in [-1., 1.] {
                for y in [-1., 1.] {
                    for z in [-1., 1.] {
                        let p = center + Vec3::new(x, y, z) * light.radius;
                        let clip = projection * Vec4::new(p.x, p.y, p.z, 1.);
                        if !clip.is_finite() || clip.w <= 0. {
                            full = true;
                            continue;
                        }
                        let xy = [clip.x / clip.w, -clip.y / clip.w];
                        for axis in 0..2 {
                            min[axis] = min[axis].min(xy[axis]);
                            max[axis] = max[axis].max(xy[axis]);
                        }
                    }
                }
            }
            if full {
                min = [-1.; 2];
                max = [1.; 2];
            }
            if max[0] < -1. || min[0] > 1. || max[1] < -1. || min[1] > 1. {
                continue;
            }
            let start = [tile(min[0], config.width, dims[0]), tile(min[1], config.height, dims[1]), slice(lo)];
            let end = [tile(max[0], config.width, dims[0]), tile(max[1], config.height, dims[1]), slice(hi)];
            let volume = (0..3)
                .try_fold(1usize, |n, i| n.checked_mul((end[i] - start[i] + 1) as usize))
                .ok_or(ClusterError::CapacityExceeded)?;
            links = links
                .checked_add(volume)
                .filter(|&n| n <= config.max_links && n <= u32::MAX as usize)
                .ok_or(ClusterError::CapacityExceeded)?;
            for z in start[2]..=end[2] {
                for y in start[1]..=end[1] {
                    for x in start[0]..=end[0] {
                        let index = ((z as usize * dims[1] as usize + y as usize) * dims[0] as usize) + x as usize;
                        counts[index] += 1;
                    }
                }
            }
            ranges.push((id as u32, start, end));
        }
        let offset_count = count.checked_add(1).ok_or(ClusterError::CapacityExceeded)?;
        self.offsets
            .try_reserve(offset_count.saturating_sub(self.offsets.len()))
            .map_err(|_| ClusterError::AllocationFailed)?;
        self.light_indices
            .try_reserve(links.saturating_sub(self.light_indices.len()))
            .map_err(|_| ClusterError::AllocationFailed)?;
        let offsets = &mut self.offsets;
        offsets.clear();
        offsets.push(0u32);
        for &n in counts.iter() {
            offsets.push(offsets.last().unwrap() + n);
        }
        let indices = &mut self.light_indices;
        indices.resize(links, 0);
        cursors.clear();
        cursors.extend_from_slice(&offsets[..count]);
        for &(id, start, end) in ranges.iter() {
            for z in start[2]..=end[2] {
                for y in start[1]..=end[1] {
                    for x in start[0]..=end[0] {
                        let index = ((z as usize * dims[1] as usize + y as usize) * dims[0] as usize) + x as usize;
                        indices[cursors[index] as usize] = id;
                        cursors[index] += 1;
                    }
                }
            }
        }
        self.dimensions = dims;
        self.config = Some(config);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> ClusterConfig {
        ClusterConfig {
            width: 321,
            height: 181,
            tile_size: 16,
            depth_slices: 16,
            near: 0.1,
            far: 100.,
            max_links: 1_000_000,
        }
    }

    #[test]
    fn pixel_lookup_handles_partial_tiles_and_depth_boundaries() {
        let c = config();
        let grid = LightClusters::build(c, Mat4::IDENTITY, Mat4::IDENTITY, &[]).unwrap();
        assert_eq!(c.cell_index([0, 0], c.near), Some(0));
        let last = (grid.dimensions[0] * grid.dimensions[1] * grid.dimensions[2] - 1) as usize;
        assert_eq!(c.cell_index([c.width - 1, c.height - 1], c.far), Some(last));
        assert_eq!(grid.lights_at(c, [c.width - 1, c.height - 1], c.far), Some([].as_slice()));
        assert!(grid.lights_at(c, [c.width, 0], c.near).is_none());
        assert!(c.cell_index([0, 0], f32::NAN).is_none());
        assert!(c.cell_index([0, 0], c.near * 0.5).is_none());
        assert!(grid.lights_at(ClusterConfig { near: 0.2, ..c }, [0, 0], 1.).is_none());
        assert!(grid.lights_at(ClusterConfig { width: c.width - 1, ..c }, [0, 0], 1.).is_none());
        assert!(grid.lights_at(ClusterConfig { max_links: 0, ..c }, [0, 0], 1.).is_some());
    }

    #[test]
    fn rebuild_reuses_storage_and_preserves_result_on_error() {
        let lights = [ClusterLight { position: Vec3::new(0., 0., -3.), radius: 1. }];
        let mut workspace = ClusterWorkspace::default();
        let mut grid = LightClusters::build(config(), Mat4::IDENTITY, Mat4::IDENTITY, &lights).unwrap();
        grid.rebuild(config(), Mat4::IDENTITY, Mat4::IDENTITY, &lights, &mut workspace).unwrap();
        let offsets_ptr = grid.offsets.as_ptr();
        let indices_ptr = grid.light_indices.as_ptr();
        grid.rebuild(config(), Mat4::IDENTITY, Mat4::IDENTITY, &lights, &mut workspace).unwrap();
        assert_eq!(offsets_ptr, grid.offsets.as_ptr());
        assert_eq!(indices_ptr, grid.light_indices.as_ptr());
        let offsets = grid.offsets.clone();
        let indices = grid.light_indices.clone();
        assert!(grid
            .rebuild(
                ClusterConfig { max_links: 0, ..config() },
                Mat4::IDENTITY,
                Mat4::IDENTITY,
                &lights,
                &mut workspace
            )
            .is_err());
        assert_eq!(grid.offsets, offsets);
        assert_eq!(grid.light_indices, indices);
        let moved = Mat4::from_translation(Vec3::X);
        grid.rebuild(config(), moved, Mat4::IDENTITY, &lights, &mut workspace).unwrap();
        let expected = LightClusters::build(config(), moved, Mat4::IDENTITY, &lights).unwrap();
        assert_eq!(grid.offsets, expected.offsets);
        assert_eq!(grid.light_indices, expected.light_indices);
    }

    #[test]
    fn includes_projected_points_inside_light_spheres() {
        let config = config();
        let projection = Mat4::perspective_rh(1.2, config.width as f32 / config.height as f32, config.near, config.far);
        let lights: Vec<_> = (0..80)
            .map(|i| ClusterLight {
                position: Vec3::new((i % 10) as f32 - 4.5, (i / 10) as f32 - 3.5, -1. - i as f32 * 0.5),
                radius: 1.2,
            })
            .collect();
        let grid = LightClusters::build(config, Mat4::IDENTITY, projection, &lights).unwrap();
        for (id, light) in lights.iter().enumerate() {
            for direction in [Vec3::ZERO, Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z] {
                let point = light.position + direction * light.radius * 0.99;
                let depth = -point.z;
                let clip = projection * point.extend(1.);
                if depth < config.near || depth > config.far || clip.w <= 0. {
                    continue;
                }
                let ndc = clip.truncate() / clip.w;
                if ndc.x.abs() >= 1. || ndc.y.abs() >= 1. {
                    continue;
                }
                let x =
                    (((ndc.x * 0.5 + 0.5) * config.width as f32) as u32 / config.tile_size).min(grid.dimensions[0] - 1);
                let y = (((-ndc.y * 0.5 + 0.5) * config.height as f32) as u32 / config.tile_size)
                    .min(grid.dimensions[1] - 1);
                let z = (((depth / config.near).ln() / (config.far / config.near).ln() * config.depth_slices as f32)
                    as u32)
                    .min(config.depth_slices - 1);
                let index = ((z * grid.dimensions[1] + y) * grid.dimensions[0] + x) as usize;
                let list = &grid.light_indices[grid.offsets[index] as usize..grid.offsets[index + 1] as usize];
                let pixel = [
                    ((ndc.x * 0.5 + 0.5) * config.width as f32) as u32,
                    ((-ndc.y * 0.5 + 0.5) * config.height as f32) as u32,
                ];
                assert_eq!(config.cell_index(pixel, depth), Some(index));
                assert_eq!(grid.lights_at(config, pixel, depth), Some(list));
                assert!(list.contains(&(id as u32)), "missing light {id} in cluster {index}");
                assert!(list.windows(2).all(|pair| pair[0] < pair[1]));
            }
        }
    }

    #[test]
    fn rejects_invalid_inputs_and_overflow() {
        let light = ClusterLight { position: Vec3::new(0., 0., -1.), radius: 2. };
        assert!(matches!(
            LightClusters::build(ClusterConfig { max_links: 0, ..config() }, Mat4::IDENTITY, Mat4::IDENTITY, &[light]),
            Err(ClusterError::CapacityExceeded)
        ));
        assert!(matches!(
            LightClusters::build(config(), Mat4::from_scale(Vec3::splat(2.)), Mat4::IDENTITY, &[light]),
            Err(ClusterError::InvalidCamera)
        ));
        assert!(matches!(
            LightClusters::build(
                config(),
                Mat4::IDENTITY,
                Mat4::IDENTITY,
                &[ClusterLight { radius: f32::NAN, ..light }]
            ),
            Err(ClusterError::InvalidLight)
        ));
        let empty = LightClusters::build(config(), Mat4::IDENTITY, Mat4::IDENTITY, &[]).unwrap();
        assert!(empty.light_indices.is_empty());
        assert!(empty.offsets.iter().all(|&n| n == 0));
    }
}
