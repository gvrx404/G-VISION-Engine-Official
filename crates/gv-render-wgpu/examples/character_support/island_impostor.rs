use glam::Vec3;
use gv_assets::mesh::Vertex as ImportedVertex;

pub(super) fn bake_tree_impostor(
    mesh: &gv_assets::mesh::Mesh,
    width: u32,
    height: u32,
    azimuth: f32,
    tint: [f32; 3],
) -> Result<(Vec<u8>, [f32; 4]), Box<dyn std::error::Error>> {
    let mut minimum = Vec3::splat(f32::INFINITY);
    let mut maximum = Vec3::splat(f32::NEG_INFINITY);
    let (sin, cos) = azimuth.sin_cos();
    for vertex in &mesh.vertices {
        let rotated = Vec3::new(
            cos * vertex.position.x + sin * vertex.position.z,
            vertex.position.y,
            -sin * vertex.position.x + cos * vertex.position.z,
        );
        minimum = minimum.min(rotated);
        maximum = maximum.max(rotated);
    }
    if !minimum.is_finite() || !maximum.is_finite() || maximum.x <= minimum.x || maximum.y <= minimum.y {
        return Err("pine impostor source has invalid bounds".into());
    }
    let pixel_count = usize::try_from(u64::from(width) * u64::from(height))?;
    let mut rgba = vec![0; pixel_count * 4];
    let mut depth = vec![f32::NEG_INFINITY; pixel_count];
    let sx = (width.saturating_sub(1)) as f32 / (maximum.x - minimum.x);
    let sy = (height.saturating_sub(1)) as f32 / (maximum.y - minimum.y);
    let edge = |a: [f32; 2], b: [f32; 2], p: [f32; 2]| (p[0] - a[0]) * (b[1] - a[1]) - (p[1] - a[1]) * (b[0] - a[0]);
    for section in &mesh.sections {
        let source = section.base_color.as_deref();
        let start = section.indices.start as usize;
        let end = section.indices.end as usize;
        for triangle in (start..end).step_by(3) {
            let Some(indices) = mesh.indices.get(triangle..triangle + 3) else { continue };
            let Some(v0) = mesh.vertices.get(indices[0] as usize) else { continue };
            let Some(v1) = mesh.vertices.get(indices[1] as usize) else { continue };
            let Some(v2) = mesh.vertices.get(indices[2] as usize) else { continue };
            let vertices = [v0, v1, v2];
            let project = |vertex: &ImportedVertex| {
                let x = cos * vertex.position.x + sin * vertex.position.z;
                [(x - minimum.x) * sx, (maximum.y - vertex.position.y) * sy]
            };
            let p = [project(vertices[0]), project(vertices[1]), project(vertices[2])];
            let area = edge(p[0], p[1], p[2]);
            if area.abs() < 1e-5 {
                continue;
            }
            let min_x = p.iter().map(|point| point[0]).fold(f32::INFINITY, f32::min).floor().max(0.) as u32;
            let max_x =
                p.iter().map(|point| point[0]).fold(f32::NEG_INFINITY, f32::max).ceil().min(width as f32 - 1.) as u32;
            let min_y = p.iter().map(|point| point[1]).fold(f32::INFINITY, f32::min).floor().max(0.) as u32;
            let max_y =
                p.iter().map(|point| point[1]).fold(f32::NEG_INFINITY, f32::max).ceil().min(height as f32 - 1.) as u32;
            for y in min_y..=max_y {
                for x in min_x..=max_x {
                    let point = [x as f32 + 0.5, y as f32 + 0.5];
                    let weights = [
                        edge(p[1], p[2], point) / area,
                        edge(p[2], p[0], point) / area,
                        edge(p[0], p[1], point) / area,
                    ];
                    if weights.iter().any(|weight| *weight < 0.) {
                        continue;
                    }
                    let z = (0..3)
                        .map(|i| (-sin * vertices[i].position.x + cos * vertices[i].position.z) * weights[i])
                        .sum::<f32>();
                    let pixel = y as usize * width as usize + x as usize;
                    if z <= depth[pixel] {
                        continue;
                    }
                    let uv = (0..3).fold(glam::Vec2::ZERO, |sum, i| sum + vertices[i].uv * weights[i]);
                    let vertex_color = (0..3).fold(Vec3::ZERO, |sum, i| sum + vertices[i].color * weights[i]);
                    let vertex_alpha = (0..3).map(|i| vertices[i].alpha[0] * weights[i]).sum::<f32>();
                    let mut color = [255u8; 4];
                    if let Some(texture) = source {
                        let u = uv.x.rem_euclid(1.);
                        let v = uv.y.rem_euclid(1.);
                        let tx = (u * texture.size[0].saturating_sub(1) as f32) as u32;
                        let ty = (v * texture.size[1].saturating_sub(1) as f32) as u32;
                        let offset = (ty as usize * texture.size[0] as usize + tx as usize) * 4;
                        if let Some(sample) = texture.rgba.get(offset..offset + 4) {
                            color.copy_from_slice(sample);
                        }
                    }
                    let alpha = f32::from(color[3]) / 255. * vertex_alpha;
                    if alpha < 0.08 {
                        continue;
                    }
                    for channel in 0..3 {
                        color[channel] = (f32::from(color[channel]) * vertex_color[channel] * tint[channel])
                            .round()
                            .clamp(0., 255.) as u8;
                    }
                    depth[pixel] = z;
                    let offset = pixel * 4;
                    rgba[offset..offset + 3].copy_from_slice(&color[..3]);
                    rgba[offset + 3] = 255;
                }
            }
        }
    }
    for y in 0..height {
        let from_ground = (height.saturating_sub(1 + y)) as f32 / height.saturating_sub(1).max(1) as f32;
        let fade = ((from_ground - 0.06) / 0.40).clamp(0., 1.);
        let fade = fade * fade * (3. - 2. * fade);
        for x in 0..width {
            let alpha = &mut rgba[(y as usize * width as usize + x as usize) * 4 + 3];
            *alpha = (f32::from(*alpha) * fade).round() as u8;
        }
    }
    Ok((rgba, [minimum.x, minimum.y, maximum.x, maximum.y]))
}
