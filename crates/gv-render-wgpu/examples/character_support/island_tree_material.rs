use super::{apply_external_alpha, texture};
use gv_assets::mesh::Mesh;
use std::{error::Error, path::Path, sync::Arc};

pub(super) fn apply(mesh: &mut Mesh, texture_root: &Path, asset: &str) -> Result<(), Box<dyn Error>> {
    let material_paths = [
        (format!("{asset}_diff_4k.jpg"), format!("{asset}_nor_gl_4k.jpg"), format!("{asset}_arm_4k.jpg")),
        (
            format!("{asset}_leaves_diff_4k.png"),
            format!("{asset}_leaves_nor_gl_4k.jpg"),
            format!("{asset}_leaves_arm_4k.jpg"),
        ),
        (
            format!("{asset}_branches_diff_4k.png"),
            format!("{asset}_branches_nor_gl_4k.jpg"),
            format!("{asset}_branches_arm_4k.jpg"),
        ),
    ];
    for (index, (diffuse_path, normal_path, arm_path)) in material_paths.iter().enumerate() {
        let mut diffuse = texture(&texture_root.join(diffuse_path), true)?;
        if index != 1 {
            for pixel in diffuse.rgba.chunks_exact_mut(4) {
                pixel[0] = (f32::from(pixel[0]) * 0.82).min(255.0) as u8;
                pixel[1] = (f32::from(pixel[1]) * 0.66).min(255.0) as u8;
                pixel[2] = (f32::from(pixel[2]) * 0.48).min(255.0) as u8;
            }
        }
        let section = mesh.sections.get_mut(index).ok_or("Poly Haven hero tree is missing a material section")?;
        section.base_color = Some(Arc::new(diffuse));
        section.normal_map = Some(Arc::new(texture(&texture_root.join(normal_path), false)?));
        section.metallic_roughness = Some(Arc::new(texture(&texture_root.join(arm_path), false)?));
    }
    let alpha = texture(&texture_root.join(format!("{asset}_leaves_alpha_4k.png")), false)?;
    apply_external_alpha(mesh, &alpha)
}
