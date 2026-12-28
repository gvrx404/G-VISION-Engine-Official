use std::path::Path;

use gv_core::scene::{SceneDocument, SceneTransform};
use gv_render_wgpu::asset_skinning::ImportedSkinning;
use gv_viewport::{GpuViewport, SceneSkin};

use super::Transform;

pub struct SkinFrame<'a> {
    pub root: Option<&'a Path>,
    pub document: Option<&'a SceneDocument>,
    pub transforms: &'a [Transform],
    pub playing: bool,
    pub tick: u64,
}

#[derive(Default)]
pub struct StudioSkin {
    scene_skin: Option<SceneSkin>,
    prepared_root: Option<std::path::PathBuf>,
    prepared: bool,
}

impl StudioSkin {
    pub fn clip_count(&self) -> usize {
        self.scene_skin.as_ref().map_or(0, SceneSkin::clip_count)
    }

    pub fn current_clip(&self) -> Option<usize> {
        self.scene_skin.as_ref().and_then(SceneSkin::current_clip)
    }

    pub fn clip_label(&self, index: usize) -> Option<String> {
        self.scene_skin.as_ref()?.clip_label(index)
    }

    pub fn transition_to_clip(&mut self, index: usize) -> Result<(), String> {
        self.scene_skin.as_mut().ok_or("No project animation is active")?.transition_to_clip(index)
    }

    pub fn needs_preparation(&self, playing: bool, root: Option<&Path>) -> bool {
        playing && (!self.prepared || self.prepared_root.as_deref() != root)
    }

    /// Prepare and update the one project skin supported by the shared viewport.
    /// Returns true when a transition back to the static mesh batch needs an upload.
    pub fn sync(&mut self, gpu: &mut GpuViewport, frame: SkinFrame<'_>) -> Result<bool, String> {
        if !frame.playing || frame.root.is_none() {
            let restore_static_batch = self.scene_skin.take().is_some();
            self.prepared_root = None;
            self.prepared = false;
            gpu.clear_project_water();
            return Ok(restore_static_batch);
        }
        let root = frame.root.ok_or("Project root is missing")?;
        if !self.prepared || self.prepared_root.as_deref() != Some(root) {
            let document = frame.document.ok_or("Scene document is missing for skin preparation")?;
            let prepared = gv_viewport::prepare_project_scene(root, document)?;
            let terrain = gv_viewport::terrain_surface_instances(&prepared, &document.objects)?;
            let water_bodies = load_project_water(root)?;
            let seconds = frame.tick as f64 * 0.0078125;
            gpu.upload_project_water(&water_bodies, seconds)?;
            self.scene_skin = None;
            self.prepared_root = Some(root.to_path_buf());
            self.prepared = true;
            if let Some((object_index, _, animated)) = prepared.skinned_primitives.into_iter().next() {
                let scene_skin = gpu.upload_project_skin(
                    &prepared.mesh_vertices,
                    &prepared.mesh_indices,
                    &prepared.mesh_sections,
                    object_index,
                    animated,
                    terrain,
                )?;
                self.scene_skin = Some(scene_skin);
            }
        }
        if let Some(scene_skin) = &mut self.scene_skin {
            let transform = frame
                .transforms
                .get(scene_skin.object_index)
                .copied()
                .ok_or("Skinned project object transform is missing")?;
            gpu.update_project_skin(
                scene_skin,
                frame.tick,
                SceneTransform { position: transform.position, rotation: transform.rotation, scale: transform.scale },
            )?;
        }
        gpu.update_project_water(frame.tick as f64 * 0.0078125)?;
        Ok(false)
    }

    pub fn skin(&self) -> Option<&ImportedSkinning> {
        self.scene_skin.as_ref().map(SceneSkin::skin)
    }
}

fn load_project_water(root: &Path) -> Result<Vec<gv_terrain::water::WaterBody>, String> {
    let relative = Path::new("assets/water.gvwater");
    if !root.join(relative).is_file() {
        return Ok(Vec::new());
    }
    let path = gv_project::resolve_asset(root, relative)?;
    let settings = gv_runtime::water_config::WaterProjectSettings::read_file(&path)?;
    settings.water_bodies()
}
