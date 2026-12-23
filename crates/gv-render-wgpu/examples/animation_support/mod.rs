use bytemuck::Zeroable;
use glam::{Quat, Vec3};
use gv_animation::{AnimationClip, Joint, Keyframe, Skeleton, SkinBinding, Transform};
use gv_render_wgpu::{skinning::SkinVertex, MeshVertex};

pub struct Rig {
    pub skeleton: Skeleton,
    pub binding: SkinBinding,
    pub clip: AnimationClip,
    pub vertices: Vec<MeshVertex>,
    pub skin_vertices: Vec<SkinVertex>,
    pub indices: Vec<u32>,
}

pub fn build() -> Result<Rig, Box<dyn std::error::Error>> {
    let skeleton = Skeleton::new(vec![
        Joint { name: "body".into(), parent: None, rest: Transform::IDENTITY },
        Joint {
            name: "left arm".into(),
            parent: Some(0),
            rest: Transform { translation: Vec3::new(-0.65, 2.3, 0.), ..Transform::IDENTITY },
        },
        Joint {
            name: "right arm".into(),
            parent: Some(0),
            rest: Transform { translation: Vec3::new(0.65, 2.3, 0.), ..Transform::IDENTITY },
        },
        Joint {
            name: "left leg".into(),
            parent: Some(0),
            rest: Transform { translation: Vec3::new(-0.28, 1.4, 0.), ..Transform::IDENTITY },
        },
        Joint {
            name: "right leg".into(),
            parent: Some(0),
            rest: Transform { translation: Vec3::new(0.28, 1.4, 0.), ..Transform::IDENTITY },
        },
    ])?;
    let binding = SkinBinding::from_rest(&skeleton)?;
    let mut tracks = Vec::new();
    for (i, joint) in skeleton.joints().iter().enumerate() {
        let amplitude = [0., 0.8, -0.8, -0.65, 0.65][i];
        tracks.push(
            (0..=4)
                .map(|k| {
                    let time = k as f32 * 0.25;
                    let angle = amplitude * (time * std::f32::consts::TAU).sin();
                    Keyframe { time, local: Transform { rotation: Quat::from_rotation_x(angle), ..joint.rest } }
                })
                .collect(),
        );
    }
    let clip = AnimationClip::new(1., tracks)?;
    let mut vertices = Vec::new();
    let mut skin_vertices = Vec::new();
    let mut indices = Vec::new();
    let mut cube = |center: Vec3, half: Vec3, joint: u32, color: [f32; 4]| {
        for (normal, u, v) in [
            (Vec3::X, Vec3::Y, Vec3::Z),
            (Vec3::NEG_X, Vec3::Z, Vec3::Y),
            (Vec3::Y, Vec3::Z, Vec3::X),
            (Vec3::NEG_Y, Vec3::X, Vec3::Z),
            (Vec3::Z, Vec3::X, Vec3::Y),
            (Vec3::NEG_Z, Vec3::Y, Vec3::X),
        ] {
            let base = vertices.len() as u32;
            for (a, b) in [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)] {
                let p = center + (normal + u * a + v * b) * half;
                let mut vertex = MeshVertex::zeroed();
                vertex.position = p.to_array();
                vertex.normal = normal.to_array();
                vertex.material = color;
                vertex.alpha = [1., 0.];
                vertex.pbr = [0.1, 0.7];
                vertices.push(vertex);
                skin_vertices.push(SkinVertex {
                    position: p.extend(1.).to_array(),
                    normal: normal.extend(0.).to_array(),
                    joints: [joint, 0, 0, 0],
                    weights: [1., 0., 0., 0.],
                });
            }
            indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    };
    let blue = [0.08, 0.42, 0.85, 1.];
    let dark = [0.12, 0.16, 0.23, 1.];
    cube(Vec3::new(0., 1.95, 0.), Vec3::new(0.48, 0.6, 0.25), 0, blue);
    cube(Vec3::new(0., 2.75, 0.), Vec3::splat(0.28), 0, [0.8, 0.65, 0.35, 1.]);
    for (joint, x) in [(1, -0.65), (2, 0.65)] {
        cube(Vec3::new(x, 1.86, 0.), Vec3::new(0.17, 0.48, 0.19), joint, blue);
    }
    for (joint, x) in [(3, -0.28), (4, 0.28)] {
        cube(Vec3::new(x, 0.73, 0.), Vec3::new(0.21, 0.68, 0.22), joint, dark);
    }
    cube(Vec3::new(0., -0.12, 0.), Vec3::new(3., 0.1, 3.), 0, [0.22, 0.26, 0.3, 1.]);
    Ok(Rig { skeleton, binding, clip, vertices, skin_vertices, indices })
}
