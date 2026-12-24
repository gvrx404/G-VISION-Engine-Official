use glam::{Mat4, Vec3};
use gv_render::{Camera, RenderBackend, RenderGraph};
use gv_render_wgpu::*;
use wgpu::*;

#[test]
#[ignore = "requires a GPU adapter"]
fn local_lights_change_mesh_pixels() {
    let gpu = GpuContext::headless().unwrap();
    let size = Extent3d { width: 64, height: 64, depth_or_array_layers: 1 };
    let image = gpu.device.create_texture(&TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let output = image.create_view(&Default::default());
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8UnormSrgb, 64, 64).unwrap();
    renderer.set_sun_light(Vec3::Y, Vec3::ZERO).unwrap();
    assert!(renderer.set_shadow_bias(f32::NAN).is_err());
    assert!(renderer.set_shadow_bias(-0.01).is_err());
    assert!(renderer.set_shadow_filter_radius(4).is_err());
    renderer.set_shadow_filter_radius(3).unwrap();
    renderer.set_shadow_filter_radius(1).unwrap();
    renderer.set_shadow_bias(0.001).unwrap();
    assert!(renderer
        .set_point_light(Some(PointLight { position: Vec3::ZERO, radiance: Vec3::ONE, radius: 0. }))
        .is_err());
    assert!(renderer
        .set_point_light(Some(PointLight { position: Vec3::splat(f32::NAN), radiance: Vec3::ONE, radius: 3. }))
        .is_err());
    let vertices = [[-1., -1., -2.], [1., -1., -2.], [0., 1., -2.]].map(|position| MeshVertex {
        position,
        normal: [0., 0., 1.],
        material: [0.7, 0.7, 0.7, 0.],
        uv: [0.; 2],
        alpha: [1., 0.],
        double_sided: 0,
        emissive: [0.; 3],
        pbr: [0., 1.],
        uv_mr: [0.; 2],
        uv_emissive: [0.; 2],
        uv_normal: [0.; 2],
        uv_occlusion: [0.; 2],
        map_factors: [0.; 2],
    });
    renderer.upload_mesh(&vertices, &[0, 1, 2]).unwrap();
    let capture = |renderer: &mut ForwardRenderer| {
        let mut frame = renderer.frame(&output);
        frame
            .begin_frame(Camera {
                view: Mat4::IDENTITY,
                projection: Mat4::perspective_rh(1.57, 1., 0.1, 100.),
                position: Vec3::ZERO,
            })
            .unwrap();
        frame.execute(&RenderGraph::forward()).unwrap();
        frame.end_frame().unwrap();
        let gpu = &renderer.gpu;
        let buffer = gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size: 64 * 256,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            image.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &buffer,
                layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
            },
            size,
        );
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.slice(..).map_async(MapMode::Read, move |result| tx.send(result).unwrap());
        gpu.device
            .poll(PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(20)) })
            .unwrap();
        rx.recv().unwrap().unwrap();
        let data = buffer.slice(..).get_mapped_range().unwrap();
        let pixel: [u8; 3] = data[32 * 256 + 32 * 4..][..3].try_into().unwrap();
        drop(data);
        buffer.unmap();
        pixel
    };
    let unlit = capture(&mut renderer);
    assert!(renderer.set_exposure_ev(f32::NAN).is_err());
    assert!(renderer.set_exposure_ev(11.).is_err());
    renderer.set_exposure_ev(2.).unwrap();
    let exposed = capture(&mut renderer);
    assert!(exposed[1] > unlit[1] + 10, "base {unlit:?}, exposed {exposed:?}");
    renderer.set_exposure_ev(0.).unwrap();
    assert_eq!(capture(&mut renderer), unlit);
    renderer.set_tone_mapper(ToneMapper::Reinhard);
    let reinhard = capture(&mut renderer);
    renderer.set_tone_mapper(ToneMapper::Linear);
    let linear = capture(&mut renderer);
    assert_ne!(reinhard, unlit);
    assert_ne!(linear, reinhard);
    renderer.set_tone_mapper(ToneMapper::Filmic);
    renderer
        .set_point_light(Some(PointLight {
            position: Vec3::new(0., 0., -1.),
            radiance: Vec3::new(4., 0., 0.),
            radius: 4.,
        }))
        .unwrap();
    let lit = capture(&mut renderer);
    assert!(lit[0] > unlit[0] + 25, "unlit {unlit:?}, lit {lit:?}");
    assert!(lit[1].abs_diff(unlit[1]) < 5, "unlit {unlit:?}, lit {lit:?}");
    renderer.set_point_light(None).unwrap();
    let mut spot = SpotLight {
        position: Vec3::new(0., 0., -1.),
        direction: -Vec3::Z,
        radiance: Vec3::new(0., 4., 0.),
        range: 4.,
        inner_angle: 0.3,
        outer_angle: 0.6,
    };
    assert!(renderer.set_spot_light(Some(SpotLight { direction: Vec3::ZERO, ..spot })).is_err());
    assert!(renderer.set_spot_light(Some(SpotLight { outer_angle: 0.2, ..spot })).is_err());
    renderer.set_spot_light(Some(spot)).unwrap();
    let inside = capture(&mut renderer);
    assert!(inside[1] > unlit[1] + 25, "unlit {unlit:?}, inside {inside:?}");
    spot.direction = Vec3::Z;
    renderer.set_spot_light(Some(spot)).unwrap();
    let outside = capture(&mut renderer);
    assert!(outside[1].abs_diff(unlit[1]) < 5, "unlit {unlit:?}, outside {outside:?}");
    renderer.set_spot_light(None).unwrap();
    assert!(renderer.set_ambient_intensity(f32::NAN).is_err());
    assert!(renderer.set_ambient_intensity(-1.).is_err());
    renderer.set_ambient_intensity(0.).unwrap();
    let dark = capture(&mut renderer);
    assert!(unlit[1] > dark[1] + 10, "ambient {unlit:?}, dark {dark:?}");
    renderer.set_ambient_intensity(1.).unwrap();
    assert_eq!(capture(&mut renderer), unlit);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn normal_and_occlusion_textures_change_rendered_pixels() {
    let gpu = GpuContext::headless().unwrap();
    let size = Extent3d { width: 64, height: 64, depth_or_array_layers: 1 };
    let image = gpu.device.create_texture(&TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let output = image.create_view(&Default::default());
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8UnormSrgb, 64, 64).unwrap();
    let mut vertices = Vec::new();
    for (offset, factors) in [(-1.2, [0., 0.]), (0., [1., 0.]), (1.2, [0., 1.])] {
        for (position, uv) in [([-0.5, -0.8, -2.], [0., 0.]), ([0.5, -0.8, -2.], [1., 0.]), ([0., 0.8, -2.], [0.5, 1.])]
        {
            vertices.push(MeshVertex {
                position: [position[0] + offset, position[1], position[2]],
                normal: [0., 0., 1.],
                material: [1., 1., 1., 0.],
                uv,
                alpha: [1., 0.],
                double_sided: 0,
                emissive: [0.; 3],
                pbr: [0., 1.],
                uv_mr: uv,
                uv_emissive: uv,
                uv_normal: uv,
                uv_occlusion: uv,
                map_factors: factors,
            });
        }
    }
    let normal = renderer.create_mesh_texture([1, 1], &[255, 128, 255, 255], &Default::default()).unwrap();
    let ao = renderer.create_mesh_texture([1, 1], &[0, 0, 0, 255], &Default::default()).unwrap();
    renderer
        .upload_mesh_draws(
            &vertices,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8],
            vec![
                MeshDraw {
                    indices: 0..3,
                    alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                    base_color: None,
                    metallic_roughness: None,
                    emissive: None,
                    normal_map: None,
                    ambient_occlusion: None,
                },
                MeshDraw {
                    indices: 3..6,
                    alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                    base_color: None,
                    metallic_roughness: None,
                    emissive: None,
                    normal_map: Some(normal),
                    ambient_occlusion: None,
                },
                MeshDraw {
                    indices: 6..9,
                    alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                    base_color: None,
                    metallic_roughness: None,
                    emissive: None,
                    normal_map: None,
                    ambient_occlusion: Some(ao),
                },
            ],
        )
        .unwrap();
    let mut frame = renderer.frame(&output);
    frame
        .begin_frame(Camera {
            view: Mat4::IDENTITY,
            projection: Mat4::perspective_rh(1.57, 1., 0.1, 100.),
            position: Vec3::ZERO,
        })
        .unwrap();
    frame.execute(&RenderGraph::forward()).unwrap();
    frame.end_frame().unwrap();
    let gpu = &renderer.gpu;
    let buffer = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 64 * 256,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        image.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &buffer,
            layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
        },
        size,
    );
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(MapMode::Read, move |result| tx.send(result).unwrap());
    gpu.device
        .poll(PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(20)) })
        .unwrap();
    rx.recv().unwrap().unwrap();
    let data = buffer.slice(..).get_mapped_range().unwrap();
    let neutral = &data[32 * 256 + 13 * 4..][..3];
    let mapped = &data[32 * 256 + 32 * 4..][..3];
    let occluded = &data[32 * 256 + 51 * 4..][..3];
    assert!(neutral[0] > mapped[0] + 10, "neutral {neutral:?}, normal {mapped:?}");
    assert!(neutral[0] > occluded[0] + 10, "neutral {neutral:?}, occluded {occluded:?}");
}

#[test]
#[ignore = "requires a GPU adapter"]
fn indexed_mesh_draws_textured_and_untextured_sections() {
    let gpu = GpuContext::headless().unwrap();
    let size = Extent3d { width: 64, height: 64, depth_or_array_layers: 1 };
    let image = gpu.device.create_texture(&TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let output = image.create_view(&Default::default());
    let mut renderer = ForwardRenderer::new(gpu, TextureFormat::Rgba8UnormSrgb, 64, 64).unwrap();
    let triangle = [[-0.5, -0.8, -2.], [0.5, -0.8, -2.], [0., 0.8, -2.]];
    let mut vertices = Vec::new();
    for (offset, material) in [(-1.2, [1., 1., 1., 1.]), (0., [1., 1., 1., 1.]), (1.2, [1., 0., 0., 1.])] {
        vertices.extend(triangle.map(|[x, y, z]| MeshVertex {
            position: [x + offset, y, z],
            normal: [0., 0., 1.],
            material,
            uv: [0.25, 0.25],
            uv_mr: [0.25, 0.25],
            uv_emissive: [0.25, 0.25],
            uv_normal: [0.25, 0.25],
            uv_occlusion: [0.25, 0.25],
            map_factors: [0., 0.],
            alpha: [1., 0.],
            double_sided: 0,
            emissive: [0.; 3],
            pbr: [0., 1.],
        }));
    }
    for vertex in &mut vertices[..3] {
        vertex.alpha = [1., 0.5];
    }
    for vertex in &mut vertices[6..9] {
        vertex.double_sided = 1;
        vertex.material = [0.; 4];
        vertex.emissive = [1., 0., 0.];
    }
    vertices.extend(triangle.map(|[x, y, _]| MeshVertex {
        position: [(x - 1.2) * 1.5, y * 1.5, -3.],
        normal: [0., 0., 1.],
        material: [1., 0., 0., 1.],
        uv: [0., 0.],
        uv_mr: [0., 0.],
        uv_emissive: [0., 0.],
        uv_normal: [0., 0.],
        uv_occlusion: [0., 0.],
        map_factors: [0., 0.],
        alpha: [1., 0.],
        double_sided: 0,
        emissive: [0.; 3],
        pbr: [0., 1.],
    }));
    vertices.extend(triangle.map(|[x, y, _]| MeshVertex {
        position: [x, y, -1.5],
        normal: [0., 0., 1.],
        material: [1., 0., 1., 1.],
        uv: [0., 0.],
        uv_mr: [0., 0.],
        uv_emissive: [0., 0.],
        uv_normal: [0., 0.],
        uv_occlusion: [0., 0.],
        map_factors: [0., 0.],
        alpha: [1., 0.],
        double_sided: 0,
        emissive: [0.; 3],
        pbr: [0., 1.],
    }));
    let highlight = [[-0.35, 1., -2.], [0.35, 1., -2.], [0., 1.8, -2.]];
    for (offset, pbr) in [(-0.7, [0., 1.]), (0., [1., 0.1]), (0.7, [1., 1.])] {
        vertices.extend(highlight.map(|[x, y, z]| MeshVertex {
            position: [x + offset, y, z],
            normal: [0., 0., 1.],
            material: [1., 1., 1., 0.],
            uv: [0., 0.],
            uv_mr: [0., 0.],
            uv_emissive: [0., 0.],
            uv_normal: [0., 0.],
            uv_occlusion: [0., 0.],
            map_factors: [0., 0.],
            alpha: [1., 0.],
            double_sided: 0,
            emissive: [0.; 3],
            pbr,
        }));
    }
    assert!(renderer.upload_mesh(&vertices, &[0, 1, 24]).is_err());
    let texels = [0, 255, 0, 0, 0, 0, 255, 255];
    let texture = renderer
        .create_mesh_texture([2, 1], &texels, &SamplerDescriptor { lod_max_clamp: 0., ..Default::default() })
        .unwrap();
    let mipmapped = renderer
        .create_mesh_texture(
            [2, 1],
            &texels,
            &SamplerDescriptor { lod_min_clamp: 1., lod_max_clamp: 1., ..Default::default() },
        )
        .unwrap();
    let indices = [0, 1, 2, 3, 4, 5, 8, 7, 6, 9, 10, 11, 14, 13, 12, 15, 16, 17, 18, 19, 20, 21, 22, 23];
    assert!(renderer
        .upload_mesh_draws(
            &vertices,
            &indices,
            vec![MeshDraw {
                indices: 0..4,
                alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                base_color: None,
                metallic_roughness: None,
                emissive: None,
                normal_map: None,
                ambient_occlusion: None
            }]
        )
        .is_err());
    renderer
        .upload_mesh_draws(
            &vertices,
            &indices,
            vec![
                MeshDraw {
                    indices: 0..3,
                    alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                    base_color: Some(texture),
                    metallic_roughness: None,
                    emissive: None,
                    normal_map: None,
                    ambient_occlusion: None,
                },
                MeshDraw {
                    indices: 3..6,
                    alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                    base_color: Some(mipmapped),
                    metallic_roughness: None,
                    emissive: None,
                    normal_map: None,
                    ambient_occlusion: None,
                },
                MeshDraw {
                    indices: 6..9,
                    alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                    base_color: None,
                    metallic_roughness: None,
                    emissive: None,
                    normal_map: None,
                    ambient_occlusion: None,
                },
                MeshDraw {
                    indices: 9..12,
                    alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                    base_color: None,
                    metallic_roughness: None,
                    emissive: None,
                    normal_map: None,
                    ambient_occlusion: None,
                },
                MeshDraw {
                    indices: 12..15,
                    alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                    base_color: None,
                    metallic_roughness: None,
                    emissive: None,
                    normal_map: None,
                    ambient_occlusion: None,
                },
                MeshDraw {
                    indices: 15..24,
                    alpha_mode: gv_assets::mesh::AlphaMode::Opaque,
                    base_color: None,
                    metallic_roughness: None,
                    emissive: None,
                    normal_map: None,
                    ambient_occlusion: None,
                },
            ],
        )
        .unwrap();
    let mut frame = renderer.frame(&output);
    frame
        .begin_frame(Camera {
            view: Mat4::IDENTITY,
            projection: Mat4::perspective_rh(1.57, 1., 0.1, 100.),
            position: Vec3::ZERO,
        })
        .unwrap();
    frame.execute(&RenderGraph::forward()).unwrap();
    frame.end_frame().unwrap();
    let gpu = &renderer.gpu;
    let buffer = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 64 * 256,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        image.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &buffer,
            layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
        },
        size,
    );
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(MapMode::Read, move |result| tx.send(result).unwrap());
    gpu.device
        .poll(PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(20)) })
        .unwrap();
    rx.recv().unwrap().unwrap();
    let data = buffer.slice(..).get_mapped_range().unwrap();
    let left = &data[32 * 256 + 13 * 4..][..3];
    let middle = &data[32 * 256 + 32 * 4..][..3];
    let right = &data[32 * 256 + 51 * 4..][..3];
    assert!(left[0] > 200 && left[1] < 100 && left[2] < 100, "{left:?}");
    assert!(right[0] > 200 && right[1] < 100, "{right:?}");
    assert!(middle[1] > 170 && middle[2] > 170 && middle[0] < 100, "{middle:?}");
    let diffuse = &data[10 * 256 + 21 * 4..][..3];
    let smooth = &data[10 * 256 + 32 * 4..][..3];
    let metal = &data[10 * 256 + 43 * 4..][..3];
    assert!(diffuse[0] > metal[0] + 25, "diffuse {diffuse:?}, metal {metal:?}");
    assert!(metal[0] > smooth[0] + 25, "rough {metal:?}, smooth {smooth:?}");
}

#[test]
#[ignore = "requires an adapter, including a software adapter"]
fn depth_and_tonemap_readback() {
    let gpu = GpuContext::headless().unwrap();
    println!("{} {:?}", gpu.adapter_name(), gpu.adapter.get_info().backend);
    let mut resources = GpuResources::default();
    let id = resources.create_buffer(&gpu.device, "scratch", 256, BufferUsages::COPY_DST);
    assert_eq!(resources.get(id).unwrap().size(), 256);
    assert!(resources.destroy(id));
    assert!(resources.get(id).is_none());
    let size = Extent3d { width: 64, height: 64, depth_or_array_layers: 1 };
    let format = TextureFormat::Rgba8UnormSrgb;
    let image = gpu.device.create_texture(&TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let output = image.create_view(&Default::default());
    let mut renderer = ForwardRenderer::new(gpu, format, 32, 32).unwrap();
    assert!(renderer.set_sun_light(Vec3::ZERO, Vec3::ONE).is_err());
    assert!(renderer.set_sun_light(Vec3::Y, Vec3::splat(f32::NAN)).is_err());
    renderer.set_sun_light(Vec3::Y, Vec3::splat(2.)).unwrap();
    renderer.set_sun_light(Vec3::new(-0.55, 0.83, 0.42), Vec3::new(1.85, 1.52, 1.18)).unwrap();
    assert!(renderer.resize(0, 64).is_err());
    renderer.resize(64, 64).unwrap();
    assert!(renderer.reload_scene("bad wgsl").is_err());
    #[cfg(feature = "effects")]
    {
        let mut fx = gv_effekseer::Effects::new().unwrap();
        let root = std::env::var_os("EFFEKSEER_SOURCE_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "../../third_party/Effekseer".into());
        assert!(fx.load(&std::fs::read(root.join("Examples/Resources/CullingSprite.efkefc")).unwrap()));
        fx.play(Vec3::new(0., 0., -1.)).unwrap();
        let mut sprites = [[0.; 8]; 128];
        let mut drawn = false;
        for _ in 0..30 {
            let batch = fx.sprites(1. / 60., &mut sprites).unwrap();
            if batch.is_empty() {
                continue;
            }
            renderer.upload_sprites(batch).unwrap();
            let mut f = renderer.frame(&output);
            f.begin_frame(Camera {
                view: Mat4::IDENTITY,
                projection: Mat4::perspective_rh(1., 1., 0.1, 100.),
                position: Vec3::ZERO,
            })
            .unwrap();
            f.execute(&RenderGraph::forward()).unwrap();
            f.end_frame().unwrap();
            drawn = true;
            break;
        }
        assert!(drawn);
    }
    renderer.upload_sprites(&[[0., 0., -2.5, 1., 0., 0., 1., 1.], [0.5, 0., -1., 0.4, 0., 0., 1., 1.]]).unwrap();
    renderer
        .upload(&[
            BoxInstance {
                center: [0., 0., -2.],
                half_size: [0.7, 0.7, 0.1],
                material: [1., 0., 0., 1.],
                rotation: [0., 0., 0., 1.],
            },
            BoxInstance {
                center: [0., 0., -3.],
                half_size: [1.6, 1.6, 0.1],
                material: [0., 1., 0., 1.],
                rotation: [0., 0., 0., 1.],
            },
        ])
        .unwrap();
    {
        let mut f = renderer.frame(&output);
        assert!(f.end_frame().is_err());
        f.begin_frame(Camera {
            view: Mat4::IDENTITY,
            projection: Mat4::perspective_rh(90f32.to_radians(), 1., 0.1, 100.),
            position: Vec3::ZERO,
        })
        .unwrap();
        assert!(f.execute(&RenderGraph::default()).is_err());
        f.execute(&RenderGraph::forward()).unwrap();
        f.end_frame().unwrap();
    }
    let gpu = &renderer.gpu;
    let buffer = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 64 * 256,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut e = gpu.device.create_command_encoder(&Default::default());
    e.copy_texture_to_buffer(
        image.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &buffer,
            layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
        },
        size,
    );
    gpu.queue.submit([e.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(MapMode::Read, move |result| tx.send(result).unwrap());
    gpu.device
        .poll(PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(20)) })
        .unwrap();
    rx.recv().unwrap().unwrap();
    let data = buffer.slice(..).get_mapped_range().unwrap();
    let pixel = |x: usize| &data[32 * 256 + x * 4..32 * 256 + x * 4 + 3];
    println!("front {:?}, back {:?}, sky {:?}", pixel(32), pixel(17), pixel(1));
    assert!(pixel(32)[0] > 200 && pixel(32)[1] < 100);
    assert!(pixel(17)[1] > 200 && pixel(17)[0] < 100);
    assert!(pixel(1)[2] > pixel(1)[0]);
    assert!(pixel(48)[2] > 200 && pixel(48)[1] < 110);
}
