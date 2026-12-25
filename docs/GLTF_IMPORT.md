# glTF asset import

The asset crate reads local glTF and GLB files through
`gltf_file::read_gltf_file`. JSON glTF resources are embedded from the model
folder. Resource paths are bounded and confined to that folder.

Use `gltf_mesh::import_gltf` for static geometry. For a skinned primitive,
`gltf_animation::import_animated_primitive_file` loads geometry, joint
influences, the skeleton, inverse binds and relevant named clips together.
The caller supplies the mesh, primitive and skin indices.

Clips retain their source indices. Animations targeting other objects are
skipped. Unsupported animation channels return an error. The importer supports
up to four joint influences per vertex and up to 128 clips per skin.

The source file and combined embedded-resource limit is 32 MiB. Static imports
accept up to 2,000,000 vertices, 6,000,000 indices and 16,384 material sections
per mesh. Material images are limited to 4096 pixels per dimension and 128 MiB
of decoded RGBA data per import. Morph animation and animated non-joint
ancestors remain unsupported.

Static materials using glTF `OPAQUE`, `MASK` and `BLEND` alpha modes are
supported. Blend sections render before fog in back-to-front order using each
section's world-space bounds center, with depth testing enabled, depth writes
disabled and alpha blending. Intersecting transparent sections can still sort
imperfectly because sorting is per section rather than per triangle.
Transparent sections do not cast shadow maps.

Static material maps support `KHR_texture_transform` offset, rotation, scale
and per-map `texCoord` override for base color, metallic-roughness, emissive,
normal and occlusion UVs. Transformed coordinates are baked into imported
vertices, so renderer sampling and alpha-tested shadows use the same base UVs.

## GPU skinning

Enable the renderer's `asset-skinning` feature and pass the imported geometry to
`asset_skinning::ImportedSkinning::new`. Upload `render_vertices()` and the
mesh indices and materials to the forward renderer. Call `update_pose` or
`update_clip` before `ForwardRenderer::update_skinned_mesh` each frame.
Supply conservative animated bounds for culling. The geometry and palette must
share the same model-space coordinate system.

## Studio preview

Open **Animation preview** in Studio. Enter the local glTF or GLB path and
choose Inspect to list skinned primitives, or enter the mesh, primitive and
skin indices directly. Select a primitive and Load the file to select a clip,
scrub time and change playback speed. Loop or reverse playback, or step by
1/30 second while paused. Right-drag to look, middle-drag to pan, scroll to
zoom, or use Reset view to restore the camera. The preview leaves the scene
unchanged and does not copy the model into the project.

## Reusable animation buffers

For repeated CPU pose evaluation, use `AnimationClip::sample_into` and
`SkinBinding::palette_into` with caller-owned vectors. Both clear their
output on error while retaining capacity. The imported GPU skinning bridge
reuses these buffers across updates. GPU palette packing also retains its
CPU buffer across updates.

For runtime transitions, `ImportedSkinning::update_blended_poses` uploads a
blend of two local poses in skeleton order. An optional joint mask scales
the blend weight for each joint.

`ImportedSkinning::advance_machine` advances an `AnimationMachine` and uploads
its pose. Use `transition_to` to start a crossfade. A GPU upload failure can
occur after the machine advances. CPU-only callers can use `advance_into` with
reusable pose storage and `PoseScratch`.

`ImportedSkinning::update_blend_space_1d` and `update_blend_space_2d` sample
locomotion blend spaces at a normalized phase and upload the resulting pose.

`ImportedSkinning::update_constrained_pose` applies ordered model-space IK
constraints before uploading a local pose. CPU callers can reuse output and
matrix storage with `ik::apply_constraints_into` and `ConstraintScratch`.

## CPU animation benchmark

Run `cargo run --locked --release -p gv-animation --example pose_palette_bench`
to compare allocating and reusable pose and palette APIs. The benchmark uses
synthetic joint chains and reports median CPU time across seven rounds.
Local results are in `benchmarks/results/animation-pose-palette-local.json`.
Results exclude GPU dispatch and depend on the host and workload.
