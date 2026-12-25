# Skeletal animation

Use `AnimationClip::sample_into` with a reusable `Vec<Transform>` to retain pose storage across frames. The buffer is cleared on error.

`AnimationMachine::pose_into` also accepts reusable `PoseScratch` storage for crossfades. `blend_poses_into` blends into a caller-owned output buffer.

`AnimationScheduler::schedule_into` selects due characters under a per-frame count limit and rotates the selection cursor. Batch interval changes and failed-evaluation retries validate completely before mutation; scheduler checkpoints restore registered entries in place.

Gameplay `MotionSearchBudget` keeps at most the configured number of due character IDs while selecting in round-robin order. It returns allocation failure before any character advances.

`gv_animation::ik::two_bone` solves a directly connected three-joint chain toward a model-space target and pole point. It returns a local pose, supports a [0, 1] blend weight and clamps unreachable targets. The chain and its ancestors require uniform scale.

`gv_animation::ik::look_at` rotates a joint's local axis toward a model-space point. It supports weighted aiming and requires uniform scale on the joint and its ancestors. A target at the joint position is rejected.

`ik::apply_constraints` evaluates look-at and two-bone constraints in caller-supplied order and returns the resulting local pose. Invalid constraints return an error without modifying the input pose.

`PlaybackClock::advance_character_frame` advances once and returns the in-place pose, root motion and crossed markers. Errors restore the clock. `PlaybackClock::sample_into` accepts reusable pose storage.

Root motion uses f64 playback times and cancels shared cycles before computing frame displacement. `AnimationClip::root_motion_precise` exposes this path directly.

The `gv-animation` crate provides validated joint hierarchies, local transforms, model-space matrix evaluation and keyframe clip sampling. Parents precede children, joint names are unique, and scales must be positive. Empty tracks use the skeleton rest transform.

Clips support clamped and looping time, linear translation and scale interpolation, and shortest-path quaternion interpolation. Looping wraps time at the duration; author matching endpoint poses for seamless loops.

`SkinBinding::from_rest` derives inverse bind matrices from the rest pose. `palette` produces model-space skinning matrices in joint order and checks the skeleton hierarchy matches the binding.

`blend_poses` crossfades local poses with a weight in [0, 1]. An optional joint mask scales the weight per joint. Both poses and mask must use the same joint order.

`additive_pose` applies reference-relative translation, local rotation and scale ratios to a base pose. It accepts the same weight and mask range as crossfades.

`AnimationClip::root_motion` extracts a rigid displacement between times in the starting root's local frame. Loop playback accumulates complete cycles, including reverse playback. The caller applies the displacement to the character and removes the corresponding root movement from the rendered pose to avoid double motion. Scale is ignored. Requests exceeding one million cycles are rejected.

`gv_animation::events::EventTrack` stores named markers in [0, duration). Query `between` with unwrapped playback times to retrieve crossed markers in playback order. Forward intervals use (from, to] and reverse intervals use [to, from). A caller-supplied limit bounds returned events; excessive requests return an error.

`gv_animation::state_machine::AnimationMachine` advances indexed clip states with playback speed and crossfades. Live source states continue advancing during a transition. Interrupting a fade captures the current blended pose to preserve continuity.

`gv_animation::blend_space::BlendSpace1D` blends adjacent clips by a scalar parameter such as movement speed. Clips share a normalized phase and retain their own durations. Values outside the sample range select the nearest endpoint.

`BlendSpace2D` uses caller-supplied triangles for directional locomotion. It blends poses using barycentric weights and projects positions outside the triangles to the nearest edge. Clips share the same normalized phase.

`SkinBinding::from_inverse_bind` accepts finite, invertible affine matrices in skeleton joint order.

`gv_assets::gltf_skeleton::import_skin` imports a selected glTF skin from GLB or embedded glTF. It folds non-joint ancestors into local transforms, sorts joints by hierarchy and returns the source-slot remap. Inverse bind matrices follow the same remap. Reflections and shear in joint transforms are rejected.

`import_primitive_skin` imports and normalizes up to four influences per source vertex, remapping joint slots to the imported skeleton. It rejects extra influence sets and invalid weights.

The mesh, skeleton, and animation import paths reserve bounded vertex, index, influence, hierarchy, and sampled-key storage fallibly. Allocation failure returns an import error; hierarchy cycle checks use bounded parent walks without allocating a visited set for every joint.

`SkinPalette` provides a CPU reference for four-weight linear blend skinning. It prepares inverse-transpose normal matrices once per pose and normalizes the blended normal.

`gv_render_wgpu::skinning::GpuSkinning` uploads source vertices and a matrix palette, then dispatches compute skinning into a reusable vertex buffer. Update the palette before submitting the command buffer. Output contains position and normal as two Float32x4 attributes. The headless GPU readback test compares output against the CPU reference.

After uploading a forward mesh, call `ForwardRenderer::update_skinned_mesh` once per rendered frame with the matching skin source and conservative world-space bounds. The renderer transfers positions and normals, preserves material attributes, and settles motion history after rendering. Upload a new mesh to change skin sources or return to CPU vertex updates.

`import_skinned_primitive` returns one mesh-local triangle primitive with materials, its skeleton and matching vertex influences. Supply the glTF mesh, primitive and skin indices. The static scene importer continues to reject skinned nodes.

`gv_assets::gltf_animation::import_clip` imports linear, step and cubic spline translation, rotation and scale channels for a selected skin. Cubic curves retain their time-scaled Hermite tangents and normalize sampled rotations. Interpolation is selected per component. Morph and animated folded-ancestor channels are rejected. Animated joints with nonidentity folded ancestors are also rejected.

Imported joint transforms include scene ancestors, so callers must apply the inverse mesh-node world transform to the skinning palette when rendering in mesh-local space.

## GPU preview

Run `cargo run --locked -p gv-render-wgpu --example animation_preview -- target/animation-preview.png` to render a procedural character through the forward skinning path. The example renders 45 frames and writes the final frame as a PNG. It requires a compatible GPU adapter.

For a live window, run `cargo run --locked -p gv-render-wgpu --example animation_view`. Space pauses playback, + and - adjust speed, left and right arrows orbit the camera, R resets the view, and Escape closes the window.

![Procedural GPU-skinned character](media/animation-preview.png)
