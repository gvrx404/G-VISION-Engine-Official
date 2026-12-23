# Collision-aware gameplay

Enable `gv-gameplay/jolt` to use `character_physics::step_characters_jolt`. Supply the Jolt world, capsule dimensions, timestep, input callback and optional body handle for each entity. Motor positions and transforms represent capsule centers in the physics world's local coordinate frame.

The adapter sweeps movement and probes for walkable ground. It updates the motor and transform together. Failed queries leave that entity unchanged. The caller owns the physics world and controls its update order.

Run the fixed-step sandbox example with

```powershell
cargo run --locked -p gv-sandbox --features jolt --example jolt_gameplay
```

The example uses `EngineApp::tick_with_fixed` to capture supports, step Jolt and update ECS characters on each fixed tick. The callback runs after fixed plugins and before frame plugins. The example prints the final motor state.

For an interactive GPU viewport, run

```powershell
cargo run --locked -p gv-render-wgpu --features visual-jolt --example character_view
```

Use WASD to move, Space to jump, arrow keys to orbit, P to pause and R to reset. Escape closes the window. The viewport displays the character as a box and the moving platform in cyan.

The island uses a procedural height mesh shared with the Jolt collider. Its base color and normal maps are generated procedurally. Water uses the shared analytic wave surface with animated normals and depth-based shoreline color. It is opaque and has no swimming or refraction yet.

The viewport provides terrain, water, atmosphere and collision tests. Import vegetation and other scene meshes through Studio's glTF or GLB asset workflow. Swimming and streamed terrain are outside this example's current scope.

For other physics backends, use `step_characters_with_resolver` to supply a movement resolver. The original scheduled character system uses a flat ground plane. A collision-aware schedule can call the resolver or Jolt adapter from a system with access to the physics world.

For step climbing, overlap recovery and moving-platform carry, use `step_characters_jolt_with_supports`. Call `CharacterSupports::capture` before advancing physics, then call the adapter after that physics step. The support snapshot is consumed each update. Supply the maximum step height and recovery distance in meters. Failed recovery leaves the entity unchanged.
