# G-VISION Game Engine work

This folder contains the original delivery traversal project. The Rust engine workspace stays at the repository root.

## Generate the project

From `D:\G-vision`, run:

```powershell
cargo run --locked -p gv-player --example create_delivery_slice -- Game-engine/Delivery-Slice
```

The generator refuses to replace an existing folder. It creates a 1,000 m × 1,000 m project with a 900 m delivery route, a walkable mesh ridge across the route, off-route rock obstacles, pickup and delivery beacons, and a river current region.

## Validate and run

```powershell
cargo run --locked -p gv-player -- --check-project Game-engine/Delivery-Slice
cargo run --locked -p gv-player --features "native audio" -- --project Game-engine/Delivery-Slice
```

In the native Player build, press **Play**, hold **W** across the route, press **Space** near the green pickup beacon, then press **Space** near the amber delivery beacon. The cargo case follows the player at its configured mount while carrying and rests at the delivery point after drop-off. **Shift** runs, **C** crouches, and **Q/E** brace left/right while carrying. The HUD shows stamina, balance and cargo condition. Delivery progress can be saved with **Save Delivery**. Build Studio with `cargo run --locked -p gv-editor --features native --bin gv-studio -- --project Game-engine/Delivery-Slice` to try the same route in Studio Play.

To create a portable native Windows export with footsteps enabled, run `cargo run --release --locked -p gv-player --features "native audio" -- --package Game-engine/Delivery-Slice Game-engine/Delivery-Slice-Windows-M6-Audio`, then run `Game-engine/Delivery-Slice-Windows-M6-Audio/gv-player.exe --project Game-engine/Delivery-Slice-Windows-M6-Audio/project`.

The mesh ridge is a collision surface in native builds; the default box backend cannot climb it. A 32 m terrain cell changes from soil to mud along the route, using the shared grip and footstep surface data. The player has an original low poly rig, walk cycle, and grounded leg IK. The 40 m river crossing has shallow water with a northbound current; project rain also lowers movement grip. The sample still uses broad terrain meshes rather than a carved landscape.
