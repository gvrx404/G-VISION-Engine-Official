# G-VISION Game Engine work

This folder contains the original delivery traversal project. The Rust engine workspace stays at the repository root.

## Generate the project

From `D:\G-vision`, run:

```powershell
cargo run --locked -p gv-player --example create_delivery_slice -- Game-engine/Delivery-Slice
```

The generator refuses to replace an existing folder. It creates a 1,000 m × 1,000 m project with a 900 m delivery route, two ramp blocks, rocks, pickup and delivery beacons, and a river current region.

## Validate and run

```powershell
cargo run --locked -p gv-player -- --check-project Game-engine/Delivery-Slice
cargo run --locked -p gv-player --features audio -- --project Game-engine/Delivery-Slice
```

In Player, press **Play**, hold **W** across the route, press **Space** near the green pickup beacon, then press **Space** near the amber delivery beacon. **Shift** runs and **C** crouches. Delivery progress can be saved with **Save Delivery**.

The portable release export is under `Game-engine/Delivery-Slice-Windows-2`. Run `.\gv-player.exe --project .\project` from that folder.

The slice uses the current box-based character and collision path. Its ramps and rocks are authored scene boxes; the river uses the shared water-region runtime. It does not yet include a character rig or a carved terrain mesh.
