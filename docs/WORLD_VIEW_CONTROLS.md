# World View controls

Run `cargo run --locked -p gv-render-wgpu --features world-vegetation --example world_view` using the world pack setup described in `WORLD_STREAM.md`.

WASD moves the camera and arrow keys turn it. B raises terrain, M smooths it and L flattens it toward the aimed sample's elevation within 40 m. Z undoes and Y redoes terrain edits. A new stroke clears the redo history. F6 and F9 save and load terrain edits.

N lowers terrain. Use [ and ] to adjust the brush radius from 1 to 32 m. Use - and = to adjust strength from 0.1 to 1.0. The window title shows the current settings.

Hold the right mouse button to look around. F toggles flight mode. In flight mode WASD follows the view direction and Q / E moves down or up. Toggle F over resident terrain to return to ground movement.

Use the mouse wheel to adjust movement speed from 1 to 200 m/s. Hold Shift for a fourfold speed boost. The window title shows the selected speed and movement mode.

G toggles terrain collision during flight. Collision checks the movement ray against resident terrain and keeps the camera 0.3 m above sampled ground. Unloaded terrain has no collision.

Shift + 1–4 saves a camera bookmark. Press 1–4 to recall it. F11 saves bookmarks to `target/world-view-camera-bookmarks.txt` and F12 loads them.

X adds an 8 × 8 meter vegetation exclusion centered on the camera. C removes the most recently added zone. F7 saves zones to `target/world-view-exclusions.txt` and F8 loads them. These files are local to the working directory.
