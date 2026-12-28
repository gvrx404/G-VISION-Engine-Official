# Project water settings

Studio and Player optionally load `assets/water.gvwater` when starting Play. The file uses UTF-8 text and is limited to 64 KiB and 256 water bodies. A missing file means no project water and no rain.

The first non-comment line is `GWW1 <rain intensity>`, with rain from `0` (dry) to `1` (full rain). Each following non-comment line is:

```text
body <min_x> <min_z> <max_x> <max_z> <surface_y> <current_x_mps> <current_z_mps>
```

Bounds are half-open in world XZ coordinates. The water surface is a flat world-space height. Current is horizontal velocity in meters per second, limited to 50 m/s on either axis. `#` starts a comment line.

Example:

```text
GWW1 0.35
body 20 40 80 48 1.2 0.7 0.0
```

The runtime samples water depth and current every fixed PlaySession tick. Rain reduces the controller's terrain grip. In Studio, open a project and choose **Water…** in the toolbar to edit and save this file. Validation runs before saving. Its surfaces appear in Studio Play and Player.
