# Heightfield interchange

The terrain converter reads GVT1 region files and binary grayscale PGM images.
Supply the same world height range on export and import.

```powershell
cargo run --locked -p gv-terrain --bin heightfield -- export region.gvt terrain.pgm -20 180
cargo run --locked -p gv-terrain --bin heightfield -- import region.gvt terrain.pgm edited.gvt -20 180
```

The converter creates new output files and refuses to overwrite existing files.
Export uses 16-bit PGM. Import accepts 8-bit and 16-bit PGM and preserves the
base region's material weights and holes. Heights outside the export range are
rejected. The PGM round trip quantizes heights to the selected range.

For streamed worlds, `import_heightfield_transaction` applies a matching
region through the shared sample grid. All regions touching its borders must
be resident. The resulting transaction supports undo and redo. Save dirty
regions through the terrain edit store.

Terrain files may also be packed using the smaller of GVT1 and the lossless
GVZ1 byte-run encoding. Both formats are accepted by the terrain decoder and
partition streamer. GVZ1 carries a checksum and a decoded-size limit.

```powershell
cargo run --locked -p gv-terrain --bin heightfield -- pack region.gvt packed.region
cargo run --locked -p gv-terrain --bin heightfield -- decompress packed.region unpacked.gvt
```

Run the compression benchmark with

```powershell
cargo run --locked --release -p gv-terrain --example region_compression_benchmark
```

A local Ryzen 5 7600X run measured 594,461 raw bytes and 9,176 packed bytes
for a flat 257 Ã— 257 region. Noisy data grew to 599,105 bytes with forced
compression. The pack command selects raw encoding when it is smaller.
The benchmark reports median encode and decode times over five iterations.

Inspect either packed or raw regions before importing or shipping them.

```powershell
cargo run --locked -p gv-terrain --bin heightfield -- inspect region.gvt
```

The report includes height bounds, sample count, masked quads and the number
of control samples whose weights do not sum to 255. Unnormalized weights are
reported for review. Malformed region data is rejected.

Terrain allocation estimates can be reproduced with the following command.

    cargo run --locked --release -p gv-terrain --example terrain_memory

The example reports vector capacities for resident heights, controls and holes,
plus generated collision vertices and indices and the packed file length.
Allocator overhead, temporary allocations and GPU resources are excluded.
For a flat 257 × 257 region, the measured resident vectors used 594,441 bytes
and the collision vectors used 2,365,452 bytes. The packed file was 9,176 bytes.

Check adjacent region borders with

    cargo run --locked -p gv-terrain --bin heightfield -- seam west.gvt east.gvt 0.001

The command compares height samples within the given tolerance and exact
material weights. A mismatch returns a failure exit code. Hole flags describe
quads and are excluded from the border comparison.

Generate a grayscale terrain lighting preview with

    cargo run --locked -p gv-terrain --bin heightfield -- light-preview region.gvt preview.pgm 1 2 1 0.1 0.8

The direction points toward the light. Ambient and intensity are linear
values. The image contains one pixel per quad and marks holes black.
Thermal erosion is available through the resident terrain transaction API.
It preserves region borders and supports undo and redo.
