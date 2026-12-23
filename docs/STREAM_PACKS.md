# Streaming packs

`gv_assets::stream_pack` writes deterministic GVS1 packs with an index and
independently zlib-compressed blocks. Incompressible entries are stored raw.
The reader seeks to requested entries and limits stored and decoded sizes
before allocation. Names are flat identifiers using ASCII letters, digits,
dots, underscores and hyphens.

The reader validates index ranges and rejects overlapping blocks. Compressed
blocks use the zlib checksum. Raw blocks currently have no checksum.
The original GVP1 sample format remains available through `pack`.

`write_generated` writes sorted entries one at a time to a seekable destination.
It retains the index positions and one compressed block at a time. Write to a
temporary file and rename after success when replacing an existing pack.
## Background loading

AsyncPackLoader bounds outstanding requests and reads entries on worker
threads. Cancellation is cooperative around the read and decode operation.
Call poll to retrieve completions and release request capacity.
Each worker retains its own validated index and file handle. The pack must
remain immutable while the loader is alive. Create a new loader for a new pack.

Terrain regions use the GVT1 codec with explicit sample limits. The
stream_world example connects pack reads to region tickets and applies
terrain edits during activation.
