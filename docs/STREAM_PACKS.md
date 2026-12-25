# Streaming packs

`gv_assets::stream_pack` writes deterministic GVS2 packs with an index and
independently zlib-compressed entries. Each decoded entry has a CRC32 checksum;
incompressible entries are stored raw. The reader also accepts legacy GVS1
packs, seeks to requested entries and limits stored and decoded sizes before
allocation. Names are slash-separated asset paths. Each nonempty path segment
uses ASCII letters, digits, dots, underscores and hyphens and cannot start with
a dot.

The reader validates index ranges and rejects overlapping blocks. GVS2 checks
both compressed and raw decoded payloads with CRC32. The original GVP1 sample
format remains available through `pack`.

`write_generated` writes sorted entries one at a time to a seekable destination.
It retains index positions and the current raw entry; compressed bytes stream
directly to the destination, avoiding a second entry-sized temporary buffer.
The in-memory `encode` path borrows existing source entries instead of cloning
them. Write to a temporary file and rename after success when replacing an
existing pack.

## Background loading

AsyncPackLoader bounds outstanding requests and reads entries on worker
threads. Request capacity is capped at 65,535, matching the pack format's
maximum entry count. Cancellation is cooperative around the read and decode
operation. Call poll to retrieve completions and release request capacity.
Each worker retains its own validated index and file handle. The pack must
remain immutable while the loader is alive. Create a new loader for a new pack.

Terrain regions use the GVT1 codec with explicit sample limits. The
stream_world example connects pack reads to region tickets and applies
terrain edits during activation.
