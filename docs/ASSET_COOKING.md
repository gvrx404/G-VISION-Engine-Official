# Cooking asset packs

Create a source directory containing files and subdirectories with ASCII letters, digits,
dots, underscores or hyphens in their names. Components cannot start with a dot.
Nested names are stored with forward slashes and must fit within 255 bytes.
Symlinks are rejected. The output must be outside the source tree.

    cargo run --locked -p gv-assets --bin gv-cook -- path/to/input path/to/new.pack
    cargo run --locked -p gv-assets --bin gv-cook -- --verify path/to/new.pack

The cooker publishes a new file only after validating every entry. It refuses
to overwrite existing files. Each entry is limited to 256 MiB. The output
filesystem must support hard links. Runtime readers can use StreamPack or
AsyncPackLoader with explicit read limits.

New packs use GVS2 with a CRC32 for each decoded entry. Runtime readers also
accept GVS1 for compatibility. The CLI verification command requires GVS2.
CRC32 detects accidental corruption and does not authenticate a pack.

Use `gv-cook --inspect path/to/new.pack` for JSON index metadata. Inspection
does not decode or verify payloads.


## Animation event tracks

Create a JSON source with a duration in seconds and markers within the interval
from zero inclusive to the duration exclusive.

```json
{
  "duration": 1.0,
  "events": [
    {"time": 0.25, "name": "left_foot"},
    {"time": 0.75, "name": "right_foot"}
  ]
}
```

```sh
cargo run --locked -p gv-assets --bin gv-cook -- --events walk.json walk.events
```

The destination must be new. Load the resulting bytes with
`gv_animation::events::EventTrack::from_bytes`. Place the cooked file in the
source directory when building a streaming pack.

## Animation clips

Inspect the animations associated with a skin, then cook a selected clip.

```sh
cargo run --locked -p gv-assets --bin gv-cook -- --skin-list character.glb 0
cargo run --locked -p gv-assets --bin gv-cook -- --clip character.glb 0 0 walk.gac
```

The indices select the skin and source animation. The destination must be new.
Load the bytes with gv_animation::AnimationClip::from_cooked_bytes and sample
against the skeleton imported from the same skin. Joint order must match.
The GAC1 format stores clip tracks and interpolation modes. It does not include
the skeleton or animation event markers.

## Skeleton-bound animation clips

Prefer a bound clip when the runtime needs to verify skeleton compatibility.

```sh
cargo run --locked -p gv-assets --bin gv-cook -- --bound-clip character.glb 0 0 walk.gab
```

Load using gv_animation::bound_clip::decode(bytes, skeleton). The decoder
checks joint names, parent indices, order and rest transforms against the
imported skeleton. GAB1 includes the layout and clip data. Event tracks remain
separate assets. The destination must be new.


## Validate a skeleton LOD

Run the quality gate against a skinned primitive and a source animation.

```text
cargo run --locked -p gv-assets --bin gv-cook -- --lod-check character.glb 0 0 0 0 32 17 0.02
```

Arguments after the model are mesh index, primitive index, skin index,
source animation index, joint budget, sample count and maximum position error.
The budget includes ancestors. Samples are evenly spaced across the clip,
including both endpoints. Error is measured in the mesh's bind-space units.

The command writes a JSON report to standard output. Exit code 0 indicates
the sampled maximum error met the tolerance, 1 indicates a quality failure,
and 2 indicates invalid arguments or an import failure. The report includes
maximum and RMS position error and the worst sampled time. Sampling can miss
errors between samples, so increase the sample count for rapidly moving clips.

An optional final argument retains specific source joint indices and their
ancestors. Supply comma-separated indices such as `1,4,7`. The command
rejects a budget too small to retain them. The JSON report includes the
selected joint indices.

## Validate dependency manifests

```sh
cargo run --locked -p gv-assets --bin gv-cook -- --dependency-check manifest.json
```

The command validates every component and prints the dependency-first asset ID
order as JSON. Missing IDs and cycles produce exit code 1. Invalid command
arguments produce exit code 2. Manifest input is limited to 16 MiB.

## Streaming cancellation

Async pack requests check cancellation between 64 KiB reads, decoded output
chunks and checksum chunks. An in-progress filesystem read can still finish
before cancellation is observed. Poll the completion to release its capacity
slot.
