# G-VISION Island Benchmark

The attached coastal image is the long-term visual target. It is not used as
runtime scene content. The first asset-acquisition increment records the 40
requested Poly Haven IDs in [`assets/manifests/polyhaven_assets.json`](../assets/manifests/polyhaven_assets.json).
The manifest was checked against Poly Haven's live catalog on 2026-12-29;
all IDs and expected asset types were present.

## Poly Haven source assets

The fetcher uses only Python's standard library, sends the required distinct
G-VISION User-Agent, obtains URLs from the API, retries failed transfers,
resumes partial files where the server supports byte ranges, and checks API
file size and MD5 before moving each file into the local source cache. Files
are stored below `assets/source/polyhaven/<group>/<asset-id>/` and are ignored
by Git. The report is written under `target/polyhaven-import-report.json`.
The raw assets are CC0 1.0. Credit Poly Haven in any user-facing benchmark or
asset browser that relies on its live API.

```powershell
python tools/assets/fetch_polyhaven.py --validate-only
python tools/assets/fetch_polyhaven.py --asset grass_ground --resolution 4k
python tools/assets/fetch_polyhaven.py --asset pine_tree_01 --resolution 2k
```

The initial 4K grass-ground fetch downloaded six maps (AO, ARM, diffuse,
height, OpenGL normal and roughness) and verified every published checksum.
Texture requests choose one lossless format per map and the normal convention
from the manifest. Model requests choose glTF and keep its referenced binary
and texture sidecars in their expected relative paths. No source assets are
checked into Git.

This is source acquisition, not yet G-VISION import or a completed island
scene. Existing engine pieces include deterministic terrain scatter and
streaming, GPU-instanced vegetation with wind, water surfaces, atmosphere
reference code and a small procedural island example. A 4 km island renderer,
game-ready vegetation LODs, full PBR terrain material hookup, matching coastal
lighting, interactive benchmark controls and a captured engine-rendered
comparison are still unfinished. The next implementation step is to cook the
selected glTF and PBR sources through the existing asset pipeline and connect a
small coastal test area to the renderer before scaling up terrain and
vegetation.
