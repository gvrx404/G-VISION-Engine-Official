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
python tools/assets/fetch_polyhaven.py --asset fir_tree_01 --resolution 1k
python tools/assets/fetch_polyhaven.py --asset grass_medium_01 --resolution 1k
python tools/assets/fetch_polyhaven.py --asset boulder_01 --resolution 1k
python tools/assets/fetch_polyhaven.py --asset island_tree_01 --resolution 4k
python tools/assets/fetch_polyhaven.py --asset namaqualand_cliff_02 --resolution 1k
```

The initial 4K grass-ground fetch downloaded six maps (AO, ARM, diffuse,
height, OpenGL normal and roughness) and verified every published checksum.
Texture requests choose one lossless format per map and the normal convention
from the manifest. Model requests choose glTF and keep its referenced binary
and texture sidecars in their expected relative paths. No source assets are
checked into Git.

## First renderer hookup

`gv-assets::material_texture::decode_material_texture` decodes bounded PNG/JPEG
images into the existing `MaterialTexture` shape. The headless
`island_benchmark` example uploads the 4K diffuse, OpenGL normal, ARM and AO
maps through `ForwardRenderer::upload_mesh_draws`, loads the 4K Kloofendal HDRI
into the existing sky panorama path with a 135° horizontal shift and 2.2×
saturation grade, enables the
renderer's temporal AA, and
accumulates eight static jitter samples before writing an actual WGPU-rendered
image. This resolves subpixel foliage coverage in the fixed benchmark capture.
The fixed camera looks diagonally across the elongated ridge toward the
right-hand ocean, with the real broadleaf anchored in the upper-left foreground
to keep the headland, shoreline edge and tree in the same frame.
Its current benchmark eye is (220, 160, 400) and target is (500, 50, -400),
using a 1.2-radian vertical field of view. This puts the horizon near the
upper two-fifths of the 1680 × 945 capture while keeping the near tree and the
coastline visible together.
It reuses the current island and analytic near-shore water surface through
`ForwardRenderer`'s specialized water pass. The animated mesh spans 5 km with a
512 × 512 grid; sampled terrain depths drive shoreline opacity and foam, with
water absorption and reduced-strength reflections enabled. The benchmark uses
sea level 0 to meet its raised outer terrain shelf; the character example keeps
its separate -3 sea level. A deep flat ocean
backdrop fills the horizon beyond the water mesh. Wave amplitudes account for
the benchmark's 12.5× world scale to keep the distant swell subdued. The three
analytic surface wavelengths are 5.4, 3.6 and 2.2 local units. The shader adds
three low-amplitude long swells around 35–57 m in world space, with slow
directional modulation so distant water retains broad structure without relying
on subpixel ripples. Screen-space and sky reflections use 0.30 strength to keep
grazing water from washing out toward the sky color. The water samples the same
sky panorama for distance haze over roughly 450–1,400 m, softening the color
transition at the visible horizon while retaining the near-shore tint. The
capture still shows stylized wave detail and foliage
speckling, so both need further work.

```powershell
python tools/assets/fetch_polyhaven.py --asset grass_ground --resolution 4k
python tools/assets/fetch_polyhaven.py --asset kloofendal_48d_partly_cloudy_puresky --resolution 4k
python tools/assets/fetch_polyhaven.py --asset island_tree_02 --resolution 4k
python tools/assets/optimize_gltf_mesh.py assets/source/polyhaven/trees/fir_tree_01/fir_tree_01_1k.gltf assets/source/polyhaven/trees/fir_tree_01/fir_tree_01_lod_ultra.gltf --mesh 0 --triangles-per-primitive 5000 --leaf-triangles-per-primitive 160000 --branch-triangles-per-primitive 8000 --keep-jpeg-color
python tools/assets/optimize_gltf_mesh.py assets/source/polyhaven/trees/pine_tree_01/pine_tree_01_1k.gltf assets/source/polyhaven/trees/pine_tree_01/pine_tree_01_lod_impostor_source.gltf --mesh 0 --triangles-per-primitive 5000 --leaf-triangles-per-primitive 250000 --branch-triangles-per-primitive 8000 --keep-jpeg-color
python tools/assets/optimize_gltf_mesh.py assets/source/polyhaven/trees/pine_tree_01/pine_tree_01_1k.gltf assets/source/polyhaven/trees/pine_tree_01/pine_tree_01_lod_dense.gltf --mesh 0 --triangles-per-primitive 1000 --leaf-triangles-per-primitive 5000 --branch-triangles-per-primitive 1000 --keep-jpeg-color
python tools/assets/optimize_gltf_mesh.py assets/source/polyhaven/trees/island_tree_02/island_tree_02_1k.gltf assets/source/polyhaven/trees/island_tree_02/island_tree_02_lod_hero.gltf --mesh 0 --triangles-per-primitive 10000 --leaf-triangles-per-primitive 400000 --branch-triangles-per-primitive 40000 --keep-jpeg-color
python tools/assets/optimize_gltf_mesh.py assets/source/polyhaven/trees/island_tree_01/island_tree_01_1k.gltf assets/source/polyhaven/trees/island_tree_01/island_tree_01_lod_hero.gltf --mesh 0 --triangles-per-primitive 10000 --leaf-triangles-per-primitive 400000 --branch-triangles-per-primitive 40000 --keep-jpeg-color
python tools/assets/optimize_gltf_mesh.py assets/source/polyhaven/grass/grass_medium_01/grass_medium_01_1k.gltf assets/source/polyhaven/grass/grass_medium_01/grass_medium_01_lod0.gltf --mesh 0 --triangles-per-primitive 833 --leaf-triangles-per-primitive 833 --branch-triangles-per-primitive 833
python tools/assets/optimize_gltf_mesh.py assets/source/polyhaven/grass/grass_medium_01/grass_medium_01_1k.gltf assets/source/polyhaven/grass/grass_medium_01/grass_medium_01_lod_far.gltf --mesh 0 --triangles-per-primitive 256 --leaf-triangles-per-primitive 256 --branch-triangles-per-primitive 256
cargo run --locked --release -p gv-render-wgpu --features voxel-surfaces --example island_benchmark
```

The local capture runs on an NVIDIA GeForce RTX 3050 at 1680 × 945, matching
the supplied reference resolution, and contains
6,561 reference terrain vertices and 12,800 reference terrain triangles. A
separate voxel LOD probe uses the existing `gv-voxel` selector, stitched
isosurface extraction and `VoxelBatch`; for this 80 m test shape it emits
5,224 triangles across four chunks (about 59% fewer triangles). The probe is
diagnostic only: its coarse output is not used in the captured frame, and this
count does not establish equal visual detail or a frame-time improvement.
Keep the heightfield path for this prototype unless a measured camera route
shows the voxel representation is a better fit. The renderer now scales the
prototype to a 1 km terrain footprint. The capture uses a fixed near-shore
view with a 1.2-radian vertical field of view. The forest mixes real Poly Haven
`fir_tree_01` and `pine_tree_01` models through the existing instanced foliage
path. The seeded scatter tries 10,000 placements and filters them against the
land mask and terrain slope. The 80 closest visible fir instances use the
177,968-triangle Poly Haven cook. The 128 closest visible pines use full
267,657-triangle geometry. The next 256 use an 8,000-triangle Poly Haven
mid-distance cook; remaining visible pines use two-triangle billboards baked
from the `pine_tree_01` cook at 256×768 in eight yaw views. Pine instances
outside the fixed camera frustum are omitted from the capture. Each billboard
selects a view from its authored rotation relative to the fixed benchmark
camera and faces that camera. This
model-derived impostor removed the worst subpixel leaf speckling from the far
canopy. The cook's twig material has no glTF alpha mode and uses a JPEG color
map; its separate Poly Haven twig-alpha map is merged and cut out before both
full-mesh rendering and impostor baking. The pine mesh is shifted by its
measured source-base offset before near- and mid-tree instancing and impostor
baking, so all three LODs meet the terrain.
Twig textures use
alpha cutout with linear 16× anisotropic filtering. The 18–20 m source trees
use 2.0–2.5 scale, and scatter
filters sample the rendered heightfield and its local slope. The fir's separate
`fir_tree_01_twig_alpha_1k.png` map is
merged into the twig material before alpha cutout, because the source diffuse
PNG has no alpha channel. Transparent texels receive alpha cutout even when the
source glTF leaves `alphaMode` implicit; alpha-textured sections also receive
the foliage vertex-color treatment. The hero tree applies a 0.08 leaf cutoff,
matching its model-derived impostor instead of discarding partially covered
leaf texels at a stricter threshold. Its source mesh has 4,176,819
triangles; the checked local LOD recipe reduces it to about 178,000 triangles per
tree, using denser spatially sampled leaf components while retaining the
source JPEG diffuse maps to fit the importer's 32 MiB asset budget. The foliage
cook selects complete twig components round-robin across a 4×4×4 spatial grid
to keep canopy coverage distributed. A real `island_tree_01` model is placed in
the camera's left foreground at 100× scene scale, using its 449,984-triangle
hero cook with 4k bark, leaf, branch diffuse, normal, ARM and leaf-alpha maps.
Its wood albedo is warmed and darkened to keep bark readable under the
benchmark lighting, beside 1,590 scattered `island_tree_02` broadleaf instances
scaled 4.5–6.0.
The 64 nearest visible broadleaf instances use the 89,984-triangle near cook;
the next 192 use the 7,500-triangle Poly Haven far cook as an intermediate
mesh LOD. The other 502 visible broadleaf instances use two-triangle billboards
baked from the near cook at 256×768 in eight yaw views, with leaf alpha cutout
preserved. Each billboard chooses a source view from its authored rotation
relative to the fixed camera. Broadleaf instances outside the fixed camera
frustum are omitted from the capture. This keeps more real leaf geometry in
the midground while bounding the cost of the nearest trees. The grass scatter excludes the beach
ring and includes 27,712 instances of real `grass_medium_01`, scaled to roughly
0.6–1.0 m from its 14 cm source mesh. The nearest 3,000 instances keep the
833-triangle cook. The next 5,000 use the 256-triangle cook as a mid-distance
mesh LOD. The remaining 19,712 render as two-triangle billboards baked from
that same spatially sampled cook in eight yaw views. This keeps the real clump
silhouette while removing distant subpixel geometry. The mid-distance meshes
fade from 160 to 320 m around the fixed benchmark camera to soften their
transition into the billboard tier. The separate
Poly Haven alpha map is merged into the decoded diffuse texture before baking
and upload.
Distance fog uses an exponential-squared density of 0.0000003 to soften distant
foliage and add mid-range atmospheric perspective.
The 1 km heightfield uses a
513×513 grid (263,169 base vertices) plus section vertices for per-face
material UVs (286,191 heightfield vertices and 411,784 triangles in the
current capture), a flattened radial base,
an offset, broadened multi-peak ridge over a 0.12-weighted radial base, a
10-unit coastal ramp from radius 24 to 34, and a
6-unit Poly Haven sand ring beginning at radius 34. The ramp raises the outer
shelf to about 0.6 units above the benchmark's zero sea level. Coast terrain
detail fades across radii 28–36 to keep the exposed sand less broken up. The
inland multi-scale noise has more amplitude to break up the smooth ridge. The
coast-sand albedo is lightened and warmed with RGB multipliers of 1.25, 1.10
and 0.86. Shoreline opacity and foam fade over
10 world units with foam capped at 45%; this spans the roughly 9.8 m water-grid
spacing and produces a continuous visible surf band at the coast.
Terrain also uses domain-warped multi-scale value noise and slope
masks that route faces steeper than the 0.40 slope threshold to Poly Haven
rock, mid slopes to forest ground, and gentle ground to grass. The green-biased
grass vertex tint adds saturation to the Poly Haven albedo. The current capture
contains 144,894 rock-slope triangles and 18,124 cliff triangles. Cliff faces
use per-triangle vertical UVs at an 8 m
repeat to keep the rock material from stretching or forming large visible
texture diamonds. PBR ground maps, ocean, and the Kloofendal 48d HDR panorama
are enabled with ambient intensity 3.2. The outer terrain ring uses
the separate Poly Haven coast-sand PBR maps. Ten real Poly Haven
`namaqualand_cliff_02` models (194,080 triangles each, 3.4–5.4× source scale)
break up the visible outer coast arc with varied spacing and size. The shore
and lower hillside scatter 320 candidates
plus up to six camera-side placements of the real Poly Haven `boulder_01` 1k
mesh. The camera-frustum pass keeps the visible rocks at the full 66,122
triangles each and 9–16 m scale. It remains an early
blockout: shoreline, tree shapes and sky
composition remain far from the reference. No visual-equivalence or frame-time
claim is made. The generated PNG and raw Poly Haven files stay under ignored
`target/` and `assets/source/` directories.

The capture now uses real Poly Haven trees, grass, and rocks, but their
silhouettes and material balance still need tuning against the reference. This is not yet a completed island scene. Existing engine pieces include deterministic terrain scatter and
streaming, GPU-instanced vegetation with wind, water surfaces, atmosphere
reference code and a small procedural island example. A 4 km island renderer,
game-ready vegetation LODs, full PBR terrain material hookup, matching coastal
lighting, interactive benchmark controls and a captured engine-rendered
comparison are still unfinished. The next implementation step is to cook the
selected glTF and PBR sources through the existing asset pipeline and connect a
small coastal test area to the renderer before scaling up terrain and
vegetation.
