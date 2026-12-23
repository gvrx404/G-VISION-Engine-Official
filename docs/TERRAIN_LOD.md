# Terrain LOD

`gv_terrain::quadtree::select` chooses a complete set of terrain leaves
using projected geometric error. Adjacent edges are balanced to a maximum
level difference of one. Selection returns None when the leaf budget is
exceeded. The error estimate uses a configurable root error ratio and
axis-aligned height bounds.

`tile_mesh` samples world-space heights and emits local-origin vertices,
triangles and downward edge skirts. Shared borders use the same world
coordinates when neighboring tiles have equal resolution.

The balancing pass uses a leaf hash index and batches required splits.
Height sampling, streaming and collision activation are owned by callers.
## Persistent deformation

gv_terrain::deformation::HeightEdits stores sparse world-grid deltas.
Brush transactions support reverse-order undo and identify all affected
regions, including shared border samples. Apply edits to freshly loaded base
regions. The versioned binary format is deterministic and decoding accepts a
maximum sample count. Persistence storage and dirty-region rebuilds remain
caller responsibilities.

## Paths and instance placement

spline::ribbon samples cubic paths by approximate arc length and conforms
the corridor edges to terrain height. scatter::scatter generates stable
world-grid instances with slope, mask and spacing checks across chunk edges.
River simulation and instance rendering remain caller responsibilities.
