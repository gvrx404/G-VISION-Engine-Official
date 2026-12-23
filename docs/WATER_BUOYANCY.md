# Water buoyancy

The physics module estimates displacement with body-local spherical pontoons.
For each sphere it calculates the submerged volume and centroid against a local
horizontal water plane. Density and gravity determine lift. Relative velocity
and the drag rate determine drag. Forces and torque are accumulated about the
body center of mass.

Use `gv_jolt::Physics::apply_buoyancy` once per dynamic body before each
simulation step. Supply a callback returning a `gv_physics::buoyancy::FluidSample`
for each XZ position. The callback can sample `WaterSurface::sample` and return
the resulting height with a water velocity in meters per second. Return None
outside water bodies. Use the same coordinate origin for the physics body and
the water callback.

With the `gv-jolt/terrain` feature, `Physics::apply_water_buoyancy` samples a
`WaterSurface` directly using the supplied world origin and time. The analytic
height derivative supplies an approximate vertical drag velocity. This derivative
is the moving surface elevation at fixed XZ, and does not describe full fluid flow.
For bounded lakes and rivers, register `WaterBody` rectangles in
`WaterBodies` and call `apply_water_bodies_buoyancy`. Bounds are half-open.
Overlapping bodies select the highest surface, with the smaller ID breaking ties.
The single-surface API remains unbounded. Use the callback API for other shapes.

Pontoons approximate the hull and should avoid overlap. The model assumes a
locally horizontal surface and linear drag. It does not model fluid flow,
slamming or waves acting across an individual pontoon. Jolt supplies gravity
and integrates the accumulated forces during the next step.
