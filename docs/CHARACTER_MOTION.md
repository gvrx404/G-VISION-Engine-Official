# Capsule character motion

With `gv-jolt`'s native feature enabled, `CapsuleMotion::move_and_slide` sweeps an upright capsule through a supplied displacement in the local physics frame. It backs away from contacts by the configured skin distance and projects remaining motion onto hit planes for up to four iterations.

`ground_probe` sweeps downward and returns a contact when the normal meets the configured minimum Y component. The caller supplies gravity and can pass the character's own body to exclude it. Positions refer to capsule centers, and half-height measures half of the cylindrical section.

For horizontal movement, `move_with_step` can try an upward sweep, forward movement and a downward landing when a grounded character encounters an obstacle. It accepts the step when the landing is walkable and forward progress improves. The maximum step height is bounded to 2 meters. A blocked ceiling or missing landing preserves the ordinary slide result.

`recover_penetration` queries the deepest overlap and applies bounded corrections along contact normals. It uses at most eight iterations and a caller-supplied total correction budget. Check the returned `resolved` flag before accepting the position. The method does not guarantee recovery in confined spaces.

Capture a support pose with `platform_anchor` before stepping the physics world. After stepping, call `carry_with_platform` to apply the support's translation and rotation to the capsule center. The carry sweep excludes the support and the optional character body, and checks other obstacles. Capture a fresh anchor for the next step.

Rotating carry uses short swept chords with at most five degrees of rotation per chord. The estimated arc deviation is limited to half the skin distance. Each sweep inflates the capsule radius by that deviation to conservatively cover the arc. This can report nearby obstacles early. Requests requiring more than 128 chords return an error. On contact, carry stops after the current slide.

Create a moving box with `add_kinematic_box` and schedule its target using `move_kinematic` before stepping by the same timestep. The caller controls subsequent targets and handles detachment or blocked carry.

Jolt may allow a sweep to escape an initial overlap. Grounding from a movement contact is separate from the downward probe. Use the probe to check support while stationary.
