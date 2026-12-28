#![cfg(feature = "native")]
// Keep this list in sync with native/jolt_shim.h. The safe owner lives in gv-jolt.
use std::ffi::{c_int, c_uint, c_void};

unsafe extern "C" {
    pub fn gv_world() -> *mut c_void;
    pub fn gv_world_capacity(capacity: c_uint) -> *mut c_void;
    pub fn gv_body_count(world: *mut c_void) -> c_uint;
    pub fn gv_body_capacity(world: *mut c_void) -> c_uint;
    pub fn gv_drop(world: *mut c_void);
    pub fn gv_remove(world: *mut c_void, handle: c_int) -> c_int;
    pub fn gv_box(world: *mut c_void, center: *const f32, half_size: *const f32, dynamic: c_int) -> c_int;
    pub fn gv_box_rot(
        world: *mut c_void,
        center: *const f32,
        half_size: *const f32,
        rotation: *const f32,
        dynamic: c_int,
    ) -> c_int;
    pub fn gv_kinematic_box(
        world: *mut c_void,
        center: *const f32,
        half_size: *const f32,
        rotation: *const f32,
    ) -> c_int;
    pub fn gv_move_kinematic(
        world: *mut c_void,
        handle: c_int,
        center: *const f32,
        rotation: *const f32,
        dt: f32,
    ) -> c_int;
    pub fn gv_rotation(world: *mut c_void, index: c_int, rotation: *mut f32) -> c_int;
    pub fn gv_static_mesh(
        world: *mut c_void,
        center: *const f32,
        rotation: *const f32,
        vertices: *const f32,
        vertex_count: c_uint,
        indices: *const c_uint,
        index_count: c_uint,
    ) -> c_int;
    pub fn gv_cook_mesh(
        vertices: *const f32,
        vertex_count: c_uint,
        indices: *const c_uint,
        index_count: c_uint,
    ) -> *mut c_void;
    pub fn gv_drop_mesh(mesh: *mut c_void);
    pub fn gv_add_cooked_mesh(
        world: *mut c_void,
        center: *const f32,
        rotation: *const f32,
        mesh: *const c_void,
    ) -> c_int;
    pub fn gv_position(world: *mut c_void, index: c_int, position: *mut f32) -> c_int;
    pub fn gv_velocities(world: *mut c_void, handle: c_int, linear: *mut f32, angular: *mut f32) -> c_int;
    pub fn gv_force_torque(world: *mut c_void, handle: c_int, force: *const f32, torque: *const f32) -> c_int;
    pub fn gv_set_velocity(world: *mut c_void, handle: c_int, velocity: *const f32) -> c_int;
    pub fn gv_step(world: *mut c_void, dt: f32) -> c_int;
    pub fn gv_save(world: *mut c_void) -> c_int;
    pub fn gv_restore(world: *mut c_void) -> c_int;
    pub fn gv_ray(world: *mut c_void, origin: *const f32, delta: *const f32, fraction: *mut f32) -> c_int;
    pub fn gv_sweep_capsule(
        world: *mut c_void,
        origin: *const f32,
        delta: *const f32,
        radius: f32,
        half_height: f32,
        ignored_handle: c_int,
        ignored_second: c_int,
        fraction: *mut f32,
        normal: *mut f32,
    ) -> c_int;
    pub fn gv_overlap_capsule(
        world: *mut c_void,
        origin: *const f32,
        radius: f32,
        half_height: f32,
        ignored_handle: c_int,
        depth: *mut f32,
        normal: *mut f32,
    ) -> c_int;
}
