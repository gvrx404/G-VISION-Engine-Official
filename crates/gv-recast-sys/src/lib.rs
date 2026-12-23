#![cfg(feature = "native")]
use std::ffi::c_void;

unsafe extern "C" {
    /// # Safety
    /// Provide count packed finite triples and triangles valid triples of indices.
    /// Release the returned nonnull mesh once with gv_free.
    pub fn gv_bake(xyz: *const f32, count: i32, indices: *const i32, triangles: i32, radius: f32) -> *mut c_void;
    /// # Safety
    /// Mesh must be live and exclusive. Endpoints are finite triples and out holds capacity triples.
    /// Returns the point count, 0 for no route, -1 for insufficient capacity,
    /// or -3 for a query failure.
    pub fn gv_path(nav: *mut c_void, start: *const f32, goal: *const f32, out: *mut f32, capacity: i32) -> i32;
    /// # Safety
    /// Accepts only an owned result of gv_bake that is no longer in use.
    pub fn gv_free(nav: *mut c_void);
}
