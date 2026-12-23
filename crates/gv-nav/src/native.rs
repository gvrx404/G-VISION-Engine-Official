use gv_recast_sys::{gv_bake, gv_free, gv_path};
use std::{ffi::c_void, ptr::NonNull};

/// One bounded tile. Query scratch space is exclusive to this handle.
pub struct NavMesh(NonNull<c_void>);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathError {
    InvalidInput,
    NoRoute,
    CapacityExceeded,
    QueryFailed,
}

// SAFETY: GvNav owns its Detour mesh and query exclusively. The shim uses
// per-instance state and the default thread-safe allocator, with no thread
// affinity. Queries require &mut self and the handle is not Sync.
unsafe impl Send for NavMesh {}

fn valid(p: &[f32; 3]) -> bool {
    p.iter().all(|v| v.abs() <= 100_000.)
}

impl NavMesh {
    /// Query a route ready for use with `PathCursor`.
    pub fn waypoint_path(&mut self, start: glam::Vec3, end: glam::Vec3) -> Result<crate::WaypointPath, PathError> {
        let mut scratch = [[0.; 3]; 256];
        let route = self.try_path(start.to_array(), end.to_array(), &mut scratch)?;
        let points = route.iter().copied().map(glam::Vec3::from_array).collect();
        crate::WaypointPath::new(points).ok_or(PathError::QueryFailed)
    }

    pub fn bake(vertices: &[[f32; 3]], triangles: &[[i32; 3]], radius: f32) -> Option<Self> {
        if !(3..=65535).contains(&vertices.len())
            || !(1..=131072).contains(&triangles.len())
            || !(0.0..=5.0).contains(&radius)
            || !vertices.iter().all(valid)
            || triangles.iter().flatten().any(|&i| i < 0 || i as usize >= vertices.len())
        {
            return None;
        }
        // SAFETY: packed arrays have no padding, lengths fit i32, indices were checked,
        // and the shim copies the baked mesh before either slice expires.
        let raw = unsafe {
            gv_bake(
                vertices.as_ptr().cast(),
                vertices.len() as i32,
                triangles.as_ptr().cast(),
                triangles.len() as i32,
                radius,
            )
        };
        NonNull::new(raw).map(Self)
    }

    pub fn path<'a>(&mut self, start: [f32; 3], end: [f32; 3], out: &'a mut [[f32; 3]]) -> Option<&'a [[f32; 3]]> {
        self.try_path(start, end, out).ok()
    }

    /// Query a complete route. The output buffer may be modified on error.
    pub fn try_path<'a>(
        &mut self,
        start: [f32; 3],
        end: [f32; 3],
        out: &'a mut [[f32; 3]],
    ) -> Result<&'a [[f32; 3]], PathError> {
        if !valid(&start) || !valid(&end) {
            return Err(PathError::InvalidInput);
        }
        if out.is_empty() {
            return Err(PathError::CapacityExceeded);
        }
        // SAFETY: the mutable borrow serializes queries. The shim writes at most
        // capacity packed triples and does not retain pointers after returning.
        let n = unsafe {
            gv_path(self.0.as_ptr(), start.as_ptr(), end.as_ptr(), out.as_mut_ptr().cast(), out.len().min(256) as i32)
        };
        match n {
            -1 => Err(PathError::CapacityExceeded),
            0 => Err(PathError::NoRoute),
            n if n < 0 => Err(PathError::QueryFailed),
            n => out.get(..n as usize).ok_or(PathError::QueryFailed),
        }
    }
}

impl Drop for NavMesh {
    fn drop(&mut self) {
        // SAFETY: only bake constructs this non-cloneable owner and queries borrow it.
        unsafe { gv_free(self.0.as_ptr()) }
    }
}

#[test]
fn islands_have_no_partial_route() {
    let v = [
        [0., 0., 0.],
        [0., 0., 10.],
        [10., 0., 10.],
        [10., 0., 0.],
        [13., 0., 0.],
        [13., 0., 10.],
        [23., 0., 10.],
        [23., 0., 0.],
    ];
    assert!(NavMesh::bake(&v, &[[0, -1, 2]], 0.4).is_none());
    let mut nav = NavMesh::bake(&v, &[[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], 0.4).unwrap();
    let mut out = [[0.; 3]; 16];
    let route = nav.path([1., 0., 1.], [9., 0., 9.], &mut out).unwrap();
    assert_eq!(route.len(), 2);
    assert!((route[1][0] - 9.).abs() < 0.01);
    assert!(nav.path([1., 0., 1.], [16., 0., 6.], &mut out).is_none());
    assert!(nav.path([1., 0., 1.], [9., 0., 9.], &mut out[..1]).is_none());
    assert_eq!(nav.try_path([1., 0., 1.], [16., 0., 6.], &mut out), Err(PathError::NoRoute));
    assert_eq!(nav.try_path([1., 0., 1.], [9., 0., 9.], &mut out[..1]), Err(PathError::CapacityExceeded));
    assert_eq!(nav.try_path([f32::NAN, 0., 1.], [9., 0., 9.], &mut out), Err(PathError::InvalidInput));
    let path = nav.waypoint_path(glam::Vec3::new(1., 0., 1.), glam::Vec3::new(9., 0., 9.)).unwrap();
    let mut cursor = crate::PathCursor::default();
    let end = cursor.advance(glam::Vec3::new(1., 0., 1.), &path, 100., 1.);
    assert!(cursor.is_complete(&path));
    assert!((end.x - 9.).abs() < 0.01);
    assert!(matches!(nav.waypoint_path(glam::Vec3::NAN, glam::Vec3::ZERO), Err(PathError::InvalidInput)));
}
