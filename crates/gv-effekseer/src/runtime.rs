use glam::Vec3;
use gv_effekseer_sys::*;
use std::{ffi::c_void, ptr::NonNull};

pub struct Effects(NonNull<c_void>);

#[derive(Clone, Copy)]
pub struct Instance(i32);

impl Effects {
    pub fn new() -> Option<Self> {
        // SAFETY: native constructor returns unique ownership or null.
        NonNull::new(unsafe { gv_fx_create() }).map(Self)
    }

    /// Load a trusted, cooked Effekseer asset. The runtime copies the effect during creation.
    pub fn load(&mut self, data: &[u8]) -> bool {
        if data.len() < 16 || data.len() > i32::MAX as usize || !matches!(&data[..4], b"EFKE" | b"SKFE") {
            return false;
        }
        // SAFETY: the input slice stays live during the synchronous parse and length fits int.
        unsafe { gv_fx_load(self.0.as_ptr(), data.as_ptr(), data.len() as i32) != 0 }
    }

    pub fn play(&mut self, p: Vec3) -> Option<Instance> {
        if !p.is_finite() {
            return None;
        }
        // SAFETY: exclusive live manager, scalar arguments only.
        let h = unsafe { gv_fx_play(self.0.as_ptr(), p.x, p.y, p.z) };
        (h >= 0).then_some(Instance(h))
    }

    pub fn move_to(&mut self, h: Instance, p: Vec3) -> bool {
        // SAFETY: the manager checks instance existence before use.
        p.is_finite() && unsafe { gv_fx_move(self.0.as_ptr(), h.0, p.x, p.y, p.z) != 0 }
    }

    pub fn parameter(&mut self, h: Instance, index: u8, value: f32) -> bool {
        // SAFETY: the shim validates both instance and parameter index.
        value.is_finite() && unsafe { gv_fx_param(self.0.as_ptr(), h.0, index.into(), value) != 0 }
    }

    pub fn stop(&mut self, h: Instance) -> bool {
        // SAFETY: manager owns instances and validates the handle.
        unsafe { gv_fx_stop(self.0.as_ptr(), h.0) != 0 }
    }

    /// Returns packed world xyz, scale and normalized RGBA for sprite instances.
    pub fn sprites<'a>(&mut self, seconds: f32, out: &'a mut [[f32; 8]]) -> Option<&'a [[f32; 8]]> {
        if !(0.0..=1.).contains(&seconds) {
            return None;
        }
        // SAFETY: the shim writes at most capacity records of eight floats, no retained pointers.
        let n =
            unsafe { gv_fx_draw(self.0.as_ptr(), seconds * 60., out.as_mut_ptr().cast(), out.len().min(4096) as i32) };
        out.get(..usize::try_from(n).ok()?)
    }
}
impl Drop for Effects {
    fn drop(&mut self) {
        // SAFETY: this is the sole owner of the manager.
        unsafe { gv_fx_destroy(self.0.as_ptr()) }
    }
}

#[test]
fn sprite_runtime() {
    let root = std::env::var_os("EFFEKSEER_SOURCE_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "../../third_party/Effekseer".into());
    let asset = std::fs::read(root.join("Examples/Resources/CullingSprite.efkefc")).unwrap();
    let mut fx = Effects::new().unwrap();
    assert!(fx.play(Vec3::ZERO).is_none());
    assert!(fx.load(&asset));
    let h = fx.play(Vec3::ZERO).unwrap();
    assert!(fx.move_to(h, Vec3::X));
    assert!(fx.parameter(h, 0, 1.));
    assert!(!fx.parameter(h, 4, 1.));
    let mut batch = [[0.; 8]; 128];
    assert!((0..30).any(|_| !fx.sprites(1. / 60., &mut batch).unwrap().is_empty()));
    assert!(fx.stop(h));
}
