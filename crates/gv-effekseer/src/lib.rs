#[derive(Debug, Clone)]
pub struct ParticleEffect {
    pub asset: std::path::PathBuf,
    pub position: glam::Vec3,
    pub parameters: [f32; 4],
}

#[cfg(feature = "native")]
mod runtime;
#[cfg(feature = "native")]
pub use runtime::*;
