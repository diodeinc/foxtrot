pub mod colored_mesh;
pub mod curve;
pub mod mesh;
pub mod stats;
pub mod surface;
pub mod timing;
pub mod triangulate;

#[derive(Default)]
pub(crate) struct FastHasher(u64);
impl std::hash::Hasher for FastHasher {
    fn write(&mut self, bytes: &[u8]) {
        for w in bytes.chunks(8) {
            let mut pad = [0; 8];
            pad[..w.len()].copy_from_slice(w);
            self.write_u64(u64::from_le_bytes(pad));
        }
    }
    fn write_u64(&mut self, word: u64) { self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95); }
    fn write_usize(&mut self, word: usize) { self.write_u64(word as u64); }
    fn finish(&self) -> u64 { self.0 }
}
pub(crate) type FastMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<FastHasher>>;
pub(crate) type FastSet<K> = std::collections::HashSet<K, std::hash::BuildHasherDefault<FastHasher>>;

#[derive(thiserror::Error, Debug, Eq, PartialEq)]
pub enum Error {
    #[error("Could not lower point to 2D for triangulation")]
    CouldNotLower,
    #[error("Invalid geometry: {0}")]
    InvalidGeometry(&'static str),
    #[error("Surface refinement exceeded the per-face work limit")]
    RefinementLimit,
    #[error("Invalid STEP entity: {0}")]
    InvalidStepEntity(&'static str),
    #[error("Missing STEP field: {0}")]
    MissingStepField(&'static str),
    #[error("Could not invert transform: {0}")]
    SingularTransform(&'static str),
    #[error("Numeric conversion failed: {0}")]
    NumericConversion(&'static str),
    #[error("Triangulation panicked")]
    TriangulationPanic,
    #[error("{0}")]
    Cdt(#[from] cdt::Error),
    #[error("Could not convert into a Surface")]
    UnknownSurfaceType,
    #[error("Could not convert into a Curve")]
    UnknownCurveType,
    #[error("Closed NURBS and b-spline surfaces are not implemented")]
    ClosedSurface,
    #[error("Self-intersecting NURBS and b-spline surfaces are not implemented")]
    SelfIntersectingSurface,
    #[error("Closed NURBS and b-spline curves are not implemented")]
    ClosedCurve,
    #[error("Self-intersecting NURBS and b-spline curves are not implemented")]
    SelfIntersectingCurve,
}
