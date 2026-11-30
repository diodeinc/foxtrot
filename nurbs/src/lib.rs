mod curve;
mod knot_vector;
mod surface;

use nalgebra_glm::{DVec3, DVec4};

pub use crate::curve::NurbsCurve;
pub use crate::knot_vector::{KnotVector, VecF};
pub use crate::surface::NurbsSurface;

/// Translate homogeneous controls by Cartesian anchor before accumulating the
/// quotient so constant coordinates contribute exactly zero to derivatives.
#[inline]
pub(crate) fn rational_diff(p: DVec4, origin: DVec4) -> DVec4 {
    if p.w == 1.0 && origin.w == 1.0 {
        return p - origin;
    }
    let xyz = p.xyz() - (origin.xyz() / origin.w) * p.w;
    DVec4::new(xyz.x, xyz.y, xyz.z, p.w - origin.w)
}

/// Factored `a.norm_squared() - b.norm_squared()` to preserve small steps.
#[inline]
pub(crate) fn sq_norm_diff(a: DVec3, b: DVec3) -> f64 {
    nalgebra_glm::dot(&(a - b), &(a + b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra_glm::DVec2;

    #[test]
    fn rational_quarter_circle_curve_and_surface() {
        let w = std::f64::consts::FRAC_1_SQRT_2;
        let kv = KnotVector::from_multiplicities(2, &[0.0, 1.0], &[3, 3]);
        let curve = NurbsCurve::new(
            true,
            kv.clone(),
            vec![
                DVec4::new(1.0, 0.0, 0.0, 1.0),
                DVec4::new(w, w, 0.0, w),
                DVec4::new(0.0, 1.0, 0.0, 1.0),
            ],
        );
        let mid = curve.point(0.5);
        assert!((mid.norm() - 1.0).abs() < 1e-12);
        let u = curve.u_from_point(DVec3::new(w, w, 0.0)).unwrap();
        assert!((u - 0.5).abs() < 1e-10);

        let vkv = KnotVector::from_multiplicities(1, &[0.0, 2.0], &[2, 2]);
        let surf = NurbsSurface::new(
            true,
            true,
            kv,
            vkv,
            vec![
                vec![DVec4::new(1.0, 0.0, 0.0, 1.0), DVec4::new(1.0, 0.0, 2.0, 1.0)],
                vec![DVec4::new(w, w, 0.0, w), DVec4::new(w, w, 2.0 * w, w)],
                vec![DVec4::new(0.0, 1.0, 0.0, 1.0), DVec4::new(0.0, 1.0, 2.0, 1.0)],
            ],
        );
        let uv = surf.uv_from_point(DVec3::new(w, w, 1.0)).unwrap();
        assert!((surf.point(uv) - DVec3::new(w, w, 1.0)).norm() < 1e-10);
        assert!((uv - DVec2::new(0.5, 1.0)).norm() < 1e-8);
    }

    #[test]
    fn bilinear_plane_detection() {
        let kv = KnotVector::from_multiplicities(1, &[0.0, 1.0], &[2, 2]);
        let surf = NurbsSurface::new(
            true,
            true,
            kv.clone(),
            kv,
            vec![
                vec![DVec4::new(0.0, 0.0, 5.0, 1.0), DVec4::new(0.0, 1.0, 5.0, 1.0)],
                vec![DVec4::new(1.0, 0.0, 5.0, 1.0), DVec4::new(1.0, 1.0, 5.0, 1.0)],
            ],
        );
        let n = surf.bilinear_plane_normal().unwrap();
        assert!(n.x == 0.0 && n.y == 0.0 && n.z > 0.0);
    }
}
