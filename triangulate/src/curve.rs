use glm::{DMat4, DVec3, DVec4};
use nalgebra_glm as glm;

use crate::{surface::Surface, Error};
use nurbs::NurbsCurve;

fn simplify_polyline(points: &mut Vec<DVec3>) {
    let between = |a: DVec3, b: DVec3, c: DVec3| {
        if (0..3).any(|i| b[i] < a[i].min(c[i]) || b[i] > a[i].max(c[i])) { return false; }
        if [a, b, c].iter().flat_map(|p| p.iter()).any(|&v| !v.is_finite() || (v != 0.0 && (v.abs() < 2.0_f64.powi(-142) || v.abs() > 2.0_f64.powi(201)))) {
            return false;
        }
        (0..3).all(|i| {
            let p = |q: DVec3| robust::Coord { x: q[i], y: q[(i + 1) % 3] };
            robust::orient2d(p(a), p(b), p(c)) == 0.0
        })
    };
    let mut kept = 0;
    for i in 0..points.len() {
        let p = points[i];
        while kept >= 2 && between(points[kept - 2], points[kept - 1], p) { kept -= 1; }
        points[kept] = p;
        kept += 1;
    }
    points.truncate(kept);
}

#[derive(Debug)]
pub enum Curve {
    Line { origin: DVec3, direction: DVec3 },
    Ellipse { eplane_from_world: DMat4, world_from_eplane: DMat4, closed: bool, dir: bool },
    OpenConic { plane_from_world: DMat4, world_from_plane: DMat4, hyperbola: bool },
    Spline { curve: NurbsCurve, dir: bool },
}

impl Curve {
    fn conic_frame(location: DVec3, axis: DVec3, ref_dir: DVec3, sx: f64, sy: f64) -> Result<(DMat4, DMat4), Error> {
        let w2p = Surface::make_affine_transform(axis, sx * ref_dir, sy * axis.cross(&ref_dir), location);
        Ok((w2p.try_inverse().ok_or(Error::SingularTransform("conic transform"))?, w2p))
    }

    pub fn new_ellipse(loc: DVec3, axis: DVec3, ref_dir: DVec3, r1: f64, r2: f64, closed: bool, dir: bool) -> Result<Self, Error> {
        let (eplane_from_world, world_from_eplane) = Self::conic_frame(loc, axis, ref_dir, r1, r2)?;
        Ok(Self::Ellipse { eplane_from_world, world_from_eplane, closed, dir })
    }

    pub fn new_circle(loc: DVec3, axis: DVec3, ref_dir: DVec3, r: f64, closed: bool, dir: bool) -> Result<Self, Error> {
        Self::new_ellipse(loc, axis, ref_dir, r, r, closed, dir)
    }

    pub fn new_hyperbola(loc: DVec3, axis: DVec3, ref_dir: DVec3, a: f64, b: f64) -> Result<Self, Error> {
        let (plane_from_world, world_from_plane) = Self::conic_frame(loc, axis, ref_dir, a, b)?;
        Ok(Self::OpenConic { plane_from_world, world_from_plane, hyperbola: true })
    }

    pub fn new_parabola(loc: DVec3, axis: DVec3, ref_dir: DVec3, focal: f64) -> Result<Self, Error> {
        if focal == 0.0 { return Err(Error::InvalidGeometry("parabola focal distance is zero")); }
        let (plane_from_world, world_from_plane) = Self::conic_frame(loc, axis, ref_dir, focal, 2.0 * focal)?;
        Ok(Self::OpenConic { plane_from_world, world_from_plane, hyperbola: false })
    }

    pub(crate) fn attach_endpoints(mut c: Vec<DVec3>, u: DVec3, v: DVec3) -> Vec<DVec3> {
        let displaced = |a: DVec3, b: DVec3| (a - b).norm() > 64.0 * f64::EPSILON * (a.norm() + b.norm());
        if displaced(c[0], u) { c.insert(0, u); } else { c[0] = u; }
        if displaced(*c.last().unwrap(), v) { c.push(v); } else { *c.last_mut().unwrap() = v; }
        simplify_polyline(&mut c);
        c
    }

    pub fn build(&self, u: DVec3, v: DVec3, is_loop: bool, tolerance: f64) -> Result<Vec<DVec3>, Error> {
        match self {
            Self::Line { .. } if is_loop => Ok(vec![u]),
            Self::Line { origin, direction } => {
                let d2 = direction.norm_squared();
                let proj = |p: DVec3| origin + direction * ((p - origin).dot(direction) / d2);
                Ok(Self::attach_endpoints(vec![proj(u), proj(v)], u, v))
            }
            Self::Spline { curve, dir } => {
                let t0 = curve.u_from_point(u).ok_or(Error::InvalidGeometry("curve start projection did not converge"))?;
                let t1 = if is_loop { t0 } else { curve.u_from_point(v).ok_or(Error::InvalidGeometry("curve end projection did not converge"))? };
                let reversed = if *dir { t1 < t0 } else { t1 > t0 };
                let wraps = is_loop || (reversed && (curve.is_closed() || (curve.point(curve.min_u()) - curve.point(curve.max_u())).norm() <= tolerance));
                let mut ranges = if wraps {
                    let (exit, entry) = if *dir { (curve.max_u(), curve.min_u()) } else { (curve.min_u(), curve.max_u()) };
                    vec![(t0, exit), (entry, t1)]
                } else { vec![(t0, t1)] };
                if wraps { ranges.retain(|&(a, b)| a != b); }
                let mut c = curve.polyline_with_tolerance(&ranges, tolerance).ok_or(Error::InvalidGeometry("nonpositive rational curve weight"))?;
                if c.is_empty() { c.push(u); }
                Ok(Self::attach_endpoints(c, u, v))
            }
            Self::OpenConic { plane_from_world, world_from_plane, hyperbola } => {
                let (a, b) = (plane_from_world * DVec4::new(u.x, u.y, u.z, 1.0), plane_from_world * DVec4::new(v.x, v.y, v.z, 1.0));
                if *hyperbola && (a.x < -1e-9 || b.x < -1e-9) { return Err(Error::InvalidGeometry("hyperbola endpoint is on negative branch")); }
                let (t0, t1) = if *hyperbola { (a.y.asinh(), b.y.asinh()) } else { (a.y, b.y) };
                if !t0.is_finite() || !t1.is_finite() { return Err(Error::InvalidGeometry("open conic parameter is not finite")); }
                let eval = |t: f64| (world_from_plane * if *hyperbola { DVec4::new(t.cosh(), t.sinh(), 0.0, 1.0) } else { DVec4::new(t * t, t, 0.0, 1.0) }).xyz();
                let d2 = |t: f64| (world_from_plane * if *hyperbola { DVec4::new(t.cosh(), t.sinh(), 0.0, 0.0) } else { DVec4::new(2.0, 0.0, 0.0, 0.0) }).xyz().norm();
                let mid = (t0 + t1) * 0.5;
                let (mut params, mut stack) = (vec![t0], vec![(mid, t1), (t0, mid)]);
                while let Some((ta, tb)) = stack.pop() {
                    let bound = d2(ta).max(d2(tb)) * (tb - ta).powi(2) / 8.0;
                    if !bound.is_finite() { return Err(Error::InvalidGeometry("nonfinite conic bound")); }
                    if bound > tolerance {
                        let m = (ta + tb) * 0.5;
                        if m == ta || m == tb { return Err(Error::InvalidGeometry("conic resolution exhausted")); }
                        stack.push((m, tb)); stack.push((ta, m));
                    } else { params.push(tb); }
                }
                let mut out: Vec<_> = params.into_iter().map(eval).collect();
                out[0] = u; *out.last_mut().unwrap() = v;
                Ok(out)
            }
            Self::Ellipse { eplane_from_world, world_from_eplane, closed, dir } => {
                let (ue, ve) = (eplane_from_world * DVec4::new(u.x, u.y, u.z, 1.0), eplane_from_world * DVec4::new(v.x, v.y, v.z, 1.0));
                let (u_ang, mut v_ang) = (ue.y.atan2(ue.x), ve.y.atan2(ve.x));
                const PI2: f64 = 2.0 * std::f64::consts::PI;
                if *closed { v_ang = if *dir { u_ang + PI2 } else { u_ang - PI2 }; }
                else if *dir && v_ang <= u_ang { v_ang += PI2; }
                else if !*dir && v_ang >= u_ang { v_ang -= PI2; }
                let radius = world_from_eplane.column(0).xyz().norm().max(world_from_eplane.column(1).xyz().norm());
                let count = (((u_ang - v_ang).abs() / crate::surface::chord_angle(radius, tolerance)).ceil() as usize + 1).max(3);
                let mut out = Vec::with_capacity(count);
                out.push(u);
                for i in 1..count - 1 {
                    let ang = u_ang + (v_ang - u_ang) * (i as f64 / (count - 1) as f64);
                    out.push((world_from_eplane * DVec4::new(ang.cos(), ang.sin(), 0.0, 1.0)).xyz());
                }
                out.push(v);
                Ok(out)
            }
        }
    }
}
