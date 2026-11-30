use nalgebra_glm::{dot, DVec3, DVec4};
use smallvec::SmallVec;

use crate::{rational_diff, sq_norm_diff, KnotVector};

#[inline]
pub(crate) fn cartesian(p: DVec4) -> DVec3 { p.xyz() / p.w }

/// Restrict one polynomial knot span `[knots[span], knots[span+1]]` to `[a, b]` as Bezier controls.
pub(crate) fn bezier_controls(knots: &KnotVector, controls: &[DVec4], span: usize, a: f64, b: f64) -> SmallVec<[DVec4; 8]> {
    let p = knots.degree();
    let (mut out, mut d) = (SmallVec::with_capacity(p + 1), SmallVec::<[DVec4; 8]>::with_capacity(p + 1));
    for i in 0..=p {
        d.clear();
        d.extend_from_slice(&controls[span - p..=span]);
        for r in 1..=p {
            let t = if r <= p - i { a } else { b };
            for j in (r..=p).rev() {
                let lo = knots[span - p + j];
                let alpha = (t - lo) / (knots[span + j - r + 1] - lo);
                d[j] = d[j - 1] * (1.0 - alpha) + d[j] * alpha;
            }
        }
        out.push(d[p]);
    }
    out
}

pub(crate) fn split_bezier(controls: &[DVec4]) -> [SmallVec<[DVec4; 8]>; 2] {
    let mut d: SmallVec<[DVec4; 8]> = controls.into();
    let (mut left, mut right) = (SmallVec::with_capacity(d.len()), SmallVec::with_capacity(d.len()));
    left.push(d[0]);
    right.push(*d.last().unwrap());
    for n in (1..d.len()).rev() {
        for i in 0..n { d[i] = (d[i] + d[i + 1]) * 0.5; }
        left.push(d[0]);
        right.push(d[n - 1]);
    }
    right.reverse();
    [left, right]
}

pub(crate) fn chord_bounds(controls: &[DVec4], tolerance: f64) -> bool {
    let a = cartesian(controls[0]);
    let edge = cartesian(*controls.last().unwrap()) - a;
    let (len2, tol2) = (edge.norm_squared(), tolerance * tolerance);
    controls.iter().all(|&c| {
        let p = cartesian(c) - a;
        let t = if len2 == 0.0 { 0.0 } else { (p.dot(&edge) / len2).clamp(0.0, 1.0) };
        (p - edge * t).norm_squared() <= tol2
    })
}

pub(crate) fn flat_runs(n: usize, parts: usize, flat: impl Fn(usize, usize) -> bool) -> Vec<(usize, usize)> {
    let mut stack: Vec<_> = (0..parts).rev().map(|k| (k * n / parts, (k + 1) * n / parts)).collect();
    let mut out = Vec::new();
    while let Some((lo, hi)) = stack.pop() {
        if hi - lo > 1 && !flat(lo, hi) {
            let mid = (lo + hi) / 2;
            stack.push((mid, hi));
            stack.push((lo, mid));
        } else {
            out.push((lo, hi));
        }
    }
    out
}

/// Rational or non-rational (`w = 1`) 3D B-spline curve.
#[derive(Debug, Clone)]
pub struct NurbsCurve {
    pub open: bool,
    pub knots: KnotVector,
    controls: Vec<DVec4>,
}

impl NurbsCurve {
    pub fn new(open: bool, knots: KnotVector, controls: Vec<DVec4>) -> Self { Self { open, knots, controls } }

    pub fn from_points(open: bool, knots: KnotVector, points: Vec<DVec3>) -> Self {
        Self::new(open, knots, points.into_iter().map(|p| DVec4::new(p.x, p.y, p.z, 1.0)).collect())
    }

    pub fn min_u(&self) -> f64 { self.knots.min_t() }
    pub fn max_u(&self) -> f64 { self.knots.max_t() }
    pub fn is_closed(&self) -> bool { !self.open }

    pub fn point(&self, u: f64) -> DVec3 {
        let p = self.knots.degree();
        let span = self.knots.find_span(u);
        let basis = self.knots.basis_funs_for_span(span, u);
        let anchor = basis.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let origin = self.controls[span - p + anchor];
        let sum = (0..=p).fold(DVec4::zeros(), |acc, i| acc + basis[i] * rational_diff(self.controls[span - p + i], origin));
        sum.xyz() / (sum.w + origin.w) + origin.xyz() / origin.w
    }

    fn derivs2_in_span(&self, u: f64, span: usize) -> [DVec3; 3] {
        let p = self.knots.degree();
        let du = 2.min(p);
        let nd = self.knots.basis_funs_derivs_for_span(span, u, du);
        let anchor = nd[..=p].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let origin = self.controls[span - p + anchor];
        let mut h = [DVec4::zeros(); 3];
        for k in 0..=du {
            for j in 0..=p { h[k] += nd[k * (p + 1) + j] * rational_diff(self.controls[span - p + j], origin); }
        }
        h[0].w += origin.w;
        let inv_w = 1.0 / h[0].w;
        let c0 = h[0].xyz() * inv_w;
        let c1 = (h[1].xyz() - h[1].w * c0) * inv_w;
        let c2 = (h[2].xyz() - 2.0 * h[1].w * c1 - h[2].w * c0) * inv_w;
        [c0 + origin.xyz() / origin.w, c1, c2]
    }

    pub fn u_from_point(&self, pt: DVec3) -> Option<f64> {
        let eps2 = 1e-18 * (pt.norm_squared() + 1.0);
        // Fast-path: CAD B-spline edges almost always start/end at min_u or max_u.
        let (lo, hi) = (self.min_u(), self.max_u());
        let (d_lo, d_hi) = ((self.point(lo) - pt).norm_squared(), (self.point(hi) - pt).norm_squared());
        if self.open {
            if d_lo <= eps2 && d_lo <= d_hi { return Some(lo); }
            if d_hi <= eps2 { return Some(hi); }
        } else if d_lo <= eps2 {
            return Some(lo);
        }
        let mut best = (f64::INFINITY, lo);
        for span in self.knots.active_spans() {
            let (a, b) = (self.knots[span], self.knots[span + 1]);
            for k in 0..6 {
                let u = a + (b - a) * (k as f64 / 5.0);
                let d2 = (self.point(u) - pt).norm_squared();
                if d2 < best.0 { best = (d2, u); }
            }
        }
        let best_u = best.1;
        let alias = (!self.open).then(|| if best_u == lo { Some(hi) } else if best_u == hi { Some(lo) } else { None }).flatten();
        std::iter::once(best_u).chain(alias)
            .filter_map(|seed| self.newton(pt, seed))
            .min_by(|&a, &b| (self.point(a) - pt).norm_squared().total_cmp(&(self.point(b) - pt).norm_squared()))
    }

    fn newton(&self, pt: DVec3, u0: f64) -> Option<f64> {
        const TOL: f64 = 64.0 * f64::EPSILON;
        let range = self.max_u() - self.min_u();
        let mut u = u0.clamp(self.min_u(), self.max_u());
        for _ in 0..64 {
            let (mut converged, mut accepted): (bool, Option<(f64, DVec3)>) = (true, None);
            for span in self.knots.spans_at(u) {
                let (lo, hi) = (self.knots[span], self.knots[span + 1]);
                let [pos, d1, d2] = self.derivs2_in_span(u, span);
                let (r, tan) = (pos - pt, d1 * range);
                let speed = tan.norm();
                let unit = if speed > 0.0 { tan / speed } else { DVec3::zeros() };
                let (grad, pscale) = (dot(&r, &unit), pos.abs() + pt.abs());
                if grad.abs() <= TOL * (speed + dot(&unit.abs(), &pscale)) || (u == lo && grad >= 0.0) || (u == hi && grad <= 0.0) {
                    continue;
                }
                let inv_s = range / speed;
                let hess = 1.0 + dot(&(d2 * inv_s), &r) * inv_s;
                let step = (-grad / speed / if hess.is_finite() && hess > 0.0 { hess } else { 1.0 }).clamp(-1.0, 1.0) * range;
                if (u + step).clamp(lo, hi) == u { continue; }
                converged = false;
                let mut alpha = 1.0;
                for _ in 0..24 {
                    let cand = (u + alpha * step).clamp(lo, hi);
                    let cand_r = self.point(cand) - pt;
                    let slope = grad * speed * ((cand - u) / range);
                    if slope < 0.0 && 0.5 * sq_norm_diff(cand_r, r) <= 1e-4 * slope + TOL * dot(&(cand_r.abs() + r.abs()), &pscale) {
                        if accepted.map_or(true, |(_, br)| sq_norm_diff(cand_r, br) < 0.0) { accepted = Some((cand, cand_r)); }
                        break;
                    }
                    alpha *= 0.5;
                }
            }
            if converged { return Some(u); }
            u = accepted?.0;
        }
        None
    }

    pub fn polyline_with_tolerance(&self, ranges: &[(f64, f64)], tolerance: f64) -> Option<Vec<DVec3>> {
        let p = self.knots.degree();
        let mut result = Vec::new();
        for &(start, end) in ranges {
            let mut controls = Vec::new();
            for span in self.knots.active_spans() {
                let (a, b) = (self.knots[span].max(start.min(end)), self.knots[span + 1].min(start.max(end)));
                if a < b {
                    for i in 0..p {
                        let at = |j| a + (b - a) * (j as f64 / p as f64);
                        controls.extend(bezier_controls(&self.knots, &self.controls, span, at(i), at(i + 1)));
                    }
                }
            }
            if start > end { controls.reverse(); }
            if controls.iter().any(|c| c.w <= 0.0) { return None; }
            let Some(&first) = controls.first() else { continue };
            if result.is_empty() { result.push(cartesian(first)); }
            let cells = |lo: usize, hi: usize| &controls[lo * (p + 1)..hi * (p + 1)];
            let n = controls.len() / (p + 1);
            for (lo, hi) in flat_runs(n, p, |lo, hi| chord_bounds(cells(lo, hi), tolerance)) {
                if hi - lo > 1 { result.push(cartesian(controls[hi * (p + 1) - 1])); continue; }
                let mut stack: Vec<SmallVec<[DVec4; 8]>> = vec![cells(lo, hi).into()];
                while let Some(piece) = stack.pop() {
                    if chord_bounds(&piece, tolerance) {
                        result.push(cartesian(*piece.last().unwrap()));
                    } else {
                        let [left, right] = split_bezier(&piece);
                        stack.push(right);
                        stack.push(left);
                    }
                }
            }
        }
        Some(result)
    }
}
