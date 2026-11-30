use nalgebra_glm::{dot, DVec2, DVec3, DVec4, TVec};
use smallvec::{smallvec, SmallVec};
use std::cmp::min;

use crate::curve::{bezier_controls, cartesian, chord_bounds, flat_runs};
use crate::{rational_diff, sq_norm_diff, KnotVector, VecF};

const PROJ_TOL: f64 = 64.0 * f64::EPSILON;

#[derive(Debug, Clone)]
struct Cell {
    spans: [usize; 2],
    bounds: [DVec3; 2],
    samples: std::ops::Range<usize>,
}

/// Rational or non-rational (`w = 1`) 3D B-spline surface with fast projection.
#[derive(Debug, Clone)]
pub struct NurbsSurface {
    pub u_open: bool,
    pub v_open: bool,
    pub u_knots: KnotVector,
    pub v_knots: KnotVector,
    nu: usize,
    nv: usize,
    is_rational: bool,
    controls: Vec<DVec4>,
    samples: Vec<(DVec2, DVec3)>,
    cells: Vec<Cell>,
    scale: DVec3,
}

#[inline] fn dist2(a: DVec3, b: DVec3) -> f64 { (a - b).norm_squared() }
#[inline] fn aabb_dist2(b: [DVec3; 2], p: DVec3) -> f64 { (b[0] - p).sup(&(p - b[1])).sup(&DVec3::zeros()).norm_squared() }

/// Minimize `g·q + 0.5 q^T H q` over `[lo, hi]`.
fn quad_step(g: DVec2, [a, b, d]: [f64; 3], lo: DVec2, hi: DVec2) -> DVec2 {
    let mut best = DVec2::zeros();
    let mut consider = |q: DVec2| {
        let sum = q + best;
        if dot(&(q - best), &(g + 0.5 * DVec2::new(a * sum.x + b * sum.y, b * sum.x + d * sum.y))) < 0.0 { best = q; }
    };
    for x in [lo.x, hi.x] {
        for y in [lo.y, hi.y] { consider(DVec2::new(x, y)); }
        if d > 0.0 { consider(DVec2::new(x, (-(g.y + b * x) / d).clamp(lo.y, hi.y))); }
    }
    for y in [lo.y, hi.y] { if a > 0.0 { consider(DVec2::new((-(g.x + b * y) / a).clamp(lo.x, hi.x), y)); } }
    if a > 0.0 { consider(DVec2::new((-g.x / a).clamp(lo.x, hi.x), 0.0)); }
    if d > 0.0 { consider(DVec2::new(0.0, (-g.y / d).clamp(lo.y, hi.y))); }
    let det = a.mul_add(d, -b * b);
    if a > 0.0 && det > 0.0 {
        let q = DVec2::new(b.mul_add(g.y, -d * g.x), b.mul_add(g.x, -a * g.y)) / det;
        if q.x >= lo.x && q.x <= hi.x && q.y >= lo.y && q.y <= hi.y { consider(q); }
    }
    best
}

impl NurbsSurface {
    pub fn new(u_open: bool, v_open: bool, u_knots: KnotVector, v_knots: KnotVector, rows: Vec<Vec<DVec4>>) -> Self {
        let (nu, nv) = (rows.len(), rows.first().map_or(0, Vec::len));
        let mut controls = Vec::with_capacity(nu * nv);
        for row in rows { controls.extend(row); }
        let is_rational = controls.iter().any(|c| c.w != 1.0);
        let mut surf = Self {
            u_open, v_open, u_knots, v_knots, nu, nv, is_rational, controls,
            samples: Vec::new(), cells: Vec::new(), scale: DVec3::zeros(),
        };
        let (gu, gv) = ((surf.u_knots.degree() + 2).clamp(4, 6), (surf.v_knots.degree() + 2).clamp(4, 6));
        let (u_spans, v_spans): (Vec<_>, Vec<_>) = (surf.u_knots.active_spans().collect(), surf.v_knots.active_spans().collect());
        surf.samples.reserve(u_spans.len() * v_spans.len() * gu * gv);
        surf.cells.reserve(u_spans.len() * v_spans.len());

        let mut v_bases = Vec::with_capacity(v_spans.len() * gv);
        for &j in &v_spans {
            let (va, vb) = (surf.v_knots[j], surf.v_knots[j + 1]);
            for kv in 0..gv {
                let v = va + (vb - va) * (kv as f64 / (gv - 1) as f64);
                let vs = surf.v_knots.find_span(v);
                v_bases.push((v, vs, surf.v_knots.basis_funs_for_span(vs, v)));
            }
        }
        for &i in &u_spans {
            let (ua, ub) = (surf.u_knots[i], surf.u_knots[i + 1]);
            let u_bases: SmallVec<[(f64, usize, VecF); 6]> = (0..gu).map(|ku| {
                let u = ua + (ub - ua) * (ku as f64 / (gu - 1) as f64);
                let us = surf.u_knots.find_span(u);
                (u, us, surf.u_knots.basis_funs_for_span(us, u))
            }).collect();
            for (vj, &j) in v_spans.iter().enumerate() {
                let start = surf.samples.len();
                for &(u, us, ref ub_f) in &u_bases {
                    for &(v, vs, ref vb_f) in &v_bases[vj * gv..(vj + 1) * gv] {
                        surf.samples.push((DVec2::new(u, v), surf.point_from_basis(us, ub_f, vs, vb_f)));
                    }
                }
                let mut bounds = surf.span_control_bounds([i, j]);
                for ax in 0..3 {
                    let r = PROJ_TOL * bounds[0][ax].abs().max(bounds[1][ax].abs());
                    bounds[0][ax] -= r; bounds[1][ax] += r;
                }
                surf.scale = surf.scale.sup(&bounds[0].abs()).sup(&bounds[1].abs());
                surf.cells.push(Cell { spans: [i, j], bounds, samples: start..surf.samples.len() });
            }
        }
        surf
    }

    #[inline] fn ctrl(&self, i: usize, j: usize) -> DVec4 { self.controls[i * self.nv + j] }
    pub fn min_u(&self) -> f64 { self.u_knots.min_t() }
    pub fn max_u(&self) -> f64 { self.u_knots.max_t() }
    pub fn min_v(&self) -> f64 { self.v_knots.min_t() }
    pub fn max_v(&self) -> f64 { self.v_knots.max_t() }

    fn span_control_bounds(&self, [us, vs]: [usize; 2]) -> [DVec3; 2] {
        let (mut lo, mut hi) = (DVec3::repeat(f64::INFINITY), DVec3::repeat(f64::NEG_INFINITY));
        for i in us - self.u_knots.degree()..=us {
            for j in vs - self.v_knots.degree()..=vs {
                let p = cartesian(self.ctrl(i, j));
                lo = lo.inf(&p); hi = hi.sup(&p);
            }
        }
        [lo, hi]
    }

    pub fn v_parameter_scale(&self) -> f64 {
        let (mut u_len, mut v_len) = (0.0, 0.0);
        for i in 0..self.nu {
            for j in 0..self.nv {
                let p = cartesian(self.ctrl(i, j));
                if i + 1 < self.nu { u_len += (cartesian(self.ctrl(i + 1, j)) - p).norm(); }
                if j + 1 < self.nv { v_len += (cartesian(self.ctrl(i, j + 1)) - p).norm(); }
            }
        }
        (v_len / self.nu as f64 / (self.max_v() - self.min_v())) / (u_len / self.nv as f64 / (self.max_u() - self.min_u()))
    }

    pub fn bilinear_plane_normal(&self) -> Option<DVec3> {
        if self.u_knots.degree() != 1 || self.v_knots.degree() != 1 || self.nu != 2 || self.nv != 2 { return None; }
        let c = [self.ctrl(0, 0), self.ctrl(1, 0), self.ctrl(1, 1), self.ctrl(0, 1)];
        let w = c[0].w;
        if w == 0.0 || !w.is_finite() || c.iter().any(|p| p.w != w) { return None; }
        let pts = c.map(|p| p.xyz());
        if pts.iter().flat_map(|p| p.iter()).any(|&v| !v.is_finite() || (v != 0.0 && (v.abs() < 2.0_f64.powi(-142) || v.abs() > 2.0_f64.powi(201)))) {
            return None;
        }
        let xyz = pts.map(|p| robust::Coord3D { x: p.x, y: p.y, z: p.z });
        if robust::orient3d(xyz[0], xyz[1], xyz[2], xyz[3]) != 0.0 { return None; }
        let normal = (pts[1] - pts[0]).cross(&(pts[3] - pts[0]));
        let dropped = normal.iamax();
        if normal[dropped] == 0.0 { return None; }
        let coords = [(dropped + 1) % 3, (dropped + 2) % 3];
        let xy = pts.map(|p| robust::Coord { x: p[coords[0]], y: p[coords[1]] });
        if (0..4).any(|i| robust::orient2d(xy[i], xy[(i + 1) % 4], xy[(i + 2) % 4]) * normal[dropped].signum() <= 0.0) { return None; }
        Some(normal)
    }

    fn boundary_controls(&self, axis: usize, value: f64) -> Vec<DVec4> {
        let knots = if axis == 0 { &self.u_knots } else { &self.v_knots };
        let span = knots.find_span(value);
        let basis = knots.basis_funs_for_span(span, value);
        let first = span - knots.degree();
        (0..if axis == 0 { self.nv } else { self.nu }).map(|k| {
            basis.iter().enumerate().fold(DVec4::zeros(), |acc, (i, &b)| {
                acc + b * if axis == 0 { self.ctrl(first + i, k) } else { self.ctrl(k, first + i) }
            })
        }).collect()
    }

    pub fn rational_boundary_is_point(&self, axis: usize, value: f64, uncertainty: f64) -> bool {
        let ctrls = self.boundary_controls(axis, value);
        let Some(&ref_c) = ctrls.first().filter(|c| c.w > 0.0) else { return false };
        let ref_p = cartesian(ref_c);
        ctrls.iter().all(|&c| c.w > 0.0 && ((c.xyz() - ref_p * c.w) / c.w).norm() <= uncertainty)
    }

    pub fn rational_direction_is_closed(&self, axis: usize, uncertainty: f64) -> bool {
        let (min_t, max_t) = if axis == 0 { (self.min_u(), self.max_u()) } else { (self.min_v(), self.max_v()) };
        let (a, b) = (self.boundary_controls(axis, min_t), self.boundary_controls(axis, max_t));
        let (Some(&fa), Some(&fb)) = (a.first(), b.first()) else { return false };
        if fa.w <= 0.0 || fb.w <= 0.0 || !a.iter().zip(&b).all(|(&ca, &cb)| {
            ca.w > 0.0 && cb.w > 0.0 && ca.w / fa.w == cb.w / fb.w && (cartesian(ca) - cartesian(cb)).norm() <= uncertainty
        }) { return false; }
        let sites = |k: &KnotVector| -> Vec<f64> {
            let n = k.degree() + 1;
            k.active_spans().flat_map(|i| (0..n).map(move |j| k[i] + (k[i + 1] - k[i]) * (j as f64 + 0.5) / n as f64)).collect()
        };
        let (us, vs) = (sites(&self.u_knots), sites(&self.v_knots));
        us.iter().any(|&u| vs.iter().any(|&v| {
            let uv = DVec2::new(u, v);
            let mut start = uv; start[axis] = min_t;
            (self.point(uv) - self.point(start)).norm() > uncertainty
        }))
    }

    pub fn seed_parameters(&self, axis: usize, tolerance: f64) -> Vec<f64> {
        let knots = if axis == 0 { &self.u_knots } else { &self.v_knots };
        let p = knots.degree();
        let mut starts = Vec::new();
        for span in knots.active_spans() {
            let (a, b) = (knots[span], knots[span + 1]);
            for i in 0..=p { starts.push((span, a + (b - a) * (i as f64 / (p + 1) as f64))); }
        }
        let n = starts.len();
        let val = |k: usize| if k < n { starts[k].1 } else { knots.max_t() };
        let lanes = if axis == 0 { self.nv } else { self.nu };
        let mut controls = Vec::with_capacity(lanes * n * (p + 1));
        let mut col = Vec::with_capacity(self.nu);
        for lane in 0..lanes {
            let pts: &[DVec4] = if axis == 0 {
                col.clear(); col.extend((0..self.nu).map(|i| self.ctrl(i, lane))); &col
            } else { &self.controls[lane * self.nv..(lane + 1) * self.nv] };
            for (k, &(span, a)) in starts.iter().enumerate() { controls.extend(bezier_controls(knots, pts, span, a, val(k + 1))); }
        }
        let cells = |l: usize, lo: usize, hi: usize| &controls[(l * n + lo) * (p + 1)..(l * n + hi) * (p + 1)];
        flat_runs(n, 1, |lo, hi| (0..lanes).all(|l| chord_bounds(cells(l, lo, hi), tolerance)))
            .into_iter().map(|(lo, _)| lo).chain([n]).map(val).collect()
    }

    /// Generic anchored tensor product (`D = 3` non-rational, `D = 4` homogeneous rational).
    fn tensor_product<const D: usize, const E: usize>(
        &self, [us, vs]: [usize; 2], nu_b: &[f64], nv_b: &[f64],
        diff: impl Fn(DVec4, DVec4) -> TVec<f64, D>,
    ) -> (DVec4, [[TVec<f64, D>; E]; E]) {
        let (p, q) = (self.u_knots.degree(), self.v_knots.degree());
        let (u0, v0) = (us - p, vs - q);
        let u_anch = nu_b[..=p].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let v_anch = nv_b[..=q].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let origin = self.ctrl(u0 + u_anch, v0 + v_anch);
        let (nu_rows, nv_rows) = (nu_b.len() / (p + 1), nv_b.len() / (q + 1));
        let mut temp: SmallVec<[TVec<f64, D>; 64]> = smallvec![TVec::zeros(); (q + 1) * nu_rows];
        for s in 0..=q {
            let anch = diff(self.ctrl(u0 + u_anch, v0 + s), origin);
            for r in 0..=p {
                let delta = diff(self.ctrl(u0 + r, v0 + s), origin) - anch;
                for k in 0..nu_rows { temp[k * (q + 1) + s] += nu_b[k * (p + 1) + r] * delta; }
            }
            temp[s] += anch;
        }
        let mut skl = [[TVec::zeros(); E]; E];
        for k in 0..nu_rows {
            let row = &temp[k * (q + 1)..(k + 1) * (q + 1)];
            for l in 0..=min(E - 1 - k, nv_rows - 1) {
                let mut acc = TVec::zeros();
                for s in 0..=q { acc += nv_b[l * (q + 1) + s] * (row[s] - row[v_anch]); }
                if l == 0 { acc += row[v_anch]; }
                skl[k][l] = acc;
            }
        }
        (origin, skl)
    }

    pub fn point_from_basis(&self, us: usize, nu_b: &VecF, vs: usize, nv_b: &VecF) -> DVec3 {
        if !self.is_rational {
            let (origin, jet) = self.tensor_product::<3, 1>([us, vs], nu_b, nv_b, |p, o| p.xyz() - o.xyz());
            return jet[0][0] + origin.xyz();
        }
        let (origin, jet) = self.tensor_product::<4, 1>([us, vs], nu_b, nv_b, rational_diff);
        let p = jet[0][0];
        p.xyz() / (p.w + origin.w) + origin.xyz() / origin.w
    }

    pub fn point(&self, uv: DVec2) -> DVec3 {
        let (us, vs) = (self.u_knots.find_span(uv.x), self.v_knots.find_span(uv.y));
        self.point_from_basis(us, &self.u_knots.basis_funs_for_span(us, uv.x), vs, &self.v_knots.basis_funs_for_span(vs, uv.y))
    }

    pub fn derivs<const E: usize>(&self, uv: DVec2) -> [[DVec3; E]; E] { self.derivs_relative_to::<E>(uv, DVec3::zeros()) }

    pub fn derivs_relative_to<const E: usize>(&self, uv: DVec2, reference: DVec3) -> [[DVec3; E]; E] {
        self.derivs_in_span::<E>(uv, [self.u_knots.find_span(uv.x), self.v_knots.find_span(uv.y)], reference)
    }

    pub fn derivs_in_span<const E: usize>(&self, uv: DVec2, spans: [usize; 2], reference: DVec3) -> [[DVec3; E]; E] {
        let nu_b = self.u_knots.basis_funs_derivs_for_span(spans[0], uv.x, min(E - 1, self.u_knots.degree()));
        let nv_b = self.v_knots.basis_funs_derivs_for_span(spans[1], uv.y, min(E - 1, self.v_knots.degree()));
        if !self.is_rational {
            let (origin, mut skl) = self.tensor_product::<3, E>(spans, &nu_b, &nv_b, |p, o| p.xyz() - o.xyz());
            skl[0][0] += origin.xyz() - reference;
            return skl;
        }
        let shift = |p: DVec4| DVec4::new((-reference.x).mul_add(p.w, p.x), (-reference.y).mul_add(p.w, p.y), (-reference.z).mul_add(p.w, p.z), p.w);
        let (origin, mut d) = self.tensor_product::<4, E>(spans, &nu_b, &nv_b, |p, o| rational_diff(shift(p), shift(o)));
        let origin = shift(origin);
        d[0][0].w += origin.w;
        let inv_w = 1.0 / d[0][0].w;
        let mut skl = [[DVec3::zeros(); E]; E];
        const BIN: [[f64; 4]; 4] = [[1., 0., 0., 0.], [1., 1., 0., 0.], [1., 2., 1., 0.], [1., 3., 3., 1.]];
        for k in 0..E {
            for l in 0..E - k {
                let mut v = d[k][l].xyz();
                for j in 1..=l { v -= BIN[l][j] * d[0][j].w * skl[k][l - j]; }
                for i in 1..=k {
                    v -= BIN[k][i] * d[i][0].w * skl[k - i][l];
                    let mut v2 = DVec3::zeros();
                    for j in 1..=l { v2 += BIN[l][j] * d[i][j].w * skl[k - i][l - j]; }
                    v -= BIN[k][i] * v2;
                }
                skl[k][l] = v * inv_w;
            }
        }
        skl[0][0] += origin.xyz() / origin.w;
        skl
    }

    #[inline]
    fn clamp_uv(&self, uv: DVec2) -> DVec2 {
        DVec2::new(uv.x.clamp(self.min_u(), self.max_u()), uv.y.clamp(self.min_v(), self.max_v()))
    }

    #[inline]
    fn gn_step(r: DVec3, su: DVec3, sv: DVec3) -> (DVec2, f64) {
        let (a, b, c) = (su.norm_squared(), dot(&su, &sv), sv.norm_squared());
        let (gu, gv) = (dot(&r, &su), dot(&r, &sv));
        let det = a * c - b * b;
        let step = if det > 1e-24 * a * c && a > 0.0 && c > 0.0 {
            DVec2::new(b * gv - c * gu, b * gu - a * gv) / det
        } else {
            DVec2::new(if a > 0.0 { -gu / a } else { 0.0 }, if c > 0.0 { -gv / c } else { 0.0 })
        };
        (step, -(gu * step.x + gv * step.y))
    }

    /// Fast chord-tolerance witness: returns `true` only when a surface point is within `tol` of `pt`.
    pub fn within_tolerance_near(&self, pt: DVec3, uv0: DVec2, tol: f64) -> bool {
        let tol2 = tol * tol;
        let mut uv = self.clamp_uv(uv0);
        // Fast 0th-order check avoids computing partial derivatives on already-flat triangles.
        let mut d2 = self.derivs_relative_to::<1>(uv, pt)[0][0].norm_squared();
        if d2 <= tol2 { return true; }
        for _ in 0..8 {
            let d = self.derivs_relative_to::<2>(uv, pt);
            let (step, r_tan2) = Self::gn_step(d[0][0], d[1][0], d[0][1]);
            if r_tan2 <= 1e-6 * d2 || (r_tan2 < 0.05 * d2 && d2 - r_tan2 > 1.25 * tol2) { return false; }
            let mut alpha = 1.0;
            let mut improved = false;
            for _ in 0..5 {
                let next = self.clamp_uv(uv + step * alpha);
                if next != uv {
                    let nd2 = self.derivs_relative_to::<1>(next, pt)[0][0].norm_squared();
                    if nd2 <= tol2 { return true; }
                    if nd2 < d2 { uv = next; d2 = nd2; improved = true; break; }
                }
                alpha *= 0.5;
            }
            if !improved { break; }
        }
        false
    }

    fn gauss_newton_2d(&self, pt: DVec3, uv0: DVec2, stop_d2: f64) -> (DVec2, f64) {
        let mut uv = self.clamp_uv(uv0);
        let mut best = (uv, f64::INFINITY);
        for _ in 0..8 {
            let d = self.derivs_relative_to::<2>(uv, pt);
            let d2 = d[0][0].norm_squared();
            if d2 < best.1 { best = (uv, d2); } else { break; }
            if d2 <= stop_d2 { break; }
            let (step, _) = Self::gn_step(d[0][0], d[1][0], d[0][1]);
            let next = self.clamp_uv(uv + step);
            if next == uv { break; }
            uv = next;
        }
        best
    }

    /// Safeguarded 2D Newton solver within `domain` knot span ranges.
    fn newton_2d(&self, pt: DVec3, uv0: DVec2, max_iter: usize, domain: [std::ops::Range<usize>; 2]) -> Option<DVec2> {
        let ranges = DVec2::new(self.max_u() - self.min_u(), self.max_v() - self.min_v());
        let mut uv = self.clamp_uv(uv0);
        let mut radius = 1.0_f64;
        for _ in 0..max_iter {
            let mut converged = true;
            let mut models: SmallVec<[([usize; 2], DVec3, DVec3, DVec2, [f64; 3], DVec2, DVec2); 4]> = SmallVec::new();
            for u in self.u_knots.spans_at(uv.x).filter(|u| domain[0].contains(u)) {
                for v in self.v_knots.spans_at(uv.y).filter(|v| domain[1].contains(v)) {
                    let spans = [u, v];
                    let d = self.derivs_in_span::<3>(uv, spans, pt);
                    let r = d[0][0];
                    let cols = [d[1][0] * ranges.x, d[0][1] * ranges.y];
                    let norms = [cols[0].norm(), cols[1].norm()];
                    let unit = [0, 1].map(|i| if norms[i] > 0.0 { cols[i] / norms[i] } else { DVec3::zeros() });
                    let grad_u = [dot(&r, &unit[0]), dot(&r, &unit[1])];
                    let dom = [(self.u_knots[u], self.u_knots[u + 1]), (self.v_knots[v], self.v_knots[v + 1])];
                    let pscale = (pt + r).abs() + pt.abs();
                    let stat = [0, 1].map(|i| {
                        let pg = if (uv[i] == dom[i].0 && grad_u[i] >= 0.0) || (uv[i] == dom[i].1 && grad_u[i] <= 0.0) { 0.0 } else { grad_u[i] };
                        pg.abs() <= PROJ_TOL * (norms[i] + dot(&unit[i].abs(), &pscale))
                    });
                    let g = DVec2::new(dot(&r, &cols[0]), dot(&r, &cols[1]));
                    let h = [
                        cols[0].norm_squared() + dot(&r, &d[2][0]) * ranges.x * ranges.x,
                        dot(&cols[0], &cols[1]) + dot(&r, &d[1][1]) * ranges.x * ranges.y,
                        cols[1].norm_squared() + dot(&r, &d[0][2]) * ranges.y * ranges.y,
                    ];
                    let lo = DVec2::new(dom[0].0 - uv.x, dom[1].0 - uv.y).component_div(&ranges);
                    let hi = DVec2::new(dom[0].1 - uv.x, dom[1].1 - uv.y).component_div(&ranges);
                    let full = quad_step(g, h, lo, hi);
                    let cand = DVec2::new((uv.x + full.x * ranges.x).clamp(dom[0].0, dom[0].1), (uv.y + full.y * ranges.y).clamp(dom[1].0, dom[1].1));
                    if !(0..2).all(|i| stat[i] || cand[i] == uv[i]) {
                        converged = false;
                        models.push((spans, r, pscale, g, h, lo, hi));
                    }
                }
            }
            if converged { return Some(uv); }
            let mut accepted: Option<(DVec2, DVec3, f64)> = None;
            for _ in 0..20 {
                for &(spans, r, pscale, g, h, lo, hi) in &models {
                    let step = quad_step(g, h, lo.sup(&DVec2::repeat(-radius)), hi.inf(&DVec2::repeat(radius)));
                    let dom = [(self.u_knots[spans[0]], self.u_knots[spans[0] + 1]), (self.v_knots[spans[1]], self.v_knots[spans[1] + 1])];
                    let cand = DVec2::new((uv.x + step.x * ranges.x).clamp(dom[0].0, dom[0].1), (uv.y + step.y * ranges.y).clamp(dom[1].0, dom[1].1));
                    let q = (cand - uv).component_div(&ranges);
                    let pred = dot(&q, &(g + 0.5 * DVec2::new(h[0] * q.x + h[1] * q.y, h[1] * q.x + h[2] * q.y)));
                    if pred >= 0.0 { continue; }
                    let cand_r = self.derivs_in_span::<1>(cand, spans, pt)[0][0];
                    let change = 0.5 * sq_norm_diff(cand_r, r);
                    if change <= 0.1 * pred + PROJ_TOL * dot(&(cand_r.abs() + r.abs()), &pscale)
                        && accepted.map_or(true, |(_, br, _)| sq_norm_diff(cand_r, br) < 0.0)
                    {
                        let sc = if change > 0.25 * pred { 0.25 } else if change <= 0.75 * pred { 2.0 } else { 1.0 };
                        accepted = Some((cand, cand_r, sc));
                    }
                }
                if let Some((_, _, sc)) = accepted { radius = (sc * radius).min(1.0); break; }
                radius *= 0.25;
            }
            uv = accepted?.0;
        }
        Some(uv)
    }

    pub fn uv_from_point_local(&self, pt: DVec3, uv0: DVec2) -> Option<DVec2> {
        self.newton_2d(pt, uv0, 64, [0..self.u_knots.len(), 0..self.v_knots.len()])
    }

    pub fn uv_from_point(&self, pt: DVec3) -> Option<DVec2> {
        if self.samples.is_empty() { return None; }
        // Find nearest grid sample using cell AABB pruning.
        let (mut best_uv, mut best_sd2) = (self.samples[0].0, f64::INFINITY);
        for cell in &self.cells {
            if aabb_dist2(cell.bounds, pt) >= best_sd2 { continue; }
            for &(uv, pos) in &self.samples[cell.samples.clone()] {
                let d2 = dist2(pos, pt);
                if d2 < best_sd2 { best_sd2 = d2; best_uv = uv; }
            }
        }
        let mut seeds: SmallVec<[DVec2; 4]> = smallvec![best_uv];
        for (axis, (lo, hi, open)) in [(self.min_u(), self.max_u(), self.u_open), (self.min_v(), self.max_v(), self.v_open)].iter().copied().enumerate() {
            if !open && (best_uv[axis] == lo || best_uv[axis] == hi) {
                let other = if best_uv[axis] == lo { hi } else { lo };
                for j in 0..seeds.len() {
                    let mut alias = seeds[j]; alias[axis] = other; seeds.push(alias);
                }
            }
        }

        let scale = (pt.norm() + self.scale.norm()).max(1.0);
        let (fast_tol2, loose_tol2) = ((1e-9 * scale).powi(2), (1e-5 * scale).powi(2));
        let mut best: Option<(DVec2, f64)> = None;
        let eval_d2 = |uv: DVec2| self.derivs_relative_to::<1>(uv, pt)[0][0].norm_squared();
        let accept = |best: &mut Option<(DVec2, f64)>, uv: DVec2, d2: f64| -> bool {
            if best.map_or(true, |(_, bd2)| d2 < bd2) { *best = Some((uv, d2)); }
            d2 <= fast_tol2
        };
        let full_dom = [0..self.u_knots.len(), 0..self.v_knots.len()];
        for &seed in &seeds {
            let (uv, d2) = self.gauss_newton_2d(pt, seed, fast_tol2);
            if accept(&mut best, uv, d2) { return Some(uv); }
        }
        for &seed in &seeds {
            if let Some(uv) = self.newton_2d(pt, seed, 64, full_dom.clone()) {
                if accept(&mut best, uv, eval_d2(uv)) { return Some(uv); }
            }
        }
        let at_bnd = |uv: DVec2| uv.x == self.min_u() || uv.x == self.max_u() || uv.y == self.min_v() || uv.y == self.max_v();
        if best.map_or(true, |(uv, d2)| d2 > fast_tol2 && (self.cells.len() > 1 || at_bnd(uv) || d2 > loose_tol2)) {
            for cell in &self.cells {
                if aabb_dist2(cell.bounds, pt) >= best.map_or(f64::INFINITY, |(_, d2)| d2) { continue; }
                let dom = cell.spans.map(|s| s..s + 1);
                let seed = self.samples[cell.samples.clone()].iter().min_by(|a, b| dist2(a.1, pt).total_cmp(&dist2(b.1, pt))).unwrap().0;
                if seed != best_uv {
                    let (uv, d2) = self.gauss_newton_2d(pt, seed, fast_tol2);
                    if accept(&mut best, uv, d2) { return Some(uv); }
                    if let Some(uv) = self.newton_2d(pt, uv, 64, dom.clone()) { if accept(&mut best, uv, eval_d2(uv)) { return Some(uv); } }
                }
                if best.is_some_and(|(uv, d2)| d2 <= fast_tol2 || (!at_bnd(uv) && d2 <= loose_tol2)) { continue; }
                // Interior quadrant seeds escape degenerate boundary poles where S_u or S_v vanishes.
                let (u0, u1) = (self.u_knots[cell.spans[0]], self.u_knots[cell.spans[0] + 1]);
                let (v0, v1) = (self.v_knots[cell.spans[1]], self.v_knots[cell.spans[1] + 1]);
                for &(fu, fv) in &[(0.25, 0.25), (0.25, 0.75), (0.75, 0.25), (0.75, 0.75)] {
                    let (uv, d2) = self.gauss_newton_2d(pt, DVec2::new(u0 + (u1 - u0) * fu, v0 + (v1 - v0) * fv), fast_tol2);
                    if best.map_or(true, |(_, bd2)| d2 < bd2) {
                        if accept(&mut best, uv, d2) { return Some(uv); }
                        if let Some(uv) = self.newton_2d(pt, uv, 64, dom.clone()) { if accept(&mut best, uv, eval_d2(uv)) { return Some(uv); } }
                    }
                }
            }
        }
        best.map(|(uv, _)| uv)
    }
}
