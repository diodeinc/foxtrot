use std::f64::consts::{FRAC_PI_2, PI};

use glm::{DMat4, DVec2, DVec3, DVec4};
use nalgebra_glm as glm;
#[cfg(feature = "rayon")]
use rayon::prelude::*;
use crate::FastMap;

use crate::mesh::{Mesh, Triangle, Vertex};
use crate::Error;
use nurbs::NurbsSurface;

const EPS: f64 = f64::EPSILON;

/// Largest angle whose chord on a circle of `radius` stays within `tolerance`.
pub(crate) fn chord_angle(radius: f64, tolerance: f64) -> f64 {
    (8.0 * tolerance / radius).sqrt().min(FRAC_PI_2)
}

#[derive(Debug, Clone)]
enum SplineChart {
    Cartesian { v_scale: f64, periods: [Option<f64>; 2] },
    Polar { angular: usize, origin: DVec2, scale: DVec2, bounds: [DVec2; 2] },
    Lens { radial: usize, bounds: [DVec2; 2] },
}

impl SplineChart {
    fn raw_periods(&self) -> [Option<f64>; 2] {
        match *self {
            Self::Cartesian { periods, .. } => periods,
            Self::Lens { .. } => [None, None],
            Self::Polar { angular, scale, bounds, .. } => {
                let mut p = [None, None];
                p[angular] = (scale[angular] == bounds[1][angular] - bounds[0][angular]).then_some(scale[angular]);
                p
            }
        }
    }

    fn mapped_periods(&self) -> [Option<f64>; 2] {
        match *self {
            Self::Cartesian { v_scale, periods } => [periods[0], periods[1].map(|p| p * v_scale)],
            Self::Polar { .. } | Self::Lens { .. } => [None, None],
        }
    }

    fn lower(&self, raw: DVec2) -> DVec2 {
        match *self {
            Self::Cartesian { v_scale, .. } => DVec2::new(raw.x, raw.y * v_scale),
            Self::Lens { radial, bounds } => {
                let mut p = (raw - bounds[0]).component_div(&(bounds[1] - bounds[0]));
                p[1 - radial] = (2.0 * p[1 - radial] - 1.0) * 4.0 * p[radial] * (1.0 - p[radial]);
                p
            }
            Self::Polar { angular, origin, scale, .. } => {
                let radial = 1 - angular;
                let r = (raw[radial] - origin[radial]) / scale[radial];
                let ang = 2.0 * PI * (raw[angular] - origin[angular]).rem_euclid(scale[angular]) / scale[angular];
                let mut out = DVec2::zeros();
                out[angular] = r * ang.cos();
                out[radial] = -scale[radial].signum() * r * ang.sin();
                out
            }
        }
    }

    fn raw(&self, mapped: DVec2) -> Option<DVec2> {
        match *self {
            Self::Cartesian { v_scale, .. } => Some(DVec2::new(mapped.x, mapped.y / v_scale)),
            Self::Lens { radial, bounds } => {
                let t = mapped[radial];
                if !(0.0..=1.0).contains(&t) { return None; }
                let w = 4.0 * t * (1.0 - t);
                if w == 0.0 && mapped[1 - radial] != 0.0 { return None; }
                let s = if w == 0.0 { 0.5 } else { (mapped[1 - radial] / w + 1.0) * 0.5 };
                if s < -8.0 * EPS || s > 1.0 + 8.0 * EPS { return None; }
                let mut p = mapped;
                p[1 - radial] = s.clamp(0.0, 1.0);
                Some(bounds[0] + p.component_mul(&(bounds[1] - bounds[0])))
            }
            Self::Polar { angular, origin, scale, bounds } => {
                let radial = 1 - angular;
                let r = mapped.norm();
                let ang = (-scale[radial].signum() * mapped[radial]).atan2(mapped[angular]).rem_euclid(2.0 * PI);
                let mut off = DVec2::zeros();
                off[angular] = scale[angular] * ang / (2.0 * PI);
                off[radial] = scale[radial] * r;
                let mut raw = origin + off;
                for i in 0..2 {
                    let eps = 8.0 * EPS * (origin[i].abs() + off[i].abs());
                    if raw[i] < bounds[0][i] - eps || raw[i] > bounds[1][i] + eps { return None; }
                    raw[i] = raw[i].clamp(bounds[0][i], bounds[1][i]);
                }
                Some(raw)
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum Surface {
    Plane { normal: DVec3, coordinates: [usize; 2], orientation: f64 },
    Cylinder { mat: DMat4, mat_i: DMat4, radius: f64 },
    Cone { mat: DMat4, mat_i: DMat4, angle: f64 },
    Sphere { location: DVec3, radius: f64 },
    Torus { mat: DMat4, mat_i: DMat4, major_radius: f64, minor_radius: f64 },
    Nurbs { surf: NurbsSurface },
}

#[derive(Debug, Clone)]
enum FaceChart {
    Direct,
    Cylinder { z_min: f64, axial_scale: f64 },
    Sphere { mat: DMat4, mat_i: DMat4 },
    TorusPolar { polar_major: bool, radial_start: f64 },
    TorusUV { periodic: Option<usize>, cuts: DVec2, scale: DVec2 },
    Spline(SplineChart),
}

#[derive(Debug)]
pub struct PreparedSurface {
    surface: Surface,
    chart: FaceChart,
    uncertainty: f64,
}

impl Surface {
    pub fn new_nurbs(surf: NurbsSurface) -> Self {
        if let Some(normal) = surf.bilinear_plane_normal() {
            return Self::new_plane(normal).expect("regular planar patch");
        }
        Self::Nurbs { surf }
    }

    pub fn new_plane(axis: DVec3) -> Result<Self, Error> {
        let d = axis.iamax();
        let s = axis[d].abs();
        if s == 0.0 || !axis.iter().all(|x| x.is_finite()) {
            return Err(Error::SingularTransform("plane normal"));
        }
        Ok(Self::Plane { normal: (axis / s).normalize(), coordinates: [(d + 1) % 3, (d + 2) % 3], orientation: axis[d].signum() })
    }

    pub fn new_sphere(location: DVec3, radius: f64) -> Result<Self, Error> { Ok(Self::Sphere { location, radius }) }

    pub fn new_cylinder(axis: DVec3, ref_dir: DVec3, location: DVec3, radius: f64) -> Result<Self, Error> {
        let (mat, mat_i) = Self::rigid_pair(axis, ref_dir, location, "cylinder transform")?;
        Ok(Self::Cylinder { mat, mat_i, radius })
    }

    pub fn new_cone(axis: DVec3, ref_dir: DVec3, location: DVec3, angle: f64) -> Result<Self, Error> {
        let (mat, mat_i) = Self::rigid_pair(axis, ref_dir, location, "cone transform")?;
        Ok(Self::Cone { mat, mat_i, angle })
    }

    pub fn new_torus(location: DVec3, axis: DVec3, ref_dir: DVec3, major_radius: f64, minor_radius: f64) -> Result<Self, Error> {
        let (mat, mat_i) = Self::rigid_pair(ref_dir, axis, location, "torus transform")?;
        Ok(Self::Torus { mat, mat_i, major_radius, minor_radius })
    }

    pub fn make_affine_transform(z: DVec3, x: DVec3, y: DVec3, origin: DVec3) -> DMat4 {
        let mut m = DMat4::identity();
        m.set_column(0, &glm::vec3_to_vec4(&x));
        m.set_column(1, &glm::vec3_to_vec4(&y));
        m.set_column(2, &glm::vec3_to_vec4(&z));
        m.set_column(3, &glm::vec3_to_vec4(&origin));
        m[(3, 3)] = 1.0;
        m
    }

    fn fallback_perp(axis: DVec3) -> DVec3 {
        let c = if axis.x.abs() < 0.9 { DVec3::new(1.0, 0.0, 0.0) } else { DVec3::new(0.0, 1.0, 0.0) };
        (c - axis * c.dot(&axis)).normalize()
    }

    fn rigid_pair(z_w: DVec3, x_w: DVec3, o: DVec3, label: &'static str) -> Result<(DMat4, DMat4), Error> {
        let z = if z_w.norm_squared() > EPS { z_w.normalize() } else { DVec3::new(0.0, 0.0, 1.0) };
        let xp = x_w - z * x_w.dot(&z);
        let x = if xp.norm_squared() > EPS { xp.normalize() } else { Self::fallback_perp(z) };
        let y = z.cross(&x).normalize();
        let mat = Self::make_affine_transform(z, y.cross(&z).normalize(), y, o);
        let mat_i = mat.try_inverse().ok_or(Error::SingularTransform(label))?;
        Ok((mat, mat_i))
    }

    pub fn untrimmed_mesh(&self, color: DVec3, same_sense: bool, tol: f64) -> Option<Mesh> {
        let sense = if same_sense { 1.0 } else { -1.0 };
        let mut mesh = Mesh::default();
        let (verts, triangles) = (&mut mesh.verts, &mut mesh.triangles);
        let mut push_tri = |a: u32, b: u32, c: u32| {
            triangles.push(Triangle { verts: if same_sense { [a, b, c] } else { [a, c, b] }.into() });
        };
        match *self {
            Self::Sphere { location, radius } if radius > 0.0 => {
                let nu = (2.0 * PI * (radius / (2.0 * tol)).sqrt()).ceil().max(6.0) as u32;
                let nv = (nu / 2).max(3);
                nu.checked_mul(nv)?;
                let mut add_n = |n: DVec3| verts.push(Vertex { pos: location + n * radius, norm: n * sense, color });
                add_n(DVec3::new(0.0, 0.0, -1.0));
                for v in 1..nv {
                    let (sv, cv) = (PI * v as f64 / nv as f64).sin_cos();
                    for u in 0..nu {
                        let (su, cu) = (2.0 * PI * u as f64 / nu as f64).sin_cos();
                        add_n(DVec3::new(sv * cu, sv * su, -cv));
                    }
                }
                add_n(DVec3::new(0.0, 0.0, 1.0));
                let (south, north) = (0, verts.len() as u32 - 1);
                let ring = |v: u32, u: u32| 1 + (v - 1) * nu + u % nu;
                for u in 0..nu {
                    push_tri(south, ring(1, u + 1), ring(1, u));
                    for v in 1..nv - 1 {
                        push_tri(ring(v, u), ring(v, u + 1), ring(v + 1, u + 1));
                        push_tri(ring(v, u), ring(v + 1, u + 1), ring(v + 1, u));
                    }
                    push_tri(north, ring(nv - 1, u), ring(nv - 1, u + 1));
                }
                Some(mesh)
            }
            Self::Torus { mat, major_radius: maj, minor_radius: min, .. } if maj > min && min > 0.0 => {
                let nu = (2.0 * PI * ((maj + min) / (2.0 * tol)).sqrt()).ceil().max(3.0) as u32;
                let nv = (2.0 * PI * (min / (2.0 * tol)).sqrt()).ceil().max(3.0) as u32;
                nu.checked_mul(nv)?;
                for u in 0..nu {
                    let (su, cu) = (2.0 * PI * u as f64 / nu as f64).sin_cos();
                    for v in 0..nv {
                        let (sv, cv) = (2.0 * PI * v as f64 / nv as f64).sin_cos();
                        let r = maj + min * cv;
                        verts.push(Vertex {
                            pos: (mat * DVec4::new(min * sv, r * su, r * cu, 1.0)).xyz(),
                            norm: (mat * DVec4::new(sv, cv * su, cv * cu, 0.0)).xyz() * sense,
                            color,
                        });
                        let (a, b, c, d) = (u * nv + v, ((u + 1) % nu) * nv + v, ((u + 1) % nu) * nv + (v + 1) % nv, u * nv + (v + 1) % nv);
                        push_tri(a, c, b);
                        push_tri(a, d, c);
                    }
                }
                Some(mesh)
            }
            _ => None,
        }
    }

    fn spline_chart(surf: &NurbsSurface, uncertainty: f64, has_seam: bool) -> SplineChart {
        let periodic = [
            !surf.u_open || (has_seam && surf.rational_direction_is_closed(0, uncertainty)),
            !surf.v_open || (has_seam && surf.rational_direction_is_closed(1, uncertainty)),
        ];
        let bounds = [DVec2::new(surf.min_u(), surf.min_v()), DVec2::new(surf.max_u(), surf.max_v())];
        (0..2).find_map(|angular| {
            let radial = 1 - angular;
            if periodic[radial] { return None; }
            let ptol = if periodic[angular] { uncertainty } else { 0.0 };
            let (min_p, max_p) = (
                surf.rational_boundary_is_point(radial, bounds[0][radial], ptol),
                surf.rational_boundary_is_point(radial, bounds[1][radial], ptol),
            );
            let roundoff = 8.0 * EPS * (surf.point(bounds[0]).norm() + surf.point(bounds[1]).norm());
            if !periodic[angular] && (min_p || max_p)
                && surf.rational_boundary_is_point(radial, bounds[0][radial], roundoff)
                && surf.rational_boundary_is_point(radial, bounds[1][radial], roundoff)
            {
                return Some(SplineChart::Lens { radial, bounds });
            }
            if min_p == max_p { return None; }
            let (mut origin, mut scale) = (bounds[0], bounds[1] - bounds[0]);
            if max_p { origin[radial] = bounds[1][radial]; scale[radial] = -scale[radial]; }
            if !periodic[angular] { scale[angular] *= 2.0; }
            Some(SplineChart::Polar { angular, origin, scale, bounds })
        }).unwrap_or_else(|| SplineChart::Cartesian {
            v_scale: surf.v_parameter_scale(),
            periods: [0, 1].map(|ax| periodic[ax].then_some(bounds[1][ax] - bounds[0][ax])),
        })
    }

    pub fn prepare(self, verts: &[Vertex], boundary_edges: &[(usize, usize)], same_sense: bool, uncertainty: f64, has_seam: bool) -> Result<PreparedSurface, Error> {
        let chart = match &self {
            Self::Plane { .. } | Self::Cone { .. } => FaceChart::Direct,
            Self::Cylinder { mat_i, radius, .. } => {
                if verts.is_empty() { return Err(Error::InvalidGeometry("surface has no vertices")); }
                let (mut z_min, mut z_max) = (f64::INFINITY, f64::NEG_INFINITY);
                for v in verts {
                    let z = (mat_i * DVec4::new(v.pos.x, v.pos.y, v.pos.z, 1.0)).z;
                    z_min = z_min.min(z); z_max = z_max.max(z);
                }
                FaceChart::Cylinder { z_min, axial_scale: (z_max - z_min).max(*radius) }
            }
            Self::Sphere { location, .. } => {
                if verts.is_empty() { return Err(Error::InvalidGeometry("surface has no vertices")); }
                let points: Vec<_> = verts.iter()
                    .map(|v| (v.pos - location).try_normalize(0.0).ok_or(Error::InvalidGeometry("sphere boundary at center")))
                    .collect::<Result<_, _>>()?;
                let oriented: Vec<_> = boundary_edges.iter().map(|&(a, b)| if same_sense { (a, b) } else { (b, a) }).collect();
                let center = sphere_chart(&points, &oriented)?;
                let (mat, mat_i) = Self::rigid_pair(Self::fallback_perp(center), center, *location, "sphere transform")?;
                FaceChart::Sphere { mat, mat_i }
            }
            Self::Torus { mat_i, major_radius: maj, minor_radius: min, .. } => {
                if verts.is_empty() { return Err(Error::InvalidGeometry("surface has no vertices")); }
                let angles: Vec<_> = verts.iter().map(|v| torus_angles(*mat_i, v.pos, *maj)).collect::<Result<_, _>>()?;
                let arcs = [0, 1].map(|ax| {
                    let mut c: Vec<_> = angles.iter().map(|p| p[ax]).collect();
                    smallest_circular_arc(&mut c)
                });
                let polar_major = arcs[0].1 >= arcs[1].1;
                if maj > min {
                    let canon: Vec<_> = angles.iter().map(|p| (p[0].rem_euclid(2.0 * PI), p[1].rem_euclid(2.0 * PI))).collect();
                    let mut trims = boundary_edges.to_vec();
                    crate::triangulate::cancel_retraced_edges(&canon, &mut trims);
                    let scale = DVec2::new(*maj, -*min);
                    [polar_major, !polar_major].iter().copied().find_map(|pm| {
                        torus_cut(&angles, &trims, same_sense, pm).map(|cut| FaceChart::TorusUV {
                            periodic: Some(usize::from(!pm)), cuts: DVec2::repeat(cut), scale,
                        })
                    }).or_else(|| {
                        Some(FaceChart::TorusUV {
                            periodic: None,
                            cuts: DVec2::new(torus_cut(&angles, &trims, !same_sense, false)?, torus_cut(&angles, &trims, !same_sense, true)?),
                            scale,
                        })
                    }).ok_or(Error::CouldNotLower)?
                } else {
                    let (start, span) = arcs[usize::from(polar_major)];
                    FaceChart::TorusPolar { polar_major, radial_start: (start - (2.0 * PI - span) * 0.5).rem_euclid(2.0 * PI) }
                }
            }
            Self::Nurbs { surf } => FaceChart::Spline(Self::spline_chart(surf, uncertainty, has_seam)),
        };
        Ok(PreparedSurface { surface: self, chart, uncertainty })
    }
}

impl PreparedSurface {
    #[inline] pub fn is_plane(&self) -> bool { matches!(self.surface, Surface::Plane { .. }) }
    #[inline] pub(crate) fn is_spline(&self) -> bool { matches!(self.chart, FaceChart::Spline(_)) }
    #[inline] pub fn needs_refinement(&self) -> bool { !matches!(self.chart, FaceChart::Direct) }

    fn wrap_raw(surf: &NurbsSurface, r: DVec2, open: [bool; 2]) -> DVec2 {
        let wrap = |v: f64, lo: f64, hi: f64, o: bool| if o { v.clamp(lo, hi) } else { lo + (v - lo).rem_euclid(hi - lo) };
        DVec2::new(wrap(r.x, surf.min_u(), surf.max_u(), open[0]), wrap(r.y, surf.min_v(), surf.max_v(), open[1]))
    }

    fn spline_raw(surf: &NurbsSurface, chart: &SplineChart, mapped: DVec2) -> Option<DVec2> {
        let p = chart.raw_periods();
        chart.raw(mapped).map(|r| Self::wrap_raw(surf, r, [p[0].is_none(), p[1].is_none()]))
    }

    pub fn lower_point(&self, p: DVec3) -> Result<DVec2, Error> {
        let p4 = DVec4::new(p.x, p.y, p.z, 1.0);
        match (&self.surface, &self.chart) {
            (Surface::Plane { coordinates, orientation, .. }, FaceChart::Direct) => Ok(DVec2::new(p[coordinates[0]], p[coordinates[1]] * orientation)),
            (Surface::Cone { mat_i, .. }, FaceChart::Direct) => { let xy = (mat_i * p4).xy(); Ok(DVec2::new(-xy.x, xy.y)) }
            (Surface::Cylinder { mat_i, .. }, FaceChart::Cylinder { z_min, axial_scale }) => {
                if *axial_scale <= 0.0 { return Err(Error::InvalidGeometry("cylinder has zero height")); }
                let q = mat_i * p4;
                let s = 1.0 / (1.0 + (q.z - z_min) / axial_scale);
                Ok(DVec2::new(q.x * s, q.y * s))
            }
            (Surface::Sphere { radius, .. }, FaceChart::Sphere { mat_i, .. }) => {
                let q = (mat_i * p4).xyz() / *radius;
                let (yz, r) = (q.yz(), q.yz().norm());
                Ok(if r < EPS { yz } else { yz * (r.atan2(q.x) / r) })
            }
            (Surface::Torus { mat_i, major_radius, .. }, FaceChart::TorusUV { periodic, cuts, scale }) => {
                let [u, v] = torus_angles(*mat_i, p, *major_radius)?;
                let mut raw = DVec2::new(u, v);
                match *periodic {
                    Some(ax) => raw[1 - ax] = unwrap_from(raw[1 - ax], cuts[0]),
                    None => raw = DVec2::new(unwrap_from(u, cuts.x), unwrap_from(v, cuts.y)),
                }
                Ok(raw.component_mul(scale))
            }
            (Surface::Torus { mat_i, major_radius: maj, minor_radius: min, .. }, FaceChart::TorusPolar { polar_major, radial_start }) => {
                if maj.abs() < EPS || min.abs() < EPS { return Err(Error::InvalidGeometry("torus has a zero radius")); }
                let [u, v] = torus_angles(*mat_i, p, *maj)?;
                let (pa, ra, base, rscale) = if *polar_major { (u, v, maj.abs(), min.abs()) } else { (v, u, min.abs(), maj.abs()) };
                let r = base + (unwrap_from(ra, *radial_start) - radial_start) * rscale;
                Ok(DVec2::new(r * pa.cos(), r * pa.sin() * if *polar_major { 1.0 } else { -1.0 }))
            }
            (Surface::Nurbs { surf }, FaceChart::Spline(chart)) => {
                Ok(chart.lower(surf.uv_from_point(p).ok_or(Error::CouldNotLower)?))
            }
            _ => unreachable!(),
        }
    }

    pub fn lower_verts(&self, verts: &[Vertex]) -> Result<Vec<(f64, f64)>, Error> {
        let name = match self.surface {
            Surface::Cylinder { .. } => "lower:Cylinder", Surface::Plane { .. } => "lower:Plane",
            Surface::Cone { .. } => "lower:Cone", Surface::Nurbs { .. } => "lower:NURBS",
            Surface::Sphere { .. } => "lower:Sphere", Surface::Torus { .. } => "lower:Torus",
        };
        crate::timing::time(name, || {
            let lower = |v: &Vertex| self.lower_point(v.pos).map(|p| (p.x, p.y));
            #[cfg(feature = "rayon")]
            if matches!(self.surface, Surface::Nurbs { .. }) && verts.len() >= 16 {
                return verts.par_iter().map(lower).collect::<Vec<_>>().into_iter().collect();
            }
            verts.iter().map(lower).collect()
        })
    }

    pub fn continue_trims(&self, pts: &mut [(f64, f64)], verts: &[Vertex], edges: &[(usize, usize)], tol: f64) {
        let (Surface::Nurbs { surf }, FaceChart::Spline(chart)) = (&self.surface, &self.chart) else { return };
        let mut anchored = vec![false; pts.len()];
        let budget = tol + self.uncertainty;
        let rp = chart.raw_periods();
        for &(a, b) in edges {
            anchored[a] = true;
            if anchored[b] { continue; }
            anchored[b] = true;
            let (Some(seed), Some(raw)) = (
                Self::spline_raw(surf, chart, DVec2::new(pts[a].0, pts[a].1)),
                Self::spline_raw(surf, chart, DVec2::new(pts[b].0, pts[b].1)),
            ) else { continue };
            let (start, p) = (verts[a].pos, verts[b].pos);
            let chord = p - start;
            let len2 = chord.norm_squared();
            let exceeds = |mut end: DVec2| {
                for ax in 0..2 { if let Some(per) = rp[ax] { end[ax] = unwrap_near(end[ax], seed[ax], per); } }
                [0.5, 0.25, 0.75].iter().any(|&t| {
                    let q = surf.point(Self::wrap_raw(surf, seed + (end - seed) * t, [rp[0].is_none(), rp[1].is_none()])) - start;
                    let along = if len2 == 0.0 { 0.0 } else { (q.dot(&chord) / len2).clamp(0.0, 1.0) };
                    (q - chord * along).norm() > budget
                })
            };
            if !exceeds(raw) { continue; }
            if let Some(local) = surf.uv_from_point_local(p, seed) {
                let g_gap = surf.derivs_relative_to::<1>(raw, p)[0][0].norm();
                let l_gap = surf.derivs_relative_to::<1>(local, p)[0][0].norm();
                if l_gap <= g_gap.max(self.uncertainty) + 32.0 * EPS * p.norm() && !exceeds(local) {
                    let uv = chart.lower(local);
                    pts[b] = (uv.x, uv.y);
                }
            }
        }
    }

    pub fn mapped_periods(&self) -> [Option<f64>; 2] {
        match &self.chart {
            FaceChart::Spline(c) => c.mapped_periods(),
            FaceChart::TorusUV { periodic: Some(ax), scale, .. } => {
                let mut p = [None, None];
                p[*ax] = Some(2.0 * PI * scale[*ax].abs());
                p
            }
            _ => [None, None],
        }
    }

    pub fn encloses_infinity(&self, pts: &[(f64, f64)], edges: impl Iterator<Item = (usize, usize)>) -> bool {
        if !matches!(self.chart, FaceChart::Cylinder { .. }) { return false; }
        let angle: f64 = edges.map(|(a, b)| {
            let (p, q) = (pts[a], pts[b]);
            (p.0 * q.1 - p.1 * q.0).atan2(p.0 * q.0 + p.1 * q.1)
        }).sum();
        (angle / (2.0 * PI)).round() as i64 % 2 != 0
    }

    pub fn cut_periodic(&self, pts: &mut Vec<(f64, f64)>, edges: &mut Vec<(usize, usize)>, verts: &mut Vec<Vertex>, tol: f64) -> Result<bool, Error> {
        if let FaceChart::TorusUV { periodic: None, cuts, scale } = &self.chart {
            crate::triangulate::cancel_retraced_edges(pts, edges);
            let min = DVec2::new(cuts.x * scale.x, (cuts.y + 2.0 * PI) * scale.y);
            let span = 2.0 * PI * DVec2::new(scale.x, -scale.y);
            let counts = [scale.x - scale.y, -scale.y].map(|r| (2.0 * PI * (r / (2.0 * tol)).sqrt()).ceil().max(3.0) as usize);
            let corners = [min, min + DVec2::new(span.x, 0.0), min + span, min + DVec2::new(0.0, span.y)];
            let start = pts.len();
            for side in 0..4 {
                let (a, b, count) = (corners[side], corners[(side + 1) % 4], counts[side % 2]);
                for i in 0..count {
                    let uv = a + (b - a) * (i as f64 / count as f64);
                    let idx = pts.len();
                    pts.push((uv.x, uv.y));
                    verts.push(Vertex { pos: self.raise(uv).ok_or(Error::CouldNotLower)?, norm: DVec3::zeros(), color: DVec3::zeros() });
                    edges.push((idx, idx + 1));
                }
            }
            edges.last_mut().unwrap().1 = start;
            return Ok(true);
        }
        let (axis, period) = match self.mapped_periods() {
            [Some(p), None] => (0, p),
            [None, Some(p)] => (1, p),
            _ => return Ok(false),
        };
        let radial = 1 - axis;
        if let Surface::Nurbs { surf } = &self.surface {
            let bounds = [[surf.min_u(), surf.max_u()], [surf.min_v(), surf.max_v()]][radial];
            let poles: Vec<_> = bounds.iter().copied().filter(|&b| surf.rational_boundary_is_point(radial, b, self.uncertainty)).map(|b| {
                let mut raw = DVec2::new(surf.min_u(), surf.min_v());
                raw[radial] = b;
                surf.point(raw)
            }).collect();
            if !poles.is_empty() {
                let mut nbr = vec![(None, None); pts.len()];
                for &(a, b) in edges.iter() { nbr[a].1 = Some(b); nbr[b].0 = Some(a); }
                for (i, &(prev, next)) in nbr.iter().enumerate() {
                    let (Some(prev), Some(next)) = (prev, next) else { continue };
                    if poles.iter().any(|&pole| (verts[i].pos - pole).norm() <= self.uncertainty + 64.0 * EPS * pole.norm()) {
                        let a = coord(pts[prev], axis);
                        let mid = (a + unwrap_near(coord(pts[next], axis), a, period)) * 0.5;
                        set_coord(&mut pts[i], axis, mid);
                    }
                }
            }
        }
        let mut angles: Vec<_> = pts.iter().map(|&p| coord(p, axis) * 2.0 * PI / period).collect();
        let (start, span) = smallest_circular_arc(&mut angles);
        let min = (start - (2.0 * PI - span) * 0.5) * period / (2.0 * PI);
        let max = min + period;
        let (mut points, mut vertices, mut divided) = (Vec::new(), Vec::new(), Vec::new());
        let mut indices: FastMap<(u64, u64), usize> = FastMap::default();
        for &(a, b) in edges.iter() {
            let (mut p, mut q) = (DVec2::new(pts[a].0, pts[a].1), DVec2::new(pts[b].0, pts[b].1));
            p[axis] = min + (p[axis] - min).rem_euclid(period);
            q[axis] = unwrap_near(q[axis], p[axis], period);
            let delta = q[axis] - p[axis];
            for shift in [-period, 0.0, period] {
                let s0 = p[axis] + shift;
                let (lo, hi) = if delta == 0.0 {
                    if s0 < min || s0 > max { continue; }
                    (0.0, 1.0)
                } else {
                    let (t0, t1) = ((min - s0) / delta, (max - s0) / delta);
                    (t0.min(t1).max(0.0), t0.max(t1).min(1.0))
                };
                if lo >= hi { continue; }
                let mut ends = [0; 2];
                for (end, t) in [lo, hi].iter().copied().enumerate() {
                    let mut uv = p + (q - p) * t;
                    uv[axis] = (s0 + delta * t).clamp(min, max);
                    if t == 0.0 || t == 1.0 {
                        let src = if t == 0.0 { a } else { b };
                        let at_max = uv[axis] > min + period * 0.5;
                        uv = DVec2::new(pts[src].0, pts[src].1);
                        uv[axis] = min + (uv[axis] - min).rem_euclid(period);
                        if uv[axis] == min && at_max { uv[axis] = max; }
                    } else {
                        uv[axis] = if (uv[axis] - min).abs() < (uv[axis] - max).abs() { min } else { max };
                    }
                    ends[end] = *indices.entry((f64_bits(uv.x), f64_bits(uv.y))).or_insert_with(|| {
                        let idx = points.len();
                        points.push((uv.x, uv.y));
                        vertices.push(Vertex { pos: verts[a].pos + (verts[b].pos - verts[a].pos) * t, ..verts[a] });
                        idx
                    });
                }
                if ends[0] != ends[1] { divided.push((ends[0], ends[1])); }
            }
        }
        let mut odd = vec![false; points.len()];
        for &(a, b) in &divided { odd[a] ^= true; odd[b] ^= true; }
        for side in [min, max] {
            let mut ports: Vec<_> = (0..odd.len()).filter(|&i| odd[i] && coord(points[i], axis) == side).collect();
            ports.sort_by(|&a, &b| coord(points[a], radial).total_cmp(&coord(points[b], radial)));
            if ports.len() % 2 != 0 { return Err(Error::InvalidGeometry("unpaired periodic trim")); }
            for pair in ports.chunks_exact(2) {
                let at = |t| { let mut uv = DVec2::zeros(); uv[axis] = side; uv[radial] = t; uv };
                let (s, e) = (coord(points[pair[0]], radial), coord(points[pair[1]], radial));
                let mut cuts = vec![s];
                if let (Surface::Nurbs { surf }, FaceChart::Spline(chart)) = (&self.surface, &self.chart) {
                    let knots = [&surf.u_knots, &surf.v_knots][radial];
                    cuts.extend((0..knots.len()).map(|i| chart.lower(DVec2::repeat(knots[i]))[radial]).filter(|&t| t > s && t < e));
                }
                cuts.push(e);
                cuts.dedup();
                let mut stack: Vec<_> = cuts.windows(2).map(|w| (w[0], w[1])).rev().collect();
                let mut last = pair[0];
                while let Some((a, b)) = stack.pop() {
                    let (pa, pb) = (self.raise(at(a)).ok_or(Error::CouldNotLower)?, self.raise(at(b)).ok_or(Error::CouldNotLower)?);
                    if [0.25, 0.5, 0.75].iter().any(|&t| self.raise(at(a + (b - a) * t)).map_or(true, |p| (p - (pa + (pb - pa) * t)).norm() > tol)) {
                        let m = a + (b - a) * 0.5;
                        if m == a || m == b { return Err(Error::InvalidGeometry("periodic seam resolution exhausted")); }
                        stack.push((m, b));
                        stack.push((a, m));
                    } else {
                        let next = if b == e { pair[1] } else {
                            let idx = points.len();
                            let uv = at(b);
                            points.push((uv.x, uv.y));
                            vertices.push(Vertex { pos: pb, ..vertices[pair[0]] });
                            idx
                        };
                        divided.push((last, next));
                        last = next;
                    }
                }
            }
        }
        *pts = points; *verts = vertices; *edges = divided;
        Ok(true)
    }

    pub fn unwrap_periodic(&self, pts: &mut [(f64, f64)], edges: &[(usize, usize)], ranges: &[(usize, usize, bool)]) {
        let periods = self.mapped_periods();
        if periods == [None, None] { return; }
        for &(start, end, single) in ranges {
            let n = end.saturating_sub(start);
            if n < 2 || end > edges.len() { continue; }
            let verts: Vec<_> = edges[start..end].iter().map(|e| e.0).collect();
            if verts.iter().any(|&i| i >= pts.len()) { continue; }
            for (ax, period) in periods.iter().copied().enumerate() {
                let Some(period) = period.filter(|p| p.abs() > EPS && p.is_finite()) else { continue };
                let raw: Vec<_> = verts.iter().map(|&i| coord(pts[i], ax)).collect();
                let (mut best, mut b_max, mut b_close, mut b_sum) = (raw.clone(), f64::INFINITY, -1.0, f64::INFINITY);
                for anchor in 0..n {
                    let mut cand = raw.clone();
                    let (mut prev, mut m_jump, mut s_jump) = (anchor, 0.0_f64, 0.0);
                    for step in 1..n {
                        let cur = (anchor + step) % n;
                        cand[cur] = unwrap_near(raw[cur], cand[prev], period);
                        let d = (cand[cur] - cand[prev]).abs();
                        m_jump = m_jump.max(d); s_jump += d * d; prev = cur;
                    }
                    let c_jump = (cand[anchor] - cand[prev]).abs();
                    if m_jump < b_max - 1e-9 || ((m_jump - b_max).abs() <= 1e-9 && (c_jump > b_close + 1e-9 || ((c_jump - b_close).abs() <= 1e-9 && s_jump < b_sum))) {
                        (best, b_max, b_close, b_sum) = (cand, m_jump, c_jump, s_jump);
                    }
                }
                if !(single && b_close > period.abs() * 0.5) {
                    for (&i, v) in verts.iter().zip(best) { set_coord(&mut pts[i], ax, v); }
                }
            }
        }
    }

    pub fn refine_boundary(&self, pts: &mut Vec<(f64, f64)>, edges: &mut Vec<(usize, usize)>, verts: &mut Vec<Vertex>, tol: f64, splits: &mut Vec<[DVec3; 2]>) -> Result<(), Error> {
        if !self.needs_refinement() { return Ok(()); }
        let is_cyl = matches!(self.surface, Surface::Cylinder { .. });
        let mut i = 0;
        while i < edges.len() {
            let (a, b) = edges[i];
            let (pa, pb) = (DVec2::new(pts[a].0, pts[a].1), DVec2::new(pts[b].0, pts[b].1));
            // On a cylinder chart, radial segments map to straight vertical generators.
            if is_cyl && (pa.x * pb.y - pa.y * pb.x).abs() <= 1e-12 * pa.norm() * pb.norm() {
                i += 1; continue;
            }
            let (Some(start), Some(end)) = (self.raise(pa), self.raise(pb)) else { i += 1; continue };
            let chord = end - start;
            let len2 = chord.norm_squared();
            let needs = [0.5, 0.25, 0.75].iter().any(|&t| {
                self.raise(pa + (pb - pa) * t).is_some_and(|p| {
                    let u = if len2 == 0.0 { 0.0 } else { ((p - start).dot(&chord) / len2).clamp(0.0, 1.0) };
                    (p - start - chord * u).norm() > tol
                })
            });
            if !needs { i += 1; continue; }
            let (va, vb) = (verts[a], verts[b]);
            let pos = (va.pos + vb.pos) * 0.5;
            if pos == va.pos || pos == vb.pos || pts.len() >= 1_000_000 {
                return Err(Error::InvalidGeometry("boundary chart approximation did not converge"));
            }
            let mut uv = self.lower_point(pos)?;
            for (ax, &per) in self.mapped_periods().iter().enumerate() {
                if let Some(per) = per { uv[ax] = unwrap_near(uv[ax], (pa[ax] + pb[ax]) * 0.5, per); }
            }
            let mid = pts.len();
            pts.push((uv.x, uv.y));
            verts.push(Vertex { pos, norm: DVec3::zeros(), color: va.color });
            edges[i] = (a, mid);
            edges.push((mid, b));
            splits.push([va.pos, vb.pos]);
        }
        Ok(())
    }

    pub fn add_steiner_points(&self, pts: &mut Vec<(f64, f64)>, verts: &mut Vec<Vertex>, tol: f64) {
        let bbox = |pts: &[(f64, f64)]| pts.iter().fold((f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY),
            |(x0, x1, y0, y1), &(x, y)| (x0.min(x), x1.max(x), y0.min(y), y1.max(y)));
        let push = |pts: &mut Vec<(f64, f64)>, verts: &mut Vec<Vertex>, uv: DVec2, pos: DVec3| {
            pts.push((uv.x, uv.y));
            verts.push(Vertex { pos, norm: DVec3::zeros(), color: DVec3::zeros() });
        };
        let add_grid = |pts: &mut Vec<(f64, f64)>, verts: &mut Vec<Vertex>, segs: &dyn Fn(usize, f64) -> f64| {
            let (x0, x1, y0, y1) = bbox(pts);
            let (min, span) = (DVec2::new(x0, y0), DVec2::new(x1 - x0, y1 - y0));
            let counts = [0, 1].map(|ax| segs(ax, span[ax]).ceil() as usize);
            for i in 1..counts[0] {
                for j in 1..counts[1] {
                    let uv = min + span.component_mul(&DVec2::new(i as f64 / counts[0] as f64, j as f64 / counts[1] as f64));
                    if let Some(pos) = self.raise(uv) { push(pts, verts, uv, pos); }
                }
            }
        };
        match (&self.surface, &self.chart) {
            (Surface::Nurbs { surf }, FaceChart::Spline(chart)) => {
                let (us, vs) = (surf.seed_parameters(0, tol), surf.seed_parameters(1, tol));
                let ((x0, x1, y0, y1), mp) = (bbox(pts), chart.mapped_periods());
                for &u in &us {
                    for &v in &vs {
                        let raw = DVec2::new(u, v);
                        let mut p = chart.lower(raw);
                        for ax in 0..2 { if let Some(per) = mp[ax] { let lo = [x0, y0][ax]; p[ax] = lo + (p[ax] - lo).rem_euclid(per); } }
                        if p.x >= x0 && p.x <= x1 && p.y >= y0 && p.y <= y1 { push(pts, verts, p, surf.point(raw)); }
                    }
                }
            }
            (Surface::Torus { major_radius, minor_radius, .. }, FaceChart::TorusPolar { polar_major, .. }) => {
                let (maj, min) = (major_radius.abs(), minor_radius.abs());
                let (rscale, [ang_r, rad_r]) = if *polar_major { (min, [maj + min, min]) } else { (maj, [min, maj + min]) };
                let (mut rmin, mut rmax, mut angles) = (f64::INFINITY, f64::NEG_INFINITY, Vec::with_capacity(pts.len()));
                for &(x, y) in pts.iter() {
                    let (r, a) = (x.hypot(y), y.atan2(x));
                    if r.is_finite() && a.is_finite() { rmin = rmin.min(r); rmax = rmax.max(r); angles.push(a); }
                }
                if angles.is_empty() || rmax - rmin <= EPS { return; }
                let (a_start, m_span) = smallest_circular_arc(&mut angles);
                let full = m_span > 1.5 * PI;
                let a_span = if full { 2.0 * PI } else { m_span };
                if a_span <= EPS { return; }
                let (r_segs, a_segs) = ((((rmax - rmin) / rscale) / chord_angle(rad_r, tol)).ceil() as usize, (a_span / chord_angle(ang_r, tol)).ceil() as usize);
                let a_cnt = if full { a_segs } else { a_segs.saturating_sub(1) };
                for ri in 1..r_segs {
                    let r = rmin + (rmax - rmin) * (ri as f64 / r_segs as f64);
                    for ai in 0..a_cnt {
                        let a = a_start + a_span * if full { (ai as f64 + 0.5) / a_cnt as f64 } else { (ai as f64 + 1.0) / (a_cnt + 1) as f64 };
                        let uv = DVec2::new(r * a.cos(), r * a.sin());
                        if let Some(pos) = self.raise(uv) { push(pts, verts, uv, pos); }
                    }
                }
            }
            (_, FaceChart::TorusUV { scale, .. }) => {
                let radii = [scale.x.abs() + scale.y.abs(), scale.y.abs()];
                add_grid(pts, verts, &|ax, span| span / scale[ax].abs() / chord_angle(radii[ax], tol));
            }
            (Surface::Sphere { radius, .. }, _) => add_grid(pts, verts, &|_, span| span / chord_angle(radius.abs(), tol)),
            _ => {}
        }
    }

    pub fn raise(&self, uv: DVec2) -> Option<DVec3> {
        let torus_pt = |mat: &DMat4, maj: f64, min: f64, u: f64, v: f64| {
            let r = maj + min * v.cos();
            (mat * DVec4::new(min * v.sin(), r * u.sin(), r * u.cos(), 1.0)).xyz()
        };
        match (&self.surface, &self.chart) {
            (Surface::Torus { mat, major_radius: maj, minor_radius: min, .. }, FaceChart::TorusUV { scale, .. }) => {
                let raw = uv.component_div(scale);
                Some(torus_pt(mat, *maj, *min, raw.x, raw.y))
            }
            (Surface::Cylinder { mat, radius, .. }, FaceChart::Cylinder { z_min, axial_scale }) => {
                let r = uv.norm();
                if r == 0.0 { return None; }
                let xy = uv * (*radius / r);
                Some((mat * DVec4::new(xy.x, xy.y, z_min + (radius / r - 1.0) * axial_scale, 1.0)).xyz())
            }
            (Surface::Sphere { radius, .. }, FaceChart::Sphere { mat, .. }) => {
                let ang = uv.norm();
                if ang > PI { return None; }
                let p = if ang < EPS { DVec3::new(*radius, 0.0, 0.0) } else { let yz = uv * (ang.sin() / ang); DVec3::new(ang.cos(), yz.x, yz.y) * *radius };
                Some((mat * DVec4::new(p.x, p.y, p.z, 1.0)).xyz())
            }
            (Surface::Nurbs { surf }, FaceChart::Spline(chart)) => Self::spline_raw(surf, chart, uv).map(|raw| surf.point(raw)),
            (Surface::Torus { mat, major_radius: maj, minor_radius: min, .. }, FaceChart::TorusPolar { polar_major, radial_start }) => {
                if maj.abs() < EPS || min.abs() < EPS { return None; }
                let pa = (if *polar_major { uv.y } else { -uv.y }).atan2(uv.x);
                let (u, v) = if *polar_major { (pa, *radial_start + (uv.norm() - maj.abs()) / min.abs()) } else { (*radial_start + (uv.norm() - min.abs()) / maj.abs(), pa) };
                Some(torus_pt(mat, *maj, *min, u, v))
            }
            _ => None,
        }
    }

    /// Analytic 3D surface deviation test; avoids `raise(uv)` and `normal()` for Sphere, Cylinder, and Torus.
    #[inline]
    pub fn exceeds_tolerance(&self, point: DVec3, uv: DVec2, tol: f64) -> bool {
        match (&self.surface, &self.chart) {
            (Surface::Sphere { location, radius }, _) => ((point - location).norm() - radius.abs()).abs() > tol,
            (Surface::Cylinder { mat_i, radius, .. }, _) => {
                let q = mat_i * DVec4::new(point.x, point.y, point.z, 1.0);
                (q.x.hypot(q.y) - radius.abs()).abs() > tol
            }
            (Surface::Torus { mat_i, major_radius: maj, minor_radius: min, .. }, _) => {
                let p = (mat_i * DVec4::new(point.x, point.y, point.z, 1.0)).xyz();
                let r = p.y.hypot(p.z);
                let lim = (-maj / min).clamp(-1.0, 1.0).acos();
                let ang = p.x.atan2(r - maj).clamp(-lim, lim);
                (r - maj - min * ang.cos()).hypot(p.x - min * ang.sin()) > tol
            }
            (Surface::Nurbs { surf }, FaceChart::Spline(chart)) => {
                Self::spline_raw(surf, chart, uv).map_or(true, |raw| !surf.within_tolerance_near(point, raw, tol))
            }
            _ => false,
        }
    }

    pub fn normal(&self, p: DVec3, uv: DVec2) -> DVec3 {
        let p4 = DVec4::new(p.x, p.y, p.z, 1.0);
        match (&self.surface, &self.chart) {
            (Surface::Plane { normal, .. }, FaceChart::Direct) => *normal,
            (Surface::Cone { mat, mat_i, angle }, FaceChart::Direct) => {
                let Some(xy) = (mat_i * p4).xy().try_normalize(EPS) else { return DVec3::zeros() };
                (mat * DVec4::new(xy.x * angle.cos(), xy.y * angle.cos(), -angle.sin(), 0.0)).xyz()
            }
            (Surface::Sphere { location, .. }, FaceChart::Sphere { .. }) => (p - location).normalize(),
            (Surface::Cylinder { mat, mat_i, .. }, FaceChart::Cylinder { .. }) => {
                let q = mat_i * p4;
                (mat * DVec3::new(q.x, q.y, 0.0).normalize().to_homogeneous()).xyz()
            }
            (Surface::Torus { mat, mat_i, major_radius, .. }, _) => {
                let q = (mat_i * p4).xyz();
                let a = q.y.atan2(q.z);
                (mat * (q - DVec3::new(0.0, a.sin(), a.cos()) * *major_radius).normalize().to_homogeneous()).xyz()
            }
            (Surface::Nurbs { surf }, FaceChart::Spline(chart)) => {
                let Some(raw) = Self::spline_raw(surf, chart, uv) else { return DVec3::zeros() };
                let try_n = |q: DVec2| {
                    let d = surf.derivs::<2>(q);
                    let n = d[1][0].cross(&d[0][1]);
                    (n.norm_squared() > 1e-20).then(|| n.normalize())
                };
                if let Some(n) = try_n(raw) { return n; }
                let (du, dv) = ((surf.max_u() - surf.min_u()) * 1e-3, (surf.max_v() - surf.min_v()) * 1e-3);
                for delta in [DVec2::new(-du, 0.0), DVec2::new(du, 0.0), DVec2::new(0.0, -dv), DVec2::new(0.0, dv)] {
                    if let Some(n) = try_n(Self::wrap_raw(surf, raw + delta, [surf.u_open, surf.v_open])) { return n; }
                }
                DVec3::zeros()
            }
            _ => unreachable!(),
        }
    }
}

fn coord(p: (f64, f64), ax: usize) -> f64 { if ax == 0 { p.0 } else { p.1 } }
fn set_coord(p: &mut (f64, f64), ax: usize, v: f64) { if ax == 0 { p.0 = v; } else { p.1 = v; } }
fn f64_bits(v: f64) -> u64 { if v == 0.0 { 0 } else { v.to_bits() } }
fn unwrap_from(angle: f64, start: f64) -> f64 { let a = angle.rem_euclid(2.0 * PI); if a + 1e-12 < start { a + 2.0 * PI } else { a } }
fn unwrap_near(val: f64, reference: f64, period: f64) -> f64 {
    if period.abs() <= EPS || !period.is_finite() { val } else { val + ((reference - val) / period).round() * period }
}

fn torus_angles(mat_i: DMat4, pt: DVec3, major: f64) -> Result<[f64; 2], Error> {
    let p = (mat_i * DVec4::new(pt.x, pt.y, pt.z, 1.0)).xyz();
    let (u, v) = (p.y.atan2(p.z), p.x.atan2(p.y.hypot(p.z) - major));
    if u.is_finite() && v.is_finite() { Ok([u, v]) } else { Err(Error::InvalidGeometry("non-finite torus angle")) }
}

fn smallest_circular_arc(angles: &mut [f64]) -> (f64, f64) {
    if angles.is_empty() { return (0.0, 0.0); }
    let period = 2.0 * PI;
    for a in angles.iter_mut() { *a = a.rem_euclid(period); }
    angles.sort_by(f64::total_cmp);
    let (mut best_gap, mut start) = (-1.0, angles[0]);
    for i in 0..angles.len() {
        let next = if i + 1 < angles.len() { angles[i + 1] } else { angles[0] + period };
        let gap = next - angles[i];
        if gap > best_gap { best_gap = gap; start = angles[(i + 1) % angles.len()]; }
    }
    (start, (period - best_gap).max(0.0))
}

fn torus_cut(angles: &[[f64; 2]], edges: &[(usize, usize)], same_sense: bool, polar_major: bool) -> Option<f64> {
    let period = 2.0 * PI;
    let (polar, radial) = (usize::from(!polar_major), usize::from(polar_major));
    let mut coords: Vec<_> = angles.iter().map(|p| p[radial].rem_euclid(period)).collect();
    coords.sort_by(f64::total_cmp);
    coords.dedup();
    let mut gaps: Vec<_> = (0..coords.len()).map(|i| {
        let next = coords[(i + 1) % coords.len()];
        let gap = next + if i + 1 == coords.len() { period } else { 0.0 } - coords[i];
        (gap, (next - gap * 0.5).rem_euclid(period))
    }).collect();
    gaps.sort_by(|a, b| b.0.total_cmp(&a.0));
    let orient = if same_sense == polar_major { 1.0 } else { -1.0 };
    let roundoff = 32.0 * EPS * period * period * edges.len() as f64;
    gaps.into_iter().find_map(|(_, cut)| {
        let mut area = 0.0;
        for &(a, b) in edges {
            let (ar, br) = ((angles[a][radial] - cut).rem_euclid(period), (angles[b][radial] - cut).rem_euclid(period));
            if (br - ar).abs() >= PI || ar == 0.0 || br == 0.0 { return None; }
            area += (ar + br) * 0.5 * ((angles[b][polar] - angles[a][polar] + PI).rem_euclid(period) - PI);
        }
        (orient * area > roundoff).then_some(cut.rem_euclid(period))
    })
}

fn sphere_chart(points: &[DVec3], edges: &[(usize, usize)]) -> Result<DVec3, Error> {
    let ang_dist = |a: DVec3, b: DVec3| a.cross(&b).norm().atan2(a.dot(&b));
    let arc_dist = |p: DVec3, a: DVec3, b: DVec3| -> Result<f64, Error> {
        let cross = a.cross(&b);
        let cn = cross.norm();
        if cn <= 32.0 * EPS {
            return if a.dot(&b) < 0.0 { Err(Error::InvalidGeometry("ambiguous antipodal spherical edge")) } else { Ok(ang_dist(p, a)) };
        }
        let n = cross / cn;
        let mut dist = ang_dist(p, a).min(ang_dist(p, b));
        if let Some(proj) = (p - n * p.dot(&n)).try_normalize(32.0 * EPS) {
            let arc = cn.atan2(a.dot(&b));
            for cand in [proj, -proj] {
                if ang_dist(a, cand) <= arc && ang_dist(cand, b) <= arc { dist = dist.min(ang_dist(p, cand)); }
            }
        }
        Ok(dist)
    };
    let eval_cand = |q: DVec3| -> Result<Option<f64>, Error> {
        let (mut sum, mut mag) = (0.0, 0.0);
        for &(i, j) in edges {
            let (a, b) = (points[i], points[j]);
            let term = 2.0 * q.dot(&a.cross(&b)).atan2(1.0 + q.dot(&a) + a.dot(&b) + b.dot(&q));
            sum += term; mag += term.abs();
        }
        if sum <= 64.0 * EPS * (mag + edges.len() as f64 * PI) { return Ok(None); }
        let mut clr = PI;
        for &(u, v) in edges { clr = clr.min(arc_dist(-q, points[u], points[v])?); }
        Ok(clr.is_finite().then_some(clr))
    };

    // Validate edge indices & antipodal edges once, and accumulate mean direction for fast-path.
    let mut mean = DVec3::zeros();
    for &(i, j) in edges {
        let (a, b) = (*points.get(i).ok_or(Error::InvalidGeometry("boundary edge index"))?, *points.get(j).ok_or(Error::InvalidGeometry("boundary edge index"))?);
        if (a + b).norm() <= 32.0 * EPS { return Err(Error::InvalidGeometry("ambiguous antipodal spherical edge")); }
        mean += a;
    }
    let mut best: Option<(f64, DVec3)> = None;
    let try_q = |q: DVec3, best: &mut Option<(f64, DVec3)>| -> Result<(), Error> {
        if let Some(clr) = eval_cand(q)? {
            if best.map_or(true, |(c, _)| clr > c) { *best = Some((clr, q)); }
        }
        Ok(())
    };
    if let Some(m) = mean.try_normalize(32.0 * EPS) {
        try_q(m, &mut best)?;
        try_q(-m, &mut best)?;
    }
    for q in [DVec3::x(), -DVec3::x(), DVec3::y(), -DVec3::y(), DVec3::z(), -DVec3::z()] {
        try_q(q, &mut best)?;
    }
    if best.map_or(true, |(c, _)| c < 1.0) {
        let stride = (edges.len() / 16).max(1);
        for &(i, j) in edges.iter().step_by(stride) {
            let (a, b) = (points[i], points[j]);
            let mid = (a + b).normalize();
            try_q(mid, &mut best)?;
            try_q(-mid, &mut best)?;
            let cn = a.cross(&b).norm();
            if cn > 32.0 * EPS {
                let n = a.cross(&b) / cn;
                for q in [n, -n, (n + mid).normalize(), (n - mid).normalize(), (-n + mid).normalize(), (-n - mid).normalize()] {
                    try_q(q, &mut best)?;
                }
            }
        }
    }
    best.filter(|&(c, _)| c > 64.0 * EPS * (edges.len() as f64 + 1.0)).map(|(_, q)| q).ok_or(Error::CouldNotLower)
}
