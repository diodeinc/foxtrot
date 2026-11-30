use smallvec::{smallvec, SmallVec};
use std::mem::swap;

pub type VecF = SmallVec<[f64; 8]>;

#[derive(Debug, Clone)]
pub struct KnotVector {
    knots: VecF,
    p: usize,
}

impl KnotVector {
    pub fn from_multiplicities(p: usize, knots: &[f64], multiplicities: &[usize]) -> Self {
        assert_eq!(knots.len(), multiplicities.len());
        let knots = knots.iter().zip(multiplicities).flat_map(|(&k, &m)| std::iter::repeat(k).take(m)).collect();
        Self { knots, p }
    }

    pub fn degree(&self) -> usize { self.p }
    pub fn len(&self) -> usize { self.knots.len() }
    pub fn min_t(&self) -> f64 { self.knots[self.p] }
    pub fn max_t(&self) -> f64 { self.knots[self.knots.len() - 1 - self.p] }

    pub fn active_spans(&self) -> impl Iterator<Item = usize> + '_ {
        (self.p..self.len() - 1 - self.p).filter(move |&i| self.knots[i] < self.knots[i + 1])
    }

    /// Piegl & Tiller Algorithm A2.1.
    pub fn find_span(&self, u: f64) -> usize {
        let n = self.len() - self.p - 2;
        if u >= self.knots[n + 1] { return n; }
        if u <= self.knots[self.p] { return self.p; }
        let (mut lo, mut hi) = (self.p, n + 1);
        let mut mid = (lo + hi) / 2;
        while u < self.knots[mid] || u >= self.knots[mid + 1] {
            if u < self.knots[mid] { hi = mid; } else { lo = mid; }
            mid = (lo + hi) / 2;
        }
        mid
    }

    pub fn spans_at(&self, u: f64) -> impl Iterator<Item = usize> + '_ {
        let right = self.find_span(u);
        let left = (self.knots[right] == u).then(|| (self.p..right).rev().find(|&i| self.knots[i] < u)).flatten();
        std::iter::once(right).chain(left)
    }

    /// Piegl & Tiller Algorithm A2.2.
    pub fn basis_funs_for_span(&self, i: usize, u: f64) -> VecF {
        match self.p {
            1 => self.basis_pos::<1>(i, u),
            2 => self.basis_pos::<2>(i, u),
            3 => self.basis_pos::<3>(i, u),
            _ => self.basis_pos::<0>(i, u),
        }
    }

    fn basis_pos<const P: usize>(&self, i: usize, u: f64) -> VecF {
        let p = if P == 0 { self.p } else { P };
        let k = self.knots.as_slice();
        let (mut n, mut left, mut right): (VecF, VecF, VecF) = (smallvec![0.0; p + 1], smallvec![0.0; p + 1], smallvec![0.0; p + 1]);
        n[0] = 1.0;
        for j in 1..=p {
            left[j] = u - k[i + 1 - j];
            right[j] = k[i + j] - u;
            let mut saved = 0.0;
            for r in 0..j {
                let tmp = n[r] / (right[r + 1] + left[j - r]);
                n[r] = saved + right[r + 1] * tmp;
                saved = left[j - r] * tmp;
            }
            n[j] = saved;
        }
        n
    }

    /// Piegl & Tiller Algorithm A2.3 (row-major: `ders[k * (p + 1) + j]`).
    pub fn basis_funs_derivs_for_span(&self, i: usize, u: f64, order: usize) -> SmallVec<[f64; 64]> {
        if order == 0 { return self.basis_funs_for_span(i, u).into_iter().collect(); }
        match (self.p, order) {
            (1, 1) => self.basis_derivs::<1, 1>(i, u, 1),
            (2, 1) => self.basis_derivs::<2, 1>(i, u, 1),
            (2, 2) => self.basis_derivs::<2, 2>(i, u, 2),
            (3, 1) => self.basis_derivs::<3, 1>(i, u, 1),
            (3, 2) => self.basis_derivs::<3, 2>(i, u, 2),
            _ => self.basis_derivs::<0, 0>(i, u, order),
        }
    }

    fn basis_derivs<const P: usize, const N: usize>(&self, i: usize, u: f64, order: usize) -> SmallVec<[f64; 64]> {
        let (p, n) = (if P == 0 { self.p } else { P }, if N == 0 { order } else { N });
        let w = p + 1;
        let mut scratch: SmallVec<[f64; 256]> = smallvec![0.0; w * (w + 4)];
        let (ndu, rest) = scratch.split_at_mut(w * w);
        let (left, rest) = rest.split_at_mut(w);
        let (right, rest) = rest.split_at_mut(w);
        let (a0, a1) = rest.split_at_mut(w);
        let a = [a0, a1];
        let k = self.knots.as_slice();
        let mut ders: SmallVec<[f64; 64]> = smallvec![0.0; w * (n + 1)];

        ndu[0] = 1.0;
        for j in 1..=p {
            left[j] = u - k[i + 1 - j];
            right[j] = k[i + j] - u;
            let mut saved = 0.0;
            for r in 0..j {
                ndu[j * w + r] = right[r + 1] + left[j - r];
                let tmp = ndu[r * w + j - 1] / ndu[j * w + r];
                ndu[r * w + j] = saved + right[r + 1] * tmp;
                saved = left[j - r] * tmp;
            }
            ndu[j * w + j] = saved;
        }
        for j in 0..=p { ders[j] = ndu[j * w + p]; }
        for r in 0..=p {
            let (mut s1, mut s2) = (0, 1);
            a[0][0] = 1.0;
            for kk in 1..=n {
                let mut d = 0.0;
                let (rk, pk) = (r as isize - kk as isize, p as isize - kk as isize);
                if r >= kk {
                    a[s2][0] = a[s1][0] / ndu[(pk + 1) as usize * w + rk as usize];
                    d = a[s2][0] * ndu[rk as usize * w + pk as usize];
                }
                let j1 = if rk >= -1 { 1 } else { (-rk) as usize };
                let j2 = if r as isize - 1 <= pk { kk - 1 } else { p - r };
                for j in j1..=j2 {
                    let rj = (rk + j as isize) as usize;
                    a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[(pk + 1) as usize * w + rj];
                    d += a[s2][j] * ndu[rj * w + pk as usize];
                }
                if r as isize <= pk {
                    a[s2][kk] = -a[s1][kk - 1] / ndu[(pk + 1) as usize * w + r];
                    d += a[s2][kk] * ndu[r * w + pk as usize];
                }
                ders[kk * w + r] = d;
                swap(&mut s1, &mut s2);
            }
        }
        let mut factor = p;
        for kk in 1..=n {
            for j in 0..=p { ders[kk * w + j] *= factor as f64; }
            factor *= p - kk;
        }
        ders
    }
}

impl std::ops::Index<usize> for KnotVector {
    type Output = f64;
    fn index(&self, i: usize) -> &f64 { &self.knots[i] }
}
