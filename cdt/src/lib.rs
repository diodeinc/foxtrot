/*!
Constrained Delaunay triangulation backed by Spade, preserving input vertex indices.

```rust
let pts = vec![(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
assert_eq!(cdt::triangulate_points(&pts).unwrap().len(), 2);
```
*/
#![warn(missing_docs)]

use spade::{handles::FixedVertexHandle, ConstrainedDelaunayTriangulation, Point2, Triangulation as SpadeTriangulation};

type Point = (f64, f64);
type Engine = ConstrainedDelaunayTriangulation<Point2<f64>, (), bool>;

/// Error type for constrained Delaunay triangulation.
#[derive(thiserror::Error, Debug, Eq, PartialEq)]
pub enum Error {
    /// [`Triangulation::step`] called after completion.
    #[error("There are no more points left to triangulate")] NoMorePoints,
    /// Two fixed edges cross.
    #[error("Fixed edges cross each other")] CrossingFixedEdge,
    /// Empty point input.
    #[error("input cannot be empty")] EmptyInput,
    /// Nonfinite coordinates or dynamic range exceeding Spade's predicate bounds.
    #[error("input coordinates are nonfinite or exceed the predicate range")] InvalidInput,
    /// Edge indices out of bounds or degenerate (`src == dst`).
    #[error("edge must index into point array and have different src and dst")] InvalidEdge,
    /// Contour is not closed or has inconsistent boundary parity.
    #[error("contours must be closed")] OpenContour,
    /// Fewer than 3 input points.
    #[error("too few points")] TooFewPoints,
    /// Input points are collinear / have no valid seed triangle.
    #[error("could not find initial seed")] CannotInitialize,
    /// Face traversal did not reach every face.
    #[error("half-edge invariant violation")] HalfEdgeInvariant,
}

/// Triangulates a set of points (convex hull).
pub fn triangulate_points(pts: &[Point]) -> Result<Vec<(usize, usize, usize)>, Error> {
    Ok(Triangulation::build(pts)?.triangles().collect())
}

/// Triangulates closed contours given as vertex index paths.
pub fn triangulate_contours<V>(pts: &[Point], contours: &[V]) -> Result<Vec<(usize, usize, usize)>, Error>
where for<'b> &'b V: IntoIterator<Item = &'b usize> {
    Ok(Triangulation::build_from_contours(pts, contours)?.triangles().collect())
}

/// Triangulates points constrained by closed boundary edges.
pub fn triangulate_with_edges<'a, E>(pts: &[Point], edges: E) -> Result<Vec<(usize, usize, usize)>, Error>
where E: IntoIterator<Item = &'a (usize, usize)> + Copy + Clone {
    Ok(Triangulation::build_with_edges(pts, edges)?.triangles().collect())
}

/// Finds the last non-panicking step and saves a debug SVG.
pub fn save_debug_panic<'a, E>(pts: &[Point], edges: E, filename: &str) -> std::io::Result<()>
where E: IntoIterator<Item = &'a (usize, usize)> + Copy + Clone + std::panic::UnwindSafe {
    let mut safe = 0;
    while std::panic::catch_unwind(move || {
        let mut t = Triangulation::new_with_edges(pts, edges).expect("CDT init");
        for _ in 0..=safe { t.step().expect("step"); }
    }).is_ok() { safe += 1; }
    let mut t = Triangulation::new_with_edges(pts, edges).expect("CDT init");
    for _ in 0..safe { t.step().expect("step"); }
    t.save_debug_svg(filename)
}

/// Incrementally-built constrained Delaunay triangulation.
pub struct Triangulation {
    points: Vec<Point>,
    coordinate_scale: f64,
    edges: Vec<(usize, usize, bool)>,
    engine: Engine,
    input_handles: Vec<FixedVertexHandle>,
    vertex_input: Vec<usize>,
    selected: Vec<bool>,
    next: usize,
    complete: bool,
}

impl Triangulation {
    /// Builds a complete unconstrained triangulation.
    pub fn build(points: &[Point]) -> Result<Self, Error> { let mut t = Self::new(points)?; t.run()?; Ok(t) }
    /// Builds a complete triangulation with fixed boundary edges.
    pub fn build_with_edges<'a, E>(points: &[Point], edges: E) -> Result<Self, Error>
    where E: IntoIterator<Item = &'a (usize, usize)> + Copy { let mut t = Self::new_with_edges(points, edges)?; t.run()?; Ok(t) }
    /// Builds a complete triangulation from closed contours.
    pub fn build_from_contours<V>(points: &[Point], contours: &[V]) -> Result<Self, Error>
    where for<'a> &'a V: IntoIterator<Item = &'a usize> { let mut t = Self::new_from_contours(points, contours)?; t.run()?; Ok(t) }
    /// Creates an incremental unconstrained triangulation.
    pub fn new(points: &[Point]) -> Result<Self, Error> { Self::new_with_edges(points, &[]) }
    /// Creates an incremental triangulation with fixed boundary edges.
    pub fn new_with_edges<'a, E>(points: &[Point], edges: E) -> Result<Self, Error>
    where E: IntoIterator<Item = &'a (usize, usize)> + Copy {
        Self::new_with_constraints(points, edges.into_iter().map(|&(a, b)| (a, b, true)))
    }

    /// Creates an incremental triangulation with tagged constraints `(a, b, is_boundary)`.
    pub fn new_with_constraints<E>(points: &[Point], edges: E) -> Result<Self, Error>
    where E: IntoIterator<Item = (usize, usize, bool)> {
        if points.is_empty() { return Err(Error::EmptyInput); }
        if points.len() < 3 { return Err(Error::TooFewPoints); }
        let (mut min, mut max) = (f64::INFINITY, 0.0_f64);
        for &(x, y) in points {
            for v in [x, y] {
                if !v.is_finite() { return Err(Error::InvalidInput); }
                let a = v.abs();
                if a != 0.0 { min = min.min(a); max = max.max(a); }
            }
        }
        let mut scale = 1.0;
        while min * scale < spade::MIN_ALLOWED_VALUE { scale *= 2.0; }
        while max * scale > spade::MAX_ALLOWED_VALUE { scale *= 0.5; }
        if min * scale < spade::MIN_ALLOWED_VALUE { return Err(Error::InvalidInput); }
        let edges: Vec<_> = edges.into_iter().collect();
        if edges.iter().any(|&(a, b, _)| a >= points.len() || b >= points.len() || a == b) { return Err(Error::InvalidEdge); }
        Ok(Self {
            points: points.iter().map(|&(x, y)| (x * scale, y * scale)).collect(),
            coordinate_scale: scale, edges, engine: Engine::new(),
            input_handles: Vec::with_capacity(points.len()), vertex_input: Vec::with_capacity(points.len()),
            selected: Vec::new(), next: 0, complete: false,
        })
    }

    /// Creates an incremental triangulation from closed contours.
    pub fn new_from_contours<V>(points: &[Point], contours: &[V]) -> Result<Self, Error>
    where for<'a> &'a V: IntoIterator<Item = &'a usize> {
        let mut edges = Vec::new();
        for contour in contours {
            let v: Vec<_> = contour.into_iter().copied().collect();
            if v.len() >= 2 && v.first() != v.last() { return Err(Error::OpenContour); }
            edges.extend(v.windows(2).map(|w| (w[0], w[1])));
        }
        Self::new_with_edges(points, &edges)
    }

    /// Runs all remaining insertion and finalization steps.
    pub fn run(&mut self) -> Result<(), Error> { while !self.complete { self.step()?; } Ok(()) }
    /// Returns whether constraints and face classification are complete.
    pub fn done(&self) -> bool { self.complete }

    /// Advances by one point insertion, or finalizes after all points exist.
    pub fn step(&mut self) -> Result<(), Error> {
        if self.complete { return Err(Error::NoMorePoints); }
        if self.next < self.points.len() {
            let p = self.points[self.next];
            let before = self.engine.num_vertices();
            let h = self.engine.insert(Point2::new(p.0, p.1)).map_err(|_| Error::InvalidInput)?;
            if self.engine.num_vertices() != before { self.vertex_input.push(self.next); }
            self.input_handles.push(h);
            self.next += 1;
            return Ok(());
        }
        if self.engine.num_inner_faces() == 0 { return Err(Error::CannotInitialize); }
        for &(a, b, boundary) in &self.edges {
            let (from, to) = (self.input_handles[a], self.input_handles[b]);
            if from == to { continue; }
            let added = self.engine.try_add_constraint(from, to);
            if added.is_empty() { return Err(Error::CrossingFixedEdge); }
            for edge in added { *self.engine.undirected_edge_data_mut(edge.as_undirected()).data_mut() ^= boundary; }
        }
        let nf = self.engine.num_inner_faces();
        if !self.edges.iter().any(|&(_, _, b)| b) {
            self.selected = vec![true; nf];
        } else {
            let mut state = vec![None; nf + 1];
            state[0] = Some(false);
            let starts: Vec<_> = self.engine.all_faces().map(|f| f.adjacent_edge().expect("noncollinear")).collect();
            let (mut queue, mut cursor) = (Vec::with_capacity(nf + 1), 0);
            queue.push(0usize);
            while cursor < queue.len() {
                let fi = queue[cursor]; cursor += 1;
                let (val, first) = (state[fi].unwrap(), starts[fi]);
                let mut edge = first;
                loop {
                    let other = edge.rev().face().fix().index();
                    let expected = val ^ *edge.as_undirected().data().data();
                    match state[other] {
                        None => { state[other] = Some(expected); queue.push(other); }
                        Some(found) if found != expected => return Err(Error::OpenContour),
                        _ => {}
                    }
                    edge = edge.next();
                    if edge == first { break; }
                }
            }
            if state.iter().any(Option::is_none) { return Err(Error::HalfEdgeInvariant); }
            self.selected = state[1..].iter().map(|v| *v == Some(true)).collect();
        }
        self.complete = true;
        Ok(())
    }

    /// Checks mapping, constraint, and classified-face invariants.
    pub fn check(&self) {
        assert_eq!((self.input_handles.len(), self.vertex_input.len()), (self.next, self.engine.num_vertices()));
        assert!(self.input_handles.iter().all(|h| h.index() < self.engine.num_vertices()));
        if self.complete { assert_eq!(self.selected.len(), self.engine.num_inner_faces()); }
    }

    /// Iterates triangles as counter-clockwise original input indices.
    pub fn triangles(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        self.engine.inner_faces().enumerate().filter_map(move |(i, face)| {
            if self.complete && !self.selected[i] { return None; }
            let v = face.vertices();
            Some((self.vertex_input[v[0].fix().index()], self.vertex_input[v[1].fix().index()], self.vertex_input[v[2].fix().index()]))
        })
    }

    /// Returns whether `point` is covered by an emitted triangle.
    pub fn inside(&self, point: Point) -> bool {
        let p = (point.0 * self.coordinate_scale, point.1 * self.coordinate_scale);
        let cross = |u: Point, v: Point, w: Point| (v.0 - u.0) * (w.1 - u.1) - (v.1 - u.1) * (w.0 - u.0);
        self.triangles().any(|(a, b, c)| {
            let (a, b, c) = (self.points[a], self.points[b], self.points[c]);
            cross(a, b, p) >= 0.0 && cross(b, c, p) >= 0.0 && cross(c, a, p) >= 0.0
        })
    }

    /// Writes the current triangulation to an SVG file.
    pub fn save_svg(&self, filename: &str) -> std::io::Result<()> { std::fs::write(filename, self.to_svg(false)) }
    /// Writes an SVG with pending source constraints highlighted.
    pub fn save_debug_svg(&self, filename: &str) -> std::io::Result<()> { std::fs::write(filename, self.to_svg(true)) }

    /// Renders points, current engine edges, constraints, and selected faces.
    pub fn to_svg(&self, debug: bool) -> String {
        let (x0, x1, y0, y1) = self.points.iter().fold((f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY),
            |(a, b, c, d), &(x, y)| (a.min(x), b.max(x), c.min(y), d.max(y)));
        let s = 800.0 / (x1 - x0).max(y1 - y0).max(1e-30);
        let (x, y) = (|v| (v - x0) * s + 2.0, |v| (y1 - v) * s + 2.0);
        let mut out = String::from(r#"<svg xmlns="http://www.w3.org/2000/svg" width="804" height="804"><rect width="100%" height="100%" fill="black"/>"#);
        for e in self.engine.undirected_edges() {
            let p = e.positions();
            out.push_str(&format!(r#"<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="{}" stroke-width="2"/>"#,
                x(p[0].x), y(p[0].y), x(p[1].x), y(p[1].y), if e.is_constraint_edge() { "white" } else { "red" }));
        }
        if debug && !self.complete {
            for &(a, b, _) in &self.edges {
                let (p, q) = (self.points[a], self.points[b]);
                out.push_str(&format!(r#"<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="lime" stroke-width="2" stroke-dasharray="4"/>"#, x(p.0), y(p.1), x(q.0), y(q.1)));
            }
        }
        for &(px, py) in &self.points[..self.next] { out.push_str(&format!(r#"<circle cx="{}" cy="{}" r="2" fill="pink"/>"#, x(px), y(py))); }
        out.push_str("</svg>");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_scaling_preserves_topology_and_query_units() {
        let pts = [(0., 0.), (4., 0.), (3., 3.), (0., 2.), (1., 1.)];
        let edges = [(0, 1), (1, 2), (2, 3), (3, 0)];
        let tris: Vec<_> = Triangulation::build_with_edges(&pts, &edges).unwrap().triangles().collect();
        for s in [f64::from_bits(1), 2.0_f64.powi(-200), 2.0_f64.powi(1000)] {
            let scaled: Vec<_> = pts.iter().map(|&(x, y)| (x * s, y * s)).collect();
            let t = Triangulation::build_with_edges(&scaled, &edges).unwrap();
            t.check();
            assert_eq!(t.triangles().collect::<Vec<_>>(), tris);
            assert!(t.inside((s, s)) && !t.inside((5.0 * s, s)));
        }
    }

    #[test]
    fn small_components_and_invalid_inputs() {
        let tiny = 2.0_f64.powi(-160);
        let pts = [(0., 0.), (1., 0.), (1., 1.), (0., 1.), (tiny, 0.5)];
        let t = Triangulation::build_with_edges(&pts, &[(0, 1), (1, 2), (2, 3), (3, 0)]).unwrap();
        assert_eq!((t.engine.num_vertices(), t.triangles().count()), (5, 4));
        assert_eq!(t.points[4].0 / t.coordinate_scale, tiny);
        assert_eq!(Triangulation::build(&[(0., 0.), (1e300, 0.), (0., 1e-300)]).err(), Some(Error::InvalidInput));
        for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(Triangulation::build(&[(0., 0.), (1., 0.), (0., v)]).err(), Some(Error::InvalidInput));
        }
    }

    #[test]
    fn holes_duplicates_and_internal_constraints() {
        let p = [(0., 0.), (4., 0.), (4., 4.), (0., 4.), (1., 1.), (3., 1.), (3., 3.), (1., 3.), (2., 0.)];
        let boundary = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4)];
        let internal = [(0, 1), (0, 4), (1, 5), (2, 6), (3, 7), (4, 6)];
        for rev in [false, true] {
            let mut edges: Vec<_> = boundary.iter().map(|&(a, b)| (a, b, true)).chain(internal.iter().map(|&(a, b)| (a, b, false))).collect();
            if rev { edges.reverse(); }
            let mut t = Triangulation::new_with_constraints(&p, edges).unwrap();
            t.run().unwrap();
            assert!(t.inside((0.5, 0.5)) && !t.inside((2., 2.)) && !t.inside((5., 2.)));
            let area: f64 = t.triangles().map(|(a, b, c)| ((p[b].0 - p[a].0) * (p[c].1 - p[a].1) - (p[b].1 - p[a].1) * (p[c].0 - p[a].0)) / 2.).sum();
            assert_eq!((area, t.engine.num_constraints()), (12., 14));
        }
        let d = [(0., 0.), (4., 0.), (4., 4.), (0., 4.), (2., 0.), (4., 4.), (2., 2.)];
        let t = Triangulation::build_with_edges(&d, &[(0, 1), (1, 5), (5, 3), (3, 0)]).unwrap();
        t.check();
        assert!(t.inside((2., 2.)) && t.triangles().all(|(a, b, c)| a < d.len() && b < d.len() && c < d.len()));
    }

    #[test]
    fn duplicate_xor_crossing_open_and_thin_polygons() {
        let sq = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)];
        let dup = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 1), (1, 2), (2, 3), (3, 0)];
        let t = Triangulation::build_with_edges(&sq, &dup).unwrap();
        assert_eq!((t.triangles().count(), t.engine.num_constraints()), (0, 4));
        assert_eq!(Triangulation::build_with_edges(&sq, &[(0, 2), (1, 3)]).err(), Some(Error::CrossingFixedEdge));
        assert_eq!(Triangulation::build_with_edges(&sq, &[(0, 1)]).err(), Some(Error::OpenContour));
        assert_eq!(Triangulation::build(&[(0., 0.), (1., 0.), (2., 0.)]).err(), Some(Error::CannotInitialize));
        let thin = [(1e9, 1e9), (1e9 + 1., 1e9), (1e9 + 1., 1e9 + 1e-5), (1e9, 1e9 + 1e-5)];
        assert_eq!(Triangulation::build_with_edges(&thin, &[(0, 1), (1, 2), (2, 3), (3, 0)]).unwrap().triangles().count(), 2);
    }
}
