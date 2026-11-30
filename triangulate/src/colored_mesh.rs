//! Color- and material-grouped mesh output from STEP tessellation.

use std::convert::TryFrom;
use crate::FastMap;
use crate::mesh::{Mesh, Vertex};
use crate::stats::Stats;
use crate::triangulate::triangulate_with_materials;

/// A collection of per-colour sub-meshes produced from a STEP model.
#[derive(Debug, Clone)]
pub struct TessellatedMesh {
    pub submeshes: Vec<ColoredSubmesh>,
}

/// Authored STEP rendering properties. `None` means unspecified, not zero.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SurfaceMaterial {
    pub opacity: Option<f32>,
    pub diffuse_strength: Option<f32>,
    pub specular_color: Option<[f32; 3]>,
    pub specular_strength: Option<f32>,
    pub shininess: Option<f32>,
}

/// All triangles sharing quantised RGB and the same supported material values.
#[derive(Debug, Clone)]
pub struct ColoredSubmesh {
    pub color: [f32; 4],
    pub material: SurfaceMaterial,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

impl ColoredSubmesh {
    fn new(mut color: [f32; 4], material: SurfaceMaterial) -> Self {
        color[3] = material.opacity.unwrap_or(1.0);
        Self { color, material, positions: Vec::new(), normals: Vec::new(), indices: Vec::new() }
    }

    fn insert_vertex(&mut self, key: usize, idx: usize, v: &Vertex, map: &mut [Option<(usize, u32)>]) -> Result<u32, String> {
        if let Some((ek, ei)) = map[idx] { if ek == key { return Ok(ei); } }
        let i = u32::try_from(self.positions.len()).map_err(|_| "too many vertices for u32 index")?;
        self.positions.push([v.pos.x as f32, v.pos.y as f32, v.pos.z as f32]);
        self.normals.push([v.norm.x as f32, v.norm.y as f32, v.norm.z as f32]);
        if map[idx].is_none() { map[idx] = Some((key, i)); }
        Ok(i)
    }
}

/// Parse and tessellate raw STEP bytes, returning colour-grouped sub-meshes.
pub fn tessellate_step_bytes(step_bytes: &[u8]) -> Result<(TessellatedMesh, Stats), String> {
    let flat = step::step_file::StepFile::strip_flatten(step_bytes).map_err(|e| e.to_string())?;
    let step = step::step_file::StepFile::parse(&flat).map_err(|e| e.to_string())?;
    let (mesh, stats, materials) = triangulate_with_materials(&step);
    let tess = group_mesh(&mesh, materials.into_iter().flat_map(|(n, m)| std::iter::repeat(m).take(n)))?;
    Ok((tess, stats))
}

/// Group an already-triangulated RGB-only `Mesh` with unspecified materials.
pub fn group_mesh_by_color(mesh: &Mesh) -> Result<TessellatedMesh, String> {
    group_mesh(mesh, std::iter::repeat(SurfaceMaterial::default()))
}

fn group_mesh(mesh: &Mesh, mut materials: impl Iterator<Item = SurfaceMaterial>) -> Result<TessellatedMesh, String> {
    let mut buckets: FastMap<MaterialKey, (usize, ColoredSubmesh)> = FastMap::default();
    let mut vertex_indices = vec![None; mesh.verts.len()];
    for tri in &mesh.triangles {
        let [ia, ib, ic] = [tri.verts.x as usize, tri.verts.y as usize, tri.verts.z as usize];
        let get = |i| mesh.verts.get(i).ok_or_else(|| format!("triangle index out of range: {i}"));
        let (va, vb, vc) = (get(ia)?, get(ib)?, get(ic)?);
        let color = triangle_color_key(va, vb, vc);
        let material = materials.next().expect("material for each triangle");
        let next = buckets.len();
        let (bid, bucket) = buckets
            .entry(MaterialKey::new(color, material))
            .or_insert_with(|| (next, ColoredSubmesh::new(color.to_rgba(), material)));
        let (a, b, c) = (
            bucket.insert_vertex(*bid, ia, va, &mut vertex_indices)?,
            bucket.insert_vertex(*bid, ib, vb, &mut vertex_indices)?,
            bucket.insert_vertex(*bid, ic, vc, &mut vertex_indices)?,
        );
        bucket.indices.extend([a, b, c]);
    }
    let mut submeshes: Vec<_> = buckets.into_iter().collect();
    submeshes.sort_by_key(|(key, (_, sub))| (std::cmp::Reverse(sub.indices.len()), *key));
    Ok(TessellatedMesh { submeshes: submeshes.into_iter().map(|(_, (_, s))| s).collect() })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct MaterialKey(ColorKey, [Option<u32>; 7]);

impl MaterialKey {
    fn new(color: ColorKey, m: SurfaceMaterial) -> Self {
        let s = m.specular_color;
        Self(color, [m.opacity, m.diffuse_strength, s.map(|c| c[0]), s.map(|c| c[1]), s.map(|c| c[2]), m.specular_strength, m.shininess]
            .map(|v| v.map(|x| if x == 0.0 { 0 } else { x.to_bits() })))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ColorKey(u8, u8, u8, u8);

impl ColorKey {
    fn from_rgb(c: [f32; 3]) -> Self {
        let u = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        Self(u(c[0]), u(c[1]), u(c[2]), 255)
    }
    fn to_rgba(self) -> [f32; 4] {
        [self.0 as f32 / 255.0, self.1 as f32 / 255.0, self.2 as f32 / 255.0, self.3 as f32 / 255.0]
    }
}

fn triangle_color_key(va: &Vertex, vb: &Vertex, vc: &Vertex) -> ColorKey {
    let k = |v: &Vertex| ColorKey::from_rgb([v.color.x as f32, v.color.y as f32, v.color.z as f32]);
    let (ka, kb, kc) = (k(va), k(vb), k(vc));
    if ka == kb || ka == kc { ka } else if kb == kc { kb } else { ka }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{Triangle, Vertex};
    use nalgebra_glm::{DVec3, U32Vec3};

    fn v(p: [f64; 3], c: [f64; 3]) -> Vertex {
        Vertex { pos: DVec3::from(p), norm: DVec3::new(0.0, 0.0, 1.0), color: DVec3::from(c) }
    }

    #[test]
    fn groups_by_color_and_material_deterministically() {
        let mesh = Mesh {
            verts: vec![
                v([0., 0., 0.], [1., 0., 0.]), v([1., 0., 0.], [1., 0., 0.]), v([0., 1., 0.], [1., 0., 0.]),
                v([1., 1., 0.], [0., 0., 1.]), v([2., 0., 0.], [0., 0., 1.]), v([2., 1., 0.], [0., 0., 1.]),
                v([3., 0., 0.], [0., 0., 1.]),
            ],
            triangles: vec![
                Triangle { verts: U32Vec3::new(0, 1, 2) },
                Triangle { verts: U32Vec3::new(3, 4, 5) },
                Triangle { verts: U32Vec3::new(4, 6, 5) },
            ],
        };
        let tess = group_mesh_by_color(&mesh).unwrap();
        assert_eq!(tess.submeshes.len(), 2);
        assert_eq!((tess.submeshes[0].indices.len(), tess.submeshes[0].positions.len()), (6, 4));
        assert_eq!(tess.submeshes[0].color, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(tess.submeshes[1].color, [1.0, 0.0, 0.0, 1.0]);
        assert!(group_mesh_by_color(&Mesh::default()).unwrap().submeshes.is_empty());
    }

    #[test]
    fn shared_vertex_across_buckets_and_invalid_index() {
        let mesh = Mesh {
            verts: vec![
                v([0., 0., 0.], [1., 0., 0.]), v([1., 0., 0.], [1., 0., 0.]),
                v([0., 1., 0.], [1., 0., 0.]), v([1., 1., 0.], [0., 0., 1.]), v([1., 0., 0.], [0., 0., 1.]),
            ],
            triangles: vec![Triangle { verts: U32Vec3::new(0, 1, 2) }, Triangle { verts: U32Vec3::new(2, 3, 4) }],
        };
        let tess = group_mesh_by_color(&mesh).unwrap();
        assert_eq!(tess.submeshes.len(), 2);
        assert!(tess.submeshes.iter().all(|s| s.positions.len() == 3 && s.indices.len() == 3));
        let bad = Mesh { verts: vec![v([0., 0., 0.], [1., 1., 1.])], triangles: vec![Triangle { verts: U32Vec3::new(0, 1, 2) }] };
        assert!(group_mesh_by_color(&bad).unwrap_err().contains("out of range"));
    }

    #[test]
    fn splits_same_color_by_material() {
        let mesh = Mesh {
            verts: vec![v([0., 0., 0.], [1., 0., 0.]), v([1., 0., 0.], [1., 0., 0.]), v([0., 1., 0.], [1., 0., 0.])],
            triangles: vec![Triangle { verts: U32Vec3::new(0, 1, 2) }, Triangle { verts: U32Vec3::new(0, 1, 2) }],
        };
        let opaque = SurfaceMaterial { opacity: Some(1.0), ..Default::default() };
        let clear = SurfaceMaterial { opacity: Some(0.25), ..Default::default() };
        let tess = group_mesh(&mesh, [opaque, clear].iter().copied()).unwrap();
        assert_eq!(tess.submeshes.len(), 2);
        assert!(tess.submeshes.iter().any(|s| s.material == clear && s.color[3] == 0.25));
    }
}
