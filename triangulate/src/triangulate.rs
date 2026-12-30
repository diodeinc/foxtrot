use std::convert::TryInto;

use glm::{DMat4, DVec2, DVec3, DVec4, U32Vec3};
use log::{debug, error, info, warn};
use nalgebra_glm as glm;
#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::{
    colored_mesh::SurfaceMaterial,
    curve::Curve,
    mesh::{self, Mesh, Triangle},
    stats::{FailureKind, Stats, TessellationFailure},
    surface::{PreparedSurface, Surface},
    Error, FastMap, FastSet,
};
use nurbs::{KnotVector, NurbsCurve, NurbsSurface};
use step::{ap214::{self, Entity, *}, id::Id, step_file::{FromEntity, StepFile}};

const UNBOUNDED_FACE: &str = "face boundary does not enclose a finite region";
const CIRCLE_CONTROLS: [(f64, f64); 9] = [
    (1., 0.), (1., 1.), (0., 1.), (-1., 1.), (-1., 0.), (-1., -1.), (0., -1.), (1., -1.), (1., 0.),
];

type Segment = [[u64; 3]; 2];
#[inline] fn f64_bits(v: f64) -> u64 { if v == 0.0 { 0 } else { v.to_bits() } }
#[inline] fn edge_key(a: usize, b: usize) -> (usize, usize) { (a.min(b), a.max(b)) }
#[inline] fn segment(a: DVec3, b: DVec3) -> Segment {
    let [a, b] = [a, b].map(|p| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]);
    if a <= b { [a, b] } else { [b, a] }
}
fn entity_components<'a>(e: &'a Entity<'a>) -> &'a [Entity<'a>] {
    match e { Entity::ComplexEntity(parts) => parts, _ => std::slice::from_ref(e) }
}

fn si_unit_to_mm(si: &SiUnit_) -> Option<f64> {
    if !matches!(si.name, SiUnitName::Metre) { return None; }
    Some(match &si.prefix {
        Some(SiPrefix::Exa) => 1e21, Some(SiPrefix::Peta) => 1e18, Some(SiPrefix::Tera) => 1e15,
        Some(SiPrefix::Giga) => 1e12, Some(SiPrefix::Mega) => 1e9, Some(SiPrefix::Kilo) => 1e6,
        Some(SiPrefix::Hecto) => 1e5, Some(SiPrefix::Deca) => 1e4, Some(SiPrefix::Deci) => 100.0,
        Some(SiPrefix::Centi) => 10.0, Some(SiPrefix::Milli) => 1.0, Some(SiPrefix::Micro) => 1e-3,
        Some(SiPrefix::Nano) => 1e-6, Some(SiPrefix::Pico) => 1e-9, Some(SiPrefix::Femto) => 1e-12,
        Some(SiPrefix::Atto) => 1e-15, None => 1000.0, _ => return None,
    })
}

fn resolve_length_unit_to_mm(s: &StepFile, mut idx: usize) -> Option<f64> {
    let (mut visited, mut scale) = (FastSet::default(), 1.0);
    while visited.insert(idx) {
        let parts = entity_components(s.0.get(idx)?);
        if let Some(si) = parts.iter().find_map(SiUnit_::try_from_entity) {
            let r = scale * si_unit_to_mm(si)?;
            return (r.is_finite() && r > 0.0).then_some(r);
        }
        let conv = parts.iter().find_map(ConversionBasedUnit_::try_from_entity)?;
        let (val, unit) = match s.0.get(conv.conversion_factor.0)? {
            Entity::MeasureWithUnit(m) => (&m.value_component, m.unit_component),
            Entity::LengthMeasureWithUnit(m) => (&m.value_component, m.unit_component),
            _ => return None,
        };
        let MeasureValue::LengthMeasure(len) = val else { return None };
        if !len.0.is_finite() || len.0 <= 0.0 { return None; }
        scale *= len.0;
        idx = unit.0;
    }
    None
}

fn representation_uncertainty(s: &StepFile, ctx: RepresentationContext) -> f64 {
    let parts = entity_components(&s[ctx]);
    let Some(native) = parts.iter().filter_map(GlobalUnitAssignedContext_::try_from_entity)
        .flat_map(|u| &u.units).find_map(|u| resolve_length_unit_to_mm(s, u.0)) else { return 0.0 };
    parts.iter().filter_map(GlobalUncertaintyAssignedContext_::try_from_entity)
        .flat_map(|c| &c.uncertainty).filter_map(|id| s.entity(*id))
        .filter_map(|m| {
            let MeasureValue::LengthMeasure(l) = &m.value_component else { return None };
            let v = l.0 * (resolve_length_unit_to_mm(s, m.unit_component.0)? / native);
            (v.is_finite() && v >= 0.0).then_some(v)
        })
        .reduce(f64::min).unwrap_or(0.0)
}

fn rep_items<'a>(s: &'a StepFile<'a>, rep: Representation<'a>) -> Option<(&'a [RepresentationItem<'a>], RepresentationContext<'a>)> {
    match &s[rep] {
        Entity::AdvancedBrepShapeRepresentation(b) => Some((&b.items, b.context_of_items)),
        Entity::ShapeRepresentation(b) => Some((&b.items, b.context_of_items)),
        Entity::ManifoldSurfaceShapeRepresentation(b) => Some((&b.items, b.context_of_items)),
        _ => None,
    }
}

fn is_meshable(e: &Entity) -> bool {
    matches!(e, Entity::ManifoldSolidBrep(_) | Entity::BrepWithVoids(_) | Entity::ShellBasedSurfaceModel(_))
}

#[derive(Default)]
struct ShapeGeometry {
    instances: Vec<DMat4>,
    uncertainty: f64,
}

/// Single-pass index over all top-level STEP assembly, style, and unit entities.
struct StepIndex<'a> {
    scale: f64,
    styles: FastMap<usize, (DVec3, SurfaceMaterial)>,
    shapes: Vec<(RepresentationItem<'a>, ShapeGeometry)>,
}

impl<'a> StepIndex<'a> {
    fn build(s: &'a StepFile<'a>) -> Self {
        let (mut products, mut child_products) = (FastSet::default(), FastSet::default());
        let mut product_reps: FastMap<ProductDefinition<'a>, Vec<Representation<'a>>> = FastMap::default();
        let mut occ_defs: FastMap<ProductDefinitionShape<'a>, &'a NextAssemblyUsageOccurrence_<'a>> = FastMap::default();
        let (mut cdsrs, mut shape_rels, mut pres_items, mut fallback_solids) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut guac_scale, mut found_metre, mut found_mm, mut found_inch) = (None, false, false, false);

        for (i, e) in s.0.iter().enumerate() {
            if is_meshable(e) { fallback_solids.push(Id::new(i)); continue; }
            let parts = entity_components(e);
            let has_lu = parts.len() > 1 && parts.iter().any(|p| matches!(p, Entity::LengthUnit(_)));
            for p in parts {
                match p {
                    Entity::ProductDefinition(_) => { products.insert(i); }
                    Entity::NextAssemblyUsageOccurrence(rel) => { child_products.insert(rel.related_product_definition.0); }
                    Entity::ShapeDefinitionRepresentation(sdr) => {
                        if let Some(pds) = s.entity::<ProductDefinitionShape_>(sdr.definition.cast()) {
                            if s.entity::<ProductDefinition_>(pds.definition.cast()).is_some() {
                                product_reps.entry(pds.definition.cast()).or_default().push(sdr.used_representation);
                            }
                        }
                    }
                    Entity::ProductDefinitionShape(pds) => {
                        if let Some(occ) = s.entity::<NextAssemblyUsageOccurrence_>(pds.definition.cast()) {
                            occ_defs.insert(Id::new(i), occ);
                        }
                    }
                    Entity::ContextDependentShapeRepresentation(c) => cdsrs.push(c),
                    Entity::ShapeRepresentationRelationship(r) => shape_rels.push((r.rep_1, r.rep_2)),
                    Entity::MechanicalDesignGeometricPresentationRepresentation(m) => pres_items.extend_from_slice(&m.items),
                    Entity::LengthMeasureWithUnit(lm) => {
                        if let MeasureValue::LengthMeasure(v) = &lm.value_component {
                            if (v.0 - 0.0254).abs() < 1e-6 { found_inch = true; }
                        }
                    }
                    Entity::GlobalUnitAssignedContext(g) if guac_scale.is_none() => {
                        guac_scale = g.units.iter().find_map(|u| resolve_length_unit_to_mm(s, u.0));
                    }
                    Entity::SiUnit(si) if has_lu && matches!(si.name, SiUnitName::Metre) => match &si.prefix {
                        Some(SiPrefix::Milli) => found_mm = true,
                        None => found_metre = true,
                        _ => {}
                    },
                    Entity::ConversionBasedUnit(c) if has_lu && c.name.0.to_ascii_uppercase().contains("INCH") => found_inch = true,
                    _ => {}
                }
            }
        }

        let mut scale = guac_scale.unwrap_or(1.0);
        if (scale - 1.0).abs() < 1e-10 {
            scale = if found_inch { 25.4 } else if found_metre && !found_mm { 1000.0 } else { 1.0 };
        }
        let styled_item = |id: usize| match s.0.get(id)? {
            Entity::StyledItem(i) => Some((i.item.0, &i.styles, None)),
            Entity::OverRidingStyledItem(i) => Some((i.item.0, &i.styles, Some(i.over_ridden_style.0))),
            _ => None,
        };
        let mut style_map: FastMap<usize, (usize, (DVec3, SurfaceMaterial))> = FastMap::default();
        for item in pres_items {
            let Some((target, assignments, mut over)) = styled_item(item.0) else { continue };
            let Some(app) = assignments.iter().find_map(|&p| presentation_style(s, p)) else { continue };
            let mut depth = 0;
            while let Some(id) = over.filter(|_| depth < s.0.len()) { depth += 1; over = styled_item(id).and_then(|i| i.2); }
            if style_map.get(&target).map_or(true, |&(d, _)| depth >= d) { style_map.insert(target, (depth, app)); }
        }
        let styles = style_map.into_iter().map(|(id, (_, a))| (id, a)).collect();

        for reps in product_reps.values_mut() { reps.sort_by_key(|r| r.0); reps.dedup(); }
        let mut occs: FastMap<ProductDefinition<'a>, Vec<(ProductDefinition<'a>, Representation<'a>, Representation<'a>, DMat4)>> = FastMap::default();
        for cdsr in cdsrs {
            let Some(&occ) = occ_defs.get(&cdsr.represented_product_relation) else { continue };
            let Some(rel) = entity_components(&s.0[cdsr.representation_relation.0]).iter().find_map(RepresentationRelationshipWithTransformation_::try_from_entity) else { continue };
            let Ok(mat) = item_defined_transformation(s, rel.transformation_operator.cast(), rel.rep_1, rel.rep_2) else { continue };
            let (p_reps, c_reps) = (product_reps.get(&occ.relating_product_definition).map_or(&[][..], Vec::as_slice), product_reps.get(&occ.related_product_definition).map_or(&[][..], Vec::as_slice));
            let oriented = if c_reps.contains(&rel.rep_1) && p_reps.contains(&rel.rep_2) { Some((rel.rep_2, rel.rep_1, mat)) }
                else if p_reps.contains(&rel.rep_1) && c_reps.contains(&rel.rep_2) { mat.try_inverse().map(|inv| (rel.rep_1, rel.rep_2, inv)) }
                else { None };
            if let Some((pr, cr, m)) = oriented { occs.entry(occ.relating_product_definition).or_default().push((occ.related_product_definition, pr, cr, m)); }
        }

        let mut todo: Vec<_> = products.into_iter().filter(|i| !child_products.contains(i)).flat_map(|i| {
            let p = Id::new(i);
            product_reps.get(&p).into_iter().flatten().map(move |&r| (p, r, DMat4::identity()))
        }).collect();
        let mut rep_instances: FastMap<Representation<'a>, Vec<DMat4>> = FastMap::default();
        while let Some((prod, rep, mat)) = todo.pop() {
            rep_instances.entry(rep).or_default().push(mat);
            if let Some(children) = occs.get(&prod) {
                for &(cp, pr, cr, m) in children { if pr == rep { todo.push((cp, cr, mat * m)); } }
            }
        }

        let has_mesh = |r: Representation<'a>| rep_items(s, r).is_some_and(|(items, _)| items.iter().any(|m| is_meshable(&s[*m])));
        let mut rep_links: FastMap<Representation<'a>, Vec<Representation<'a>>> = FastMap::default();
        for (r1, r2) in shape_rels {
            match (has_mesh(r1), has_mesh(r2)) {
                (true, false) => rep_links.entry(r2).or_default().push(r1),
                (false, true) => rep_links.entry(r1).or_default().push(r2),
                _ => {}
            }
        }

        let mut rep_todo: Vec<_> = rep_instances.iter().flat_map(|(&r, ms)| ms.iter().copied().map(move |m| (r, m))).collect();
        let mut to_mesh: FastMap<RepresentationItem<'a>, ShapeGeometry> = FastMap::default();
        while let Some((id, mat)) = rep_todo.pop() {
            if let Some(kids) = rep_links.get(&id) { for &k in kids { rep_todo.push((k, mat)); } }
            let Some((items, ctx)) = rep_items(s, id) else { continue };
            let unc = representation_uncertainty(s, ctx);
            for &m in items {
                if is_meshable(&s[m]) {
                    let g = to_mesh.entry(m).or_insert_with(|| ShapeGeometry { instances: Vec::new(), uncertainty: unc });
                    g.uncertainty = g.uncertainty.min(unc);
                    g.instances.push(mat);
                }
            }
        }
        if to_mesh.is_empty() {
            for id in fallback_solids { to_mesh.entry(id).or_default().instances.push(DMat4::identity()); }
        }
        let mut shapes: Vec<_> = to_mesh.into_iter().collect();
        shapes.sort_unstable_by_key(|(id, _)| id.0);
        for (_, g) in &mut shapes {
            g.instances.sort_unstable_by(|a, b| a.iter().map(|v| v.to_bits()).cmp(b.iter().map(|v| v.to_bits())));
        }
        Self { scale, styles, shapes }
    }
}

#[cfg(feature = "rayon")]
fn should_par(len: usize) -> bool { rayon::current_num_threads() > 1 && len > 256 }
#[cfg(not(feature = "rayon"))]
fn should_par(_len: usize) -> bool { false }

#[cfg(feature = "rayon")]
fn map_slice<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync + Send) -> Vec<R> {
    items.par_iter().with_max_len(1).map(f).collect()
}
#[cfg(not(feature = "rayon"))]
fn map_slice<T, R>(items: &[T], f: impl Fn(&T) -> R) -> Vec<R> {
    items.iter().map(f).collect()
}

pub fn triangulate(s: &StepFile) -> (Mesh, Stats) {
    let (mesh, stats, _) = triangulate_with_materials(s);
    (mesh, stats)
}

pub(crate) fn triangulate_with_materials(s: &StepFile) -> (Mesh, Stats, Vec<(usize, SurfaceMaterial)>) {
    let index = StepIndex::build(s);
    let tolerance = 0.01 / index.scale;

    let parts = map_slice(&index.shapes, |(id, shape)| {
        let (mut mesh, mut stats, mut materials) = (Mesh::default(), Stats::default(), Vec::new());
        let default_style = index.styles.get(&id.0).copied().unwrap_or((DVec3::new(0.5, 0.5, 0.5), SurfaceMaterial::default()));
        crate::timing::time("shape:mesh_faces", || {
            let shells: Vec<Shell> = match &s[*id] {
                Entity::ManifoldSolidBrep(b) => vec![b.outer.cast()],
                Entity::ShellBasedSurfaceModel(b) => b.sbsm_boundary.clone(),
                Entity::BrepWithVoids(b) => std::iter::once(b.outer.cast()).chain(b.voids.iter().map(|c| c.cast())).collect(),
                _ => Vec::new(),
            };
            for (mut pm, ps, mut pmat) in map_slice(&shells, |c| shell(s, *c, &index.styles, default_style, shape.uncertainty, tolerance)) {
                mesh.append(&mut pm);
                stats = Stats::combine(std::mem::take(&mut stats), ps);
                materials.append(&mut pmat);
            }
        });
        let (v_end, t_end, m_end) = (mesh.verts.len(), mesh.triangles.len(), materials.len());
        crate::timing::time("shape:instance_copies", || {
            let xform = |mat: &DMat4, v: mesh::Vertex| mesh::Vertex {
                pos: (mat * DVec4::new(v.pos.x, v.pos.y, v.pos.z, 1.0)).xyz(),
                norm: (mat * glm::vec3_to_vec4(&v.norm)).xyz(),
                color: v.color,
            };
            for mat in &shape.instances[1..] {
                let offset = mesh.verts.len() as u32;
                for v in 0..v_end { let vert = mesh.verts[v]; mesh.verts.push(xform(mat, vert)); }
                for t in 0..t_end { mesh.triangles.push(Triangle { verts: mesh.triangles[t].verts.add_scalar(offset) }); }
                materials.extend_from_within(0..m_end);
            }
            for v in &mut mesh.verts[..v_end] { *v = xform(&shape.instances[0], *v); }
        });
        (mesh, stats, materials)
    });

    let (mut mesh, mut stats, mut materials) = (Mesh::default(), Stats::default(), Vec::new());
    for (mut pm, ps, mut pmat) in parts {
        mesh.append(&mut pm);
        stats = Stats::combine(stats, ps);
        materials.append(&mut pmat);
    }
    if (index.scale - 1.0).abs() > 1e-10 { for v in &mut mesh.verts { v.pos *= index.scale; } }
    stats.failures.sort_by_key(|f| (f.entity_id, f.surface_id));
    info!("shells={} faces={} errors={} panics={}", stats.num_shells, stats.num_faces, stats.num_errors(), stats.num_panics());
    (mesh, stats, materials)
}

fn rgb(s: &StepFile, color: Colour) -> Option<DVec3> {
    let name = match s.0.get(color.0)? {
        Entity::ColourRgb(c) => return Some(DVec3::new(c.red, c.green, c.blue)),
        Entity::DraughtingPreDefinedColour(c) => c.name.0,
        Entity::PreDefinedColour(c) => c.name.0,
        _ => return None,
    };
    let (r, g, b) = match name.to_ascii_lowercase().as_str() {
        "black" => (0., 0., 0.), "red" => (1., 0., 0.), "green" => (0., 1., 0.), "blue" => (0., 0., 1.),
        "yellow" => (1., 1., 0.), "magenta" => (1., 0., 1.), "cyan" => (0., 1., 1.), "white" => (1., 1., 1.),
        _ => return None,
    };
    Some(DVec3::new(r, g, b))
}

fn normalized(v: f64) -> Option<f32> { v.is_finite().then(|| v.clamp(0.0, 1.0) as f32) }

fn presentation_style(s: &StepFile, p: PresentationStyleAssignment) -> Option<(DVec3, SurfaceMaterial)> {
    let styles = match s.0.get(p.0)? {
        Entity::PresentationStyleAssignment(p) => &p.styles,
        Entity::PresentationStyleByContext(p) => &p.styles,
        _ => return None,
    };
    styles.iter().find_map(|st| {
        let usage = match st {
            PresentationStyleSelect::PreDefinedPresentationStyle(id) => s.entity(id.cast::<SurfaceStyleUsage_>()),
            PresentationStyleSelect::SurfaceStyleUsage(id) => s.entity(*id),
            _ => None,
        }?;
        let side = s.entity(usage.style.cast::<SurfaceSideStyle_>())?;
        let fill_color = side.styles.iter().find_map(|id| {
            let area = s.entity(s.entity(id.cast::<SurfaceStyleFillArea_>())?.fill_area)?;
            area.fill_styles.iter().find_map(|id| rgb(s, s.entity(id.cast::<FillAreaStyleColour_>())?.fill_colour))
        });
        let mut mat = SurfaceMaterial::default();
        let render_color = side.styles.iter().find_map(|id| {
            let (col, props) = match &s[*id] {
                Entity::SurfaceStyleRendering(r) => (r.surface_colour, &[][..]),
                Entity::SurfaceStyleRenderingWithProperties(r) => (r.surface_colour, &r.properties[..]),
                _ => return None,
            };
            for prop in props {
                match &s[*prop] {
                    Entity::SurfaceStyleTransparent(t) => mat.opacity = normalized(t.transparency).map(|t| 1.0 - t),
                    Entity::SurfaceStyleReflectanceAmbientDiffuse(r) => mat.diffuse_strength = normalized(r.diffuse_reflectance),
                    Entity::SurfaceStyleReflectanceAmbientDiffuseSpecular(r) => {
                        mat.diffuse_strength = normalized(r.diffuse_reflectance);
                        mat.specular_strength = normalized(r.specular_reflectance);
                        mat.specular_color = rgb(s, r.specular_colour).and_then(|c| Some([normalized(c.x)?, normalized(c.y)?, normalized(c.z)?]));
                        let exp = r.specular_exponent as f32;
                        mat.shininess = (exp.is_finite() && exp >= 0.0).then_some(exp);
                    }
                    _ => {}
                }
            }
            rgb(s, col)
        });
        render_color.or(fill_color).map(|c| (c, mat))
    })
}

/// Maps `rep_1` coordinates to `rep_2` coordinates.
///
/// `transform_item_1` should belong to `rep_1` and `transform_item_2` to
/// `rep_2`, but some writers swap them. Like OCCT, trust the representations'
/// item lists when both say the items are swapped.
fn item_defined_transformation(s: &StepFile, t: Id<ItemDefinedTransformation_>, rep_1: Representation, rep_2: Representation) -> Result<DMat4, Error> {
    let i = s.entity(t).ok_or(Error::InvalidStepEntity("ItemDefinedTransformation"))?;
    let (mut item_1, mut item_2) = (i.transform_item_1, i.transform_item_2);
    let has = |rep, item: RepresentationItem| rep_items(s, rep).is_some_and(|(items, _)| items.iter().any(|i| i.0 == item.0));
    let in_order = has(rep_1, item_1) && has(rep_2, item_2);
    if !in_order && has(rep_1, item_2) && has(rep_2, item_1) { std::mem::swap(&mut item_1, &mut item_2); }
    let ((l1, a1, r1), (l2, a2, r2)) = (axis2_placement_3d(s, item_1.cast())?, axis2_placement_3d(s, item_2.cast())?);
    let t1 = Surface::make_affine_transform(a1, r1, a1.cross(&r1), l1);
    let t2 = Surface::make_affine_transform(a2, r2, a2.cross(&r2), l2);
    Ok(t2 * t1.try_inverse().ok_or(Error::SingularTransform("item-defined transformation"))?)
}

fn cartesian_point(s: &StepFile, a: Id<CartesianPoint_>) -> Result<DVec3, Error> {
    let p = s.entity(a).ok_or(Error::InvalidStepEntity("CartesianPoint"))?;
    if p.coordinates.len() < 3 { return Err(Error::InvalidGeometry("cartesian point has fewer than 3 coordinates")); }
    Ok(DVec3::new(p.coordinates[0].0, p.coordinates[1].0, p.coordinates[2].0))
}

fn direction(s: &StepFile, a: Direction) -> Result<DVec3, Error> {
    let d = s.entity(a).ok_or(Error::InvalidStepEntity("Direction"))?;
    if d.direction_ratios.len() < 3 { return Err(Error::InvalidGeometry("direction has fewer than 3 ratios")); }
    Ok(DVec3::new(d.direction_ratios[0], d.direction_ratios[1], d.direction_ratios[2]))
}

/// A line's origin and its direction, scaled so the largest component is 1.
fn line_origin_dir(s: &StepFile, line: &Line_) -> Result<(DVec3, DVec3), Error> {
    let vec = s.entity(line.dir).ok_or(Error::InvalidStepEntity("Vector"))?;
    let d = direction(s, vec.orientation)?;
    let sc = d.amax();
    if !(sc > 0.0 && sc.is_finite() && vec.magnitude.0 > 0.0 && vec.magnitude.0.is_finite()) {
        return Err(Error::InvalidGeometry("line vector must be finite and nonzero"));
    }
    Ok((cartesian_point(s, line.pnt)?, d / sc))
}

fn axis2_placement_3d(s: &StepFile, t: Id<Axis2Placement3d_>) -> Result<(DVec3, DVec3, DVec3), Error> {
    let a = s.entity(t).ok_or(Error::InvalidStepEntity("Axis2Placement3d"))?;
    let loc = cartesian_point(s, a.location)?;
    let axis = direction(s, a.axis.ok_or(Error::MissingStepField("Axis2Placement3d.axis"))?)?;
    let rdir = match a.ref_direction { None => DVec3::new(1.0, 0.0, 0.0), Some(r) => direction(s, r)? };
    if (axis.norm_squared() - 1.0).abs() <= 1e-6 && (rdir.norm_squared() - 1.0).abs() <= 1e-6 && axis.dot(&rdir).abs() <= 1e-6 {
        return Ok((loc, axis, rdir));
    }
    let axis = axis.try_normalize(0.0).unwrap_or(axis);
    let rdir = (rdir - axis * rdir.dot(&axis)).try_normalize(0.0).unwrap_or(rdir);
    Ok((loc, axis, rdir))
}

fn shell(
    s: &StepFile, c: Shell, styles: &FastMap<usize, (DVec3, SurfaceMaterial)>,
    default_style: (DVec3, SurfaceMaterial), uncertainty: f64, tolerance: f64,
) -> (Mesh, Stats, Vec<(usize, SurfaceMaterial)>) {
    let (mut mesh, mut stats, mut materials) = (Mesh::default(), Stats::default(), Vec::new());
    let data = match &s[c] {
        Entity::ClosedShell(sh) => Some((&sh.cfs_faces, true, c.0)),
        Entity::OpenShell(sh) => Some((&sh.cfs_faces, true, c.0)),
        Entity::OrientedClosedShell(sh) => s.entity(sh.closed_shell_element).map(|e| (&e.cfs_faces, sh.orientation, sh.closed_shell_element.0)),
        Entity::OrientedOpenShell(sh) => s.entity(sh.open_shell_element).map(|e| (&e.cfs_faces, sh.orientation, sh.open_shell_element.0)),
        _ => None,
    };
    let Some((faces, orientation, element)) = data else {
        error!("Invalid shell {:?}", c);
        stats.failures.push(TessellationFailure {
            entity_id: c.0, surface_id: None, kind: FailureKind::InvalidEntity,
            message: "invalid shell or oriented shell element".into(),
        });
        return (mesh, stats, materials);
    };
    let (default_color, default_mat) = styles.get(&c.0).or_else(|| styles.get(&element)).copied().unwrap_or(default_style);
    let edge_samples = sample_edges(s, faces, tolerance);
    let mut meshed = map_slice(faces, |f| meshed_face(s, std::slice::from_ref(f), styles, default_color, uncertainty, tolerance, &edge_samples));

    let split_key = |i: usize| {
        if !matches!(meshed[i], Err(Error::InvalidGeometry(UNBOUNDED_FACE))) { return None; }
        let Entity::AdvancedFace(face) = &s[faces[i]] else { return None };
        let Entity::CylindricalSurface(cyl) = &s[face.face_geometry] else { return None };
        let (l, a, r) = axis2_placement_3d(s, cyl.position).ok()?;
        Some((face.same_sense, l, a, r, cyl.radius.0 .0 .0))
    };
    let keys: Vec<_> = (0..faces.len()).map(split_key).collect();
    for i in 0..faces.len() {
        let Some(key) = keys[i] else { continue };
        let group: Vec<_> = (i..faces.len())
            .filter(|&j| keys[j] == Some(key) && styles.get(&faces[j].0) == styles.get(&faces[i].0) && meshed[j].is_err())
            .collect();
        if group.len() < 2 { continue; }
        let parts: Vec<_> = group.iter().map(|&j| faces[j]).collect();
        if let Ok(face) = meshed_face(s, &parts, styles, default_color, uncertainty, tolerance, &edge_samples) {
            meshed[i] = Ok(face);
            for &j in &group[1..] { meshed[j] = Ok(MeshedFace::default()); }
        }
    }

    let splits: FastSet<Segment> = meshed.iter().flatten().flat_map(|f| &f.splits).copied().collect();
    if !splits.is_empty() {
        #[cfg(feature = "rayon")]
        meshed.par_iter_mut().flatten().for_each(|f| f.share_splits(&splits));
        #[cfg(not(feature = "rayon"))]
        meshed.iter_mut().flatten().for_each(|f| f.share_splits(&splits));
    }

    for (face, res) in faces.iter().zip(meshed) {
        stats.num_faces += 1;
        match res {
            Ok(mut mf) => {
                materials.push((mf.mesh.triangles.len(), styles.get(&face.0).map_or(default_mat, |s| s.1)));
                mesh.append(&mut mf.mesh);
            }
            Err(err) => {
                let surface_id = match &s[*face] {
                    Entity::AdvancedFace(f) => Some(f.face_geometry.0),
                    Entity::FaceSurface(f) => Some(f.face_geometry.0),
                    _ => None,
                };
                let kind = match err {
                    Error::RefinementLimit => FailureKind::RefinementLimit,
                    Error::TriangulationPanic => FailureKind::Panic,
                    Error::UnknownSurfaceType | Error::UnknownCurveType | Error::ClosedSurface
                    | Error::SelfIntersectingSurface | Error::ClosedCurve | Error::SelfIntersectingCurve => FailureKind::Unsupported,
                    Error::InvalidStepEntity(_) | Error::MissingStepField(_) => FailureKind::InvalidEntity,
                    _ => FailureKind::Geometry,
                };
                stats.failures.push(TessellationFailure { entity_id: face.0, surface_id, kind, message: err.to_string() });
                debug!("Failed face #{}: {}", face.0, err);
            }
        }
    }
    if !orientation {
        for v in &mut mesh.verts { v.norm = -v.norm; }
        for t in &mut mesh.triangles { t.verts = U32Vec3::new(t.verts.x, t.verts.z, t.verts.y); }
    }
    stats.num_shells += 1;
    (mesh, stats, materials)
}

#[derive(Default)]
struct MeshedFace {
    mesh: Mesh,
    splits: Vec<Segment>,
    boundary: Option<(PreparedSurface, bool, Vec<(f64, f64)>)>,
}

impl MeshedFace {
    fn share_splits(&mut self, splits: &FastSet<Segment>) {
        let Some((surface, same_sense, mut uv)) = self.boundary.take() else { return };
        let Mesh { verts, triangles } = &mut self.mesh;
        let is_split = |verts: &[mesh::Vertex], a: usize, b: usize| splits.contains(&segment(verts[a].pos, verts[b].pos));
        let mut uses: FastMap<(usize, usize), Option<usize>> = FastMap::default();
        for (ti, tri) in triangles.iter().enumerate() {
            let v = [tri.verts.x as usize, tri.verts.y as usize, tri.verts.z as usize];
            for k in 0..3 {
                let (a, b) = (v[k], v[(k + 1) % 3]);
                if is_split(verts, a, b) {
                    uses.entry(edge_key(a, b)).and_modify(|o| *o = None).or_insert(Some(ti));
                }
            }
        }
        let mut owner: FastMap<_, _> = uses.into_iter().filter_map(|(e, t)| t.map(|ti| (e, ti))).collect();
        if owner.is_empty() { return; }
        let mut pending: Vec<_> = owner.keys().copied().collect();
        pending.sort_unstable();
        let sign = if same_sense { 1.0 } else { -1.0 };
        while let Some((a, b)) = pending.pop() {
            let Some(&t) = owner.get(&edge_key(a, b)) else { continue };
            let v = [triangles[t].verts.x as usize, triangles[t].verts.y as usize, triangles[t].verts.z as usize];
            let Some(k) = (0..3).find(|&k| edge_key(v[k], v[(k + 1) % 3]) == edge_key(a, b)) else { continue };
            let (x, y, z) = (v[k], v[(k + 1) % 3], v[(k + 2) % 3]);
            let m = verts.len();
            let pos = (verts[a].pos + verts[b].pos) * 0.5;
            let mid_uv = ((uv[a].0 + uv[b].0) * 0.5, (uv[a].1 + uv[b].1) * 0.5);
            verts.push(mesh::Vertex { pos, norm: surface.normal(pos, DVec2::new(mid_uv.0, mid_uv.1)) * sign, color: verts[a].color });
            uv.push(mid_uv);
            triangles[t].verts = U32Vec3::new(x as u32, m as u32, z as u32);
            owner.insert(edge_key(x, m), t);
            let nt = triangles.len();
            owner.insert(edge_key(m, y), nt);
            if let Some(o) = owner.get_mut(&edge_key(y, z)) { *o = nt; }
            triangles.push(Triangle { verts: U32Vec3::new(m as u32, y as u32, z as u32) });
            for e in [(x, m), (m, y)] { if is_split(verts, e.0, e.1) { pending.push(e); } }
        }
    }
}

/// Fast-path O(n) exact triangulation for simple strictly-convex planar polygons (`3 <= n <= 32`).
/// Strict same-sign `orient2d` + exact lex-minimum count == 1 mathematically guarantees winding ±1
/// (no self-intersections, no star polygons, no duplicate or collinear vertices).
fn try_triangulate_convex(pts: &[(f64, f64)]) -> Option<Vec<[usize; 3]>> {
    let n = pts.len();
    if !(3..=32).contains(&n) { return None; }
    if !pts.iter().all(|&(x, y)| {
        x.is_finite() && y.is_finite()
            && (x == 0.0 || (x.abs() > 1e-140 && x.abs() < 1e140))
            && (y == 0.0 || (y.abs() > 1e-140 && y.abs() < 1e140))
    }) { return None; }
    let coord = |(x, y)| robust::Coord { x, y };
    let first = robust::orient2d(coord(pts[n - 1]), coord(pts[0]), coord(pts[1]));
    if first == 0.0 { return None; }
    let ccw = first > 0.0;
    let mut lex_minima = 0usize;
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let cur = pts[i];
        let next = pts[(i + 1) % n];
        if i > 0 {
            let o = robust::orient2d(coord(prev), coord(cur), coord(next));
            if (o > 0.0) != ccw || o == 0.0 { return None; }
        }
        if cur < prev && cur < next {
            lex_minima += 1;
            if lex_minima > 1 { return None; }
        }
    }
    if lex_minima != 1 { return None; }
    let mut tris = Vec::with_capacity(n - 2);
    if n == 4 {
        let d2 = |a: usize, b: usize| (pts[a].0 - pts[b].0).powi(2) + (pts[a].1 - pts[b].1).powi(2);
        let pair = if d2(0, 2) <= d2(1, 3) { [[0, 1, 2], [0, 2, 3]] } else { [[1, 2, 3], [1, 3, 0]] };
        for [a, b, c] in pair { tris.push(if ccw { [a, b, c] } else { [a, c, b] }); }
    } else {
        for i in 1..n - 1 { tris.push(if ccw { [0, i, i + 1] } else { [0, i + 1, i] }); }
    }
    Some(tris)
}

fn meshed_face(
    s: &StepFile, faces: &[Face], styles: &FastMap<usize, (DVec3, SurfaceMaterial)>,
    default_color: DVec3, uncertainty: f64, tolerance: f64, edge_samples: &FastMap<usize, Vec<DVec3>>,
) -> Result<MeshedFace, Error> {
    let face_data = |f: Face| match &s[f] {
        Entity::AdvancedFace(face) => Ok((&face.bounds[..], face.face_geometry, face.same_sense)),
        Entity::FaceSurface(face) => Ok((&face.bounds[..], face.face_geometry, face.same_sense)),
        _ => Err(Error::InvalidStepEntity("FaceSurface")),
    };
    let f = faces[0];
    let (_, face_geometry, same_sense) = face_data(f)?;
    let mut bounds = Vec::new();
    for &face in faces { bounds.extend_from_slice(face_data(face)?.0); }
    let face_color = styles.get(&f.0).map_or(default_color, |s| s.0);
    let mut mesh = Mesh::default();

    if let Some(&b) = bounds.first() {
        if let Entity::PolyLoop(_) = &s[bound_loop(s, b)?.0] {
            poly_loop_face(s, face_geometry, same_sense, &bounds, face_color, &mut mesh)?;
            return Ok(MeshedFace { mesh, ..Default::default() });
        }
    }

    let (mut edges, mut unwrap_ranges) = (Vec::new(), Vec::new());
    let mut edge_uses = FastMap::default();
    for b in &bounds {
        let (contour, loop_len) = crate::timing::time("face:face_bound", || face_bound(s, *b, &mut edge_uses, tolerance, edge_samples))?;
        match contour.len() {
            0 => return Err(Error::InvalidGeometry("face bound produced empty contour")),
            1 if loop_len > 0 => {}
            1 => mesh.verts.push(mesh::Vertex { pos: contour[0], norm: DVec3::zeros(), color: face_color }),
            _ => {
                let (start, edge_start, last_idx) = (mesh.verts.len(), edges.len(), contour.len() - 1);
                for (k, &pt) in contour[..last_idx].iter().enumerate() {
                    let idx = start + k;
                    edges.push((idx, if k + 1 < last_idx { idx + 1 } else { start }));
                    mesh.verts.push(mesh::Vertex { pos: pt, norm: DVec3::zeros(), color: face_color });
                }
                if loop_len > 0 { unwrap_ranges.push((edge_start, edges.len(), loop_len == 1)); }
            }
        }
    }
    if !bounds.is_empty() && mesh.verts.is_empty() { return Ok(MeshedFace { mesh, ..Default::default() }); }

    let has_seam = edge_uses.values().any(|&(fwd, rev)| fwd > 0 && rev > 0);
    let surf = crate::timing::time("face:get_surface", || get_surface(s, face_geometry, &mesh.verts))?;
    if edge_uses.values().all(|&(fwd, rev)| fwd == rev) {
        if let Some(full) = surf.untrimmed_mesh(face_color, same_sense, tolerance) {
            return Ok(MeshedFace { mesh: full, ..Default::default() });
        }
    }

    let prepared = surf.prepare(&mesh.verts, &edges, same_sense, uncertainty, has_seam)?;
    let mut pts = crate::timing::time("face:lower_verts", || prepared.lower_verts(&mesh.verts))?;
    let mut splits = Vec::new();
    let is_plane = prepared.is_plane();

    let mut triangles = if is_plane && bounds.len() == 1 && !has_seam && edges.len() == pts.len() {
        try_triangulate_convex(&pts)
    } else {
        None
    };

    if triangles.is_none() {
        if !is_plane {
            prepared.continue_trims(&mut pts, &mesh.verts, &edges, tolerance);
            if !prepared.cut_periodic(&mut pts, &mut edges, &mut mesh.verts, tolerance)? {
                crate::timing::time("face:unwrap_periodic", || prepared.unwrap_periodic(&mut pts, &edges, &unwrap_ranges));
            }
        }
        let had_boundary = !edges.is_empty();
        cancel_retraced_edges(&pts, &mut edges);
        if had_boundary && edges.is_empty() { return Err(Error::InvalidGeometry("face boundary cancels completely")); }
        if prepared.needs_refinement() {
            prepared.refine_boundary(&mut pts, &mut edges, &mut mesh.verts, tolerance, &mut splits)?;
        }
        let mut constraints: Vec<_> = edges.iter().map(|&(a, b)| (a, b, true)).collect();
        if !is_plane {
            let bonus = pts.len();
            crate::timing::time("face:add_steiner_points", || {
                prepared.add_steiner_points(&mut pts, &mut mesh.verts, tolerance);
                if pts.len() > bonus { retain_interior_samples(&mut pts, &mut mesh.verts, &edges, bonus); }
            });
        }
        crate::timing::time("face:resolve_crossing_edges", || resolve_crossing_edges(&mut pts, &mut constraints, &mut mesh.verts));
        if !is_plane && prepared.encloses_infinity(&pts, constraints.iter().map(|&(a, b, _)| (a, b))) {
            return Err(Error::InvalidGeometry(UNBOUNDED_FACE));
        }
        let t = crate::timing::time("face:cdt", || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<_, cdt::Error> {
                let mut t = cdt::Triangulation::new_with_constraints(&pts, constraints.iter().copied())?;
                t.run()?;
                Ok(t)
            }))
        }).map_err(|_| Error::TriangulationPanic)??;
        triangles = Some(t.triangles().map(|(a, b, c)| [a, b, c]).collect());
    }

    let mut triangles = triangles.unwrap();
    crate::timing::time("face:refine_and_normals", || -> Result<(), Error> {
        if prepared.needs_refinement() {
            refine_surface_mesh(&prepared, &mut pts, &mut mesh.verts, &mut triangles, face_color, tolerance)?;
        }
        if triangles.is_empty() { return Err(Error::InvalidGeometry("empty face tessellation")); }
        mesh.triangles.reserve(triangles.len());
        for [a, b, c] in triangles {
            let verts = if same_sense { U32Vec3::new(a as u32, b as u32, c as u32) } else { U32Vec3::new(a as u32, c as u32, b as u32) };
            mesh.triangles.push(Triangle { verts });
        }
        let sign = if same_sense { 1.0 } else { -1.0 };
        let set_norm = |v: &mut mesh::Vertex, (u, w): (f64, f64)| {
            v.color = face_color;
            v.norm = prepared.normal(v.pos, DVec2::new(u, w)) * sign;
        };
        if is_plane {
            let norm = prepared.normal(DVec3::zeros(), DVec2::zeros()) * sign;
            for v in &mut mesh.verts { v.color = face_color; v.norm = norm; }
        } else if should_par(mesh.verts.len()) {
            #[cfg(feature = "rayon")]
            mesh.verts.par_iter_mut().zip(pts.par_iter()).for_each(|(v, &uv)| set_norm(v, uv));
        } else {
            for (v, &uv) in mesh.verts.iter_mut().zip(&pts) { set_norm(v, uv); }
        }
        Ok(())
    })?;

    Ok(MeshedFace {
        splits: splits.into_iter().map(|[a, b]| segment(a, b)).collect(),
        boundary: Some((prepared, same_sense, pts)),
        mesh,
    })
}

/// Incremental red-green refinement with dirty tracking and analytic deviation tests.
fn refine_surface_mesh(
    prepared: &PreparedSurface, pts: &mut Vec<(f64, f64)>, verts: &mut Vec<mesh::Vertex>,
    triangles: &mut Vec<[usize; 3]>, face_color: DVec3, tolerance: f64,
) -> Result<(), Error> {
    const SPLITS: [&[[usize; 3]]; 8] = [
        &[[0, 1, 2]], &[[0, 3, 2], [3, 1, 2]], &[[1, 4, 0], [4, 2, 0]],
        &[[3, 1, 4], [0, 3, 2], [3, 4, 2]], &[[2, 5, 1], [5, 0, 1]],
        &[[0, 3, 5], [3, 1, 2], [3, 2, 5]], &[[2, 5, 4], [0, 1, 5], [1, 4, 5]],
        &[[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]],
    ];
    let mut uses: FastMap<(usize, usize), u32> = FastMap::default();
    for &[a, b, c] in triangles.iter() {
        for (u, v) in [(a, b), (b, c), (c, a)] { *uses.entry(edge_key(u, v)).or_insert(0) += 1; }
    }
    let boundary: FastSet<_> = uses.into_iter().filter_map(|(e, c)| (c == 1).then_some(e)).collect();
    let mut surf_pos: Vec<DVec3> = pts.iter().zip(verts.iter())
        .map(|(&(u, v), vert)| prepared.raise(DVec2::new(u, v)).unwrap_or(vert.pos))
        .collect();
    let (mut splits, mut edge_ok): (FastMap<(usize, usize), usize>, FastSet<(usize, usize)>) = (FastMap::default(), FastSet::default());
    let mut clean_mask: Vec<u8> = vec![u8::MAX; triangles.len()];

    let leaf_children = |[a, b, c]: [usize; 3], splits: &FastMap<(usize, usize), usize>| {
        let mut nodes = [a, b, c, 0, 0, 0];
        let mut mask = 0usize;
        for (i, &(u, v)) in [(a, b), (b, c), (c, a)].iter().enumerate() {
            if let Some(&mid) = splits.get(&edge_key(u, v)) { nodes[3 + i] = mid; mask |= 1 << i; }
        }
        (mask as u8, SPLITS[mask].iter().map(move |t| t.map(|i| nodes[i])))
    };

    // Each pass scans even clean triangles. Bound both slow growth along a
    // fixed edge and repeated scans of large meshes, independent of scheduling.
    let mut visits_left = 4_000_000usize;
    for _ in 0..32 {
        visits_left = visits_left.checked_sub(triangles.len()).ok_or(Error::RefinementLimit)?;
        let eval_tri = |prev_mask: u8, tri: [usize; 3], ok_ro: &FastSet<(usize, usize)>, mut ok_rw: Option<&mut FastSet<(usize, usize)>>| -> Option<u8> {
            let [a, b, c] = tri;
            if [(a, b), (b, c), (c, a)].iter().any(|&(u, v)| {
                splits.get(&edge_key(u, v)).is_some_and(|&m| splits.contains_key(&edge_key(u, m)) || splits.contains_key(&edge_key(m, v)))
            }) { return None; }
            let (mask, children) = leaf_children(tri, &splits);
            if prev_mask == mask { return Some(mask); }
            let deviates = |ids: &[usize]| {
                let w = 1.0 / ids.len() as f64;
                let mut seeds = ids.iter().map(|&i| DVec2::new(pts[i].0, pts[i].1));
                let uv: DVec2 = seeds.clone().map(|p| p * w).sum();
                let center = ids.iter().map(|&i| surf_pos[i]).sum::<DVec3>() * w;
                // On uneven knot spans the mean UV can be far from the 3D center's
                // preimage. Retry the same distance test from the vertices before
                // splitting: refinement cannot shorten a fixed boundary edge.
                prepared.exceeds_tolerance(center, uv, tolerance)
                    && (!prepared.is_spline() || seeds.all(|p| prepared.exceeds_tolerance(center, p, tolerance)))
            };
            for [x, y, z] in children {
                if deviates(&[x, y, z]) { return None; }
                for (u, v) in [(x, y), (y, z), (z, x)] {
                    let ek = edge_key(u, v);
                    if boundary.contains(&ek) || ok_ro.contains(&ek) || ok_rw.as_deref().is_some_and(|c| c.contains(&ek)) { continue; }
                    if deviates(&[u, v]) { return None; }
                    if let Some(c) = ok_rw.as_deref_mut() { c.insert(ek); }
                }
            }
            Some(mask)
        };

        let mut marked = vec![false; triangles.len()];
        let mut any_marked = false;
        if should_par(triangles.len()) {
            #[cfg(feature = "rayon")]
            for (i, r) in triangles.par_iter().enumerate().map(|(i, &t)| eval_tri(clean_mask[i], t, &edge_ok, None)).collect::<Vec<_>>().into_iter().enumerate() {
                match r { Some(m) => clean_mask[i] = m, None => { marked[i] = true; any_marked = true; } }
            }
        } else {
            let empty = FastSet::default();
            for (i, &t) in triangles.iter().enumerate() {
                match eval_tri(clean_mask[i], t, &empty, Some(&mut edge_ok)) { Some(m) => clean_mask[i] = m, None => { marked[i] = true; any_marked = true; } }
            }
        }

        if !any_marked {
            *triangles = triangles.iter().flat_map(|&t| leaf_children(t, &splits).1).collect();
            return Ok(());
        }

        let (mut pending, mut next, mut next_clean) = (Vec::new(), Vec::with_capacity(triangles.len()), Vec::with_capacity(triangles.len()));
        for (idx, &[a, b, c]) in triangles.iter().enumerate() {
            if !marked[idx] { next.push([a, b, c]); next_clean.push(clean_mask[idx]); continue; }
            let mut interior = false;
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = edge_key(u, v);
                if boundary.contains(&key) { continue; }
                interior = true;
                if splits.contains_key(&key) { continue; }
                let uv = (DVec2::new(pts[u].0, pts[u].1) + DVec2::new(pts[v].0, pts[v].1)) * 0.5;
                let pos = prepared.raise(uv).ok_or(Error::CouldNotLower)?;
                if (uv.x, uv.y) == pts[u] || (uv.x, uv.y) == pts[v] { continue; }
                splits.insert(key, pts.len() + pending.len());
                pending.push((uv, pos));
            }
            if interior {
                let (_, refined) = leaf_children([a, b, c], &splits);
                if refined.len() == 1 { return Err(Error::InvalidGeometry("surface refinement midpoint is not representable")); }
                for tri in refined { next.push(tri); next_clean.push(u8::MAX); }
            } else {
                let uv = (DVec2::new(pts[a].0, pts[a].1) + DVec2::new(pts[b].0, pts[b].1) + DVec2::new(pts[c].0, pts[c].1)) / 3.0;
                let pos = prepared.raise(uv).ok_or(Error::CouldNotLower)?;
                let center = pts.len() + pending.len();
                pending.push((uv, pos));
                for tri in [[a, b, center], [b, c, center], [c, a, center]] { next.push(tri); next_clean.push(u8::MAX); }
            }
        }
        if pts.len() + pending.len() > 1_000_000 { return Err(Error::RefinementLimit); }
        for (uv, pos) in pending {
            pts.push((uv.x, uv.y));
            surf_pos.push(pos);
            verts.push(mesh::Vertex { pos, norm: DVec3::zeros(), color: face_color });
        }
        *triangles = next;
        clean_mask = next_clean;
    }
    Err(Error::RefinementLimit)
}

fn step_knot_vector(degree: i64, knots: &[ParameterValue], mults: &[i64]) -> Result<KnotVector, Error> {
    let ks: Vec<f64> = knots.iter().map(|k| k.0).collect();
    let ms: Vec<usize> = mults.iter().map(|&m| m.try_into().map_err(|_| Error::NumericConversion("negative spline multiplicity"))).collect::<Result<_, _>>()?;
    Ok(KnotVector::from_multiplicities(degree.try_into().map_err(|_| Error::NumericConversion("negative spline degree"))?, &ks, &ms))
}

fn circle_knots() -> KnotVector {
    KnotVector::from_multiplicities(2, &[0.0, 0.25, 0.5, 0.75, 1.0], &[3, 2, 2, 2, 3])
}

fn bspline_curve(s: &StepFile, cid: ap214::Curve, reject_self_intersect: bool) -> Result<(bool, KnotVector, Vec<DVec4>), Error> {
    let (b, weights) = match &s[cid] {
        Entity::BSplineCurveWithKnots(b) => (b, None),
        Entity::ComplexEntity(parts) => {
            let b = parts.iter().find_map(|e| if let Entity::BSplineCurveWithKnots(b) = e { Some(b) } else { None }).ok_or(Error::UnknownCurveType)?;
            let r = parts.iter().find_map(|e| if let Entity::RationalBSplineCurve(r) = e { Some(r) } else { None }).ok_or(Error::UnknownCurveType)?;
            (b, Some(&r.weights_data))
        }
        _ => return Err(Error::UnknownCurveType),
    };
    if reject_self_intersect && weights.is_none() && b.self_intersect.0 == Some(true) { return Err(Error::SelfIntersectingCurve); }
    let pts = control_points_1d(s, &b.control_points_list)?;
    let ctrl = match weights {
        None => pts.into_iter().map(|p| DVec4::new(p.x, p.y, p.z, 1.0)).collect(),
        Some(ws) => pts.into_iter().zip(ws).map(|(p, &w)| DVec4::new(p.x * w, p.y * w, p.z * w, w)).collect(),
    };
    Ok((b.closed_curve.0 != Some(true), step_knot_vector(b.degree, &b.knots, &b.knot_multiplicities)?, ctrl))
}

fn homogeneous_curve(s: &StepFile, cid: ap214::Curve) -> Result<(bool, KnotVector, Vec<DVec4>), Error> {
    match &s[cid] {
        Entity::Circle(c) => conic_curve(s, c.position.cast(), c.radius.0 .0 .0, c.radius.0 .0 .0),
        Entity::Ellipse(c) => conic_curve(s, c.position.cast(), c.semi_axis_1.0 .0 .0, c.semi_axis_2.0 .0 .0),
        _ => bspline_curve(s, cid, false),
    }
}

fn conic_curve(s: &StepFile, pos: Axis2Placement3d, a: f64, b: f64) -> Result<(bool, KnotVector, Vec<DVec4>), Error> {
    let (center, axis, x) = axis2_placement_3d(s, pos)?;
    let z = axis.normalize();
    let x = (x - z * x.dot(&z)).normalize();
    let y = z.cross(&x);
    let q = std::f64::consts::FRAC_1_SQRT_2;
    let pts = CIRCLE_CONTROLS.iter().enumerate().map(|(i, &(u, v))| {
        let w = if i % 2 == 0 { 1.0 } else { q };
        let p = center + x * (a * u) + y * (b * v);
        DVec4::new(p.x * w, p.y * w, p.z * w, w)
    }).collect();
    Ok((false, circle_knots(), pts))
}

fn revolution_surface(open: bool, knots: KnotVector, ctrl: Vec<DVec4>, origin: DVec3, axis: DVec3) -> Result<Surface, Error> {
    if axis.norm_squared() == 0.0 { return Err(Error::InvalidGeometry("zero revolution axis")); }
    let axis = axis.normalize();
    let q = std::f64::consts::FRAC_1_SQRT_2;
    let controls = CIRCLE_CONTROLS.iter().enumerate().map(|(j, &(x, y))| {
        let wj = if j % 2 == 0 { 1.0 } else { q };
        ctrl.iter().map(|h| {
            let p = h.xyz() / h.w;
            let axial = origin + axis * (p - origin).dot(&axis);
            let radial = p - axial;
            let pt = axial + radial * x + axis.cross(&radial) * y;
            let w = h.w * wj;
            DVec4::new(pt.x * w, pt.y * w, pt.z * w, w)
        }).collect()
    }).collect();
    Ok(Surface::new_nurbs(NurbsSurface::new(false, open, circle_knots(), knots, controls)))
}

fn get_surface(s: &StepFile, surf: ap214::Surface, boundary: &[mesh::Vertex]) -> Result<Surface, Error> {
    match &s[surf] {
        Entity::Plane(p) => Surface::new_plane(axis2_placement_3d(s, p.position)?.1),
        Entity::SphericalSurface(c) => Surface::new_sphere(axis2_placement_3d(s, c.position)?.0, c.radius.0 .0 .0),
        Entity::CylindricalSurface(c) => { let (l, a, r) = axis2_placement_3d(s, c.position)?; Surface::new_cylinder(a, r, l, c.radius.0 .0 .0) }
        Entity::ConicalSurface(c) => { let (l, a, r) = axis2_placement_3d(s, c.position)?; Surface::new_cone(a, r, l, c.semi_angle.0) }
        Entity::ToroidalSurface(c) => { let (l, a, r) = axis2_placement_3d(s, c.position)?; Surface::new_torus(l, a, r, c.major_radius.0 .0 .0, c.minor_radius.0 .0 .0) }
        Entity::DegenerateToroidalSurface(c) => {
            let (origin, axis, radial) = axis2_placement_3d(s, c.position)?;
            let (maj, min) = (c.major_radius.0 .0 .0, c.minor_radius.0 .0 .0);
            if !(0.0 < maj && maj < min) { return Err(Error::InvalidGeometry("degenerate torus requires 0 < major < minor")); }
            let major = if c.select_outer { maj } else { -maj };
            let axis = axis.normalize();
            let radial = (radial - axis * radial.dot(&axis)).normalize();
            let pole = (-major / min).acos();
            let mut range = (f64::INFINITY, f64::NEG_INFINITY);
            for v in boundary {
                let off = v.pos - origin;
                let h = off.dot(&axis);
                let rad = (off - axis * h).norm();
                let ang = if rad == 0.0 { pole.copysign(h) } else { h.atan2(rad - major).clamp(-pole, pole) };
                range = (range.0.min(ang), range.1.max(ang));
            }
            if range.0 >= range.1 { range = (-pole, pole); }
            let spans = ((range.1 - range.0) / std::f64::consts::FRAC_PI_2).ceil() as usize;
            let mut angles: Vec<_> = (0..=spans).map(|i| range.0 + (range.1 - range.0) * i as f64 / spans as f64).collect();
            angles[spans] = range.1;
            let controls = (0..=2 * spans).map(|i| {
                let (ang, w) = if i % 2 == 0 { (angles[i / 2], 1.0) } else {
                    let (a, b) = (angles[i / 2], angles[i / 2 + 1]);
                    ((a + b) * 0.5, ((b - a) * 0.5).cos())
                };
                let r = if i % 2 == 0 && ang.abs() == pole { 0.0 } else { major + min * ang.cos() / w };
                let p = origin + radial * r + axis * (min * ang.sin() / w);
                DVec4::new(p.x * w, p.y * w, p.z * w, w)
            }).collect();
            let ks: Vec<_> = (0..=spans).map(|i| i as f64 / spans as f64).collect();
            let mut ms = vec![2; spans + 1]; ms[0] = 3; ms[spans] = 3;
            revolution_surface(true, KnotVector::from_multiplicities(2, &ks, &ms), controls, origin, axis)
        }
        Entity::SurfaceOfLinearExtrusion(e) => {
            let v = s.entity(e.extrusion_axis).ok_or(Error::InvalidStepEntity("Vector"))?;
            let vec = direction(s, v.orientation)?.normalize() * v.magnitude.0;
            let denom = vec.norm_squared();
            if denom == 0.0 { return Err(Error::InvalidGeometry("zero extrusion vector")); }
            if let Entity::Line(line) = &s[e.swept_curve] {
                return Surface::new_plane(line_origin_dir(s, line)?.1.cross(&vec));
            }
            let (open, knots, ctrl) = homogeneous_curve(s, e.swept_curve)?;
            let mut range = (f64::INFINITY, f64::NEG_INFINITY);
            for h in &ctrl {
                let p = h.xyz() / h.w;
                for b in boundary { let t = (b.pos - p).dot(&vec) / denom; range = (range.0.min(t), range.1.max(t)); }
            }
            if !range.0.is_finite() || range.0 == range.1 { return Err(Error::InvalidGeometry("extrusion has empty parameter range")); }
            let controls = ctrl.into_iter().map(|h| {
                let shift = |t| h + DVec4::new(vec.x * h.w * t, vec.y * h.w * t, vec.z * h.w * t, 0.0);
                vec![shift(range.0), shift(range.1)]
            }).collect();
            Ok(Surface::new_nurbs(NurbsSurface::new(open, true, knots, KnotVector::from_multiplicities(1, &[range.0, range.1], &[2, 2]), controls)))
        }
        Entity::SurfaceOfRevolution(r) => {
            let pl = s.entity(r.axis_position).ok_or(Error::InvalidStepEntity("Axis1Placement"))?;
            let (origin, axis) = (cartesian_point(s, pl.location)?, direction(s, pl.axis.ok_or(Error::MissingStepField("Axis1Placement.axis"))?)?);
            let (open, knots, ctrl) = if let Entity::Line(line) = &s[r.swept_curve] {
                let (p, dir) = line_origin_dir(s, line)?;
                let up = axis.normalize();
                let rise = dir.dot(&up);
                // A line perpendicular to the axis sweeps a plane twice, once from each side of
                // the axis and with opposite normals. Take the side that has the line's origin.
                if rise.abs() < 1e-6 {
                    return Surface::new_plane(if (p - origin).dot(&dir) < -1e-7 { axis } else { -axis });
                }
                // Any other line meets each height along the axis once.
                let ts = boundary.iter().map(|b| (b.pos - p).dot(&up) / rise);
                let (t0, t1) = (ts.clone().fold(f64::INFINITY, f64::min), ts.fold(f64::NEG_INFINITY, f64::max));
                if !(t0 < t1) { return Err(Error::InvalidGeometry("revolution has empty parameter range")); }
                let ctrl = [t0, t1].iter().map(|&t| (p + dir * t).push(1.0)).collect();
                (true, KnotVector::from_multiplicities(1, &[t0, t1], &[2, 2]), ctrl)
            } else {
                homogeneous_curve(s, r.swept_curve)?
            };
            revolution_surface(open, knots, ctrl, origin, axis)
        }
        Entity::BSplineSurfaceWithKnots(b) => build_nurbs_surface(s, b, None),
        Entity::ComplexEntity(v) if v.len() == 2 => {
            let (Entity::BSplineSurfaceWithKnots(b), Entity::RationalBSplineSurface(r)) = (&v[0], &v[1]) else { return Err(Error::UnknownSurfaceType) };
            build_nurbs_surface(s, b, Some(&r.weights_data))
        }
        e => { warn!("Unsupported surface {:?}", e); Err(Error::UnknownSurfaceType) }
    }
}

fn build_nurbs_surface(s: &StepFile, b: &BSplineSurfaceWithKnots_, weights: Option<&[Vec<f64>]>) -> Result<Surface, Error> {
    let pts = control_points_2d(s, &b.control_points_list)?;
    let ctrl = match weights {
        None => pts.into_iter().map(|r| r.into_iter().map(|p| DVec4::new(p.x, p.y, p.z, 1.0)).collect()).collect(),
        Some(ws) => pts.into_iter().zip(ws).map(|(r, wr)| r.into_iter().zip(wr).map(|(p, &w)| DVec4::new(p.x * w, p.y * w, p.z * w, w)).collect()).collect(),
    };
    Ok(Surface::new_nurbs(NurbsSurface::new(
        b.u_closed.0 != Some(true), b.v_closed.0 != Some(true),
        step_knot_vector(b.u_degree, &b.u_knots, &b.u_multiplicities)?,
        step_knot_vector(b.v_degree, &b.v_knots, &b.v_multiplicities)?, ctrl,
    )))
}

fn control_points_1d(s: &StepFile, row: &[CartesianPoint]) -> Result<Vec<DVec3>, Error> { row.iter().map(|&p| cartesian_point(s, p)).collect() }
fn control_points_2d(s: &StepFile, rows: &[Vec<CartesianPoint>]) -> Result<Vec<Vec<DVec3>>, Error> { rows.iter().map(|r| control_points_1d(s, r)).collect() }
fn bound_loop<'a>(s: &StepFile<'a>, b: FaceBound<'a>) -> Result<(Loop<'a>, bool), Error> {
    match &s[b] {
        Entity::FaceBound(b) => Ok((b.bound, b.orientation)),
        Entity::FaceOuterBound(b) => Ok((b.bound, b.orientation)),
        _ => Err(Error::InvalidStepEntity("FaceBound")),
    }
}

fn poly_loop_face(s: &StepFile, geom: ap214::Surface, same_sense: bool, bounds: &[FaceBound], color: DVec3, mesh: &mut Mesh) -> Result<(), Error> {
    let Entity::Plane(plane) = &s[geom] else { return Err(Error::UnknownSurfaceType) };
    let (_, axis, _) = axis2_placement_3d(s, plane.position)?;
    let norm = axis.try_normalize(0.0).ok_or(Error::SingularTransform("plane normal"))? * if same_sense { 1.0 } else { -1.0 };
    let d = axis.iamax();
    let [x, y] = [(d + 1) % 3, (d + 2) % 3];
    let flip = (axis[d] < 0.0) == same_sense;
    let mut contours = Vec::with_capacity(bounds.len());
    for &b in bounds {
        let Entity::PolyLoop(l) = &s[bound_loop(s, b)?.0] else { return Err(Error::InvalidStepEntity("FaceBound.bound")) };
        let start = mesh.verts.len();
        for &p in &l.polygon { mesh.verts.push(mesh::Vertex { pos: cartesian_point(s, p)?, norm, color }); }
        contours.push((start..mesh.verts.len()).chain([start]).collect::<Vec<_>>());
    }
    let pts: Vec<_> = mesh.verts.iter().map(|v| (v.pos[x], v.pos[y])).collect();
    let tris = match pts[..] {
        [a, b, c] if contours.len() == 1 => vec![if (b.0 - a.0) * (c.1 - a.1) >= (b.1 - a.1) * (c.0 - a.0) { (0, 1, 2) } else { (0, 2, 1) }],
        _ => cdt::triangulate_contours(&pts, &contours)?,
    };
    for (a, b, c) in tris {
        let (b, c) = if flip { (c, b) } else { (b, c) };
        mesh.triangles.push(Triangle { verts: U32Vec3::new(a as u32, b as u32, c as u32) });
    }
    if mesh.triangles.is_empty() { return Err(Error::InvalidGeometry("empty face tessellation")); }
    Ok(())
}

fn face_bound(
    s: &StepFile, b: FaceBound, edge_uses: &mut FastMap<usize, (usize, usize)>,
    tolerance: f64, edge_samples: &FastMap<usize, Vec<DVec3>>,
) -> Result<(Vec<DVec3>, usize), Error> {
    let (bound, orientation) = bound_loop(s, b)?;
    match &s[bound] {
        Entity::EdgeLoop(e) => {
            let mut out = Vec::new();
            for (i, id) in e.edge_list.iter().enumerate() {
                if i > 0 { out.pop(); }
                let edge = s.entity(*id).ok_or(Error::InvalidStepEntity("OrientedEdge"))?;
                let uses = edge_uses.entry(edge.edge_element.0).or_default();
                if edge.orientation == orientation { uses.0 += 1; } else { uses.1 += 1; }
                let sampled;
                let pts = match edge_samples.get(&edge.edge_element.0) {
                    Some(p) => p,
                    None => { sampled = edge_curve(s, edge.edge_element.cast(), tolerance)?; &sampled }
                };
                if edge.orientation { out.extend_from_slice(pts); } else { out.extend(pts.iter().rev().copied()); }
            }
            if !orientation { out.reverse(); }
            Ok((out, e.edge_list.len()))
        }
        Entity::VertexLoop(v) => Ok((vec![vertex_point(s, v.loop_vertex)?], 0)),
        _ => Err(Error::InvalidStepEntity("FaceBound.bound")),
    }
}

fn sample_edges(s: &StepFile, faces: &[Face], tolerance: f64) -> FastMap<usize, Vec<DVec3>> {
    let (mut ids, mut zero_length) = (Vec::new(), FastSet::default());
    let loops = faces.iter()
        .filter_map(|f| match &s[*f] { Entity::AdvancedFace(f) => Some(&f.bounds[..]), Entity::FaceSurface(f) => Some(&f.bounds[..]), _ => None })
        .flatten()
        .filter_map(|b| match &s[*b] { Entity::FaceBound(b) => Some(b.bound), Entity::FaceOuterBound(b) => Some(b.bound), _ => None })
        .filter_map(|l| if let Entity::EdgeLoop(e) = &s[l] { Some(&e.edge_list[..]) } else { None });
    for edge_list in loops {
        let start = ids.len();
        ids.extend(edge_list.iter().filter_map(|e| s.entity(*e).map(|edge| edge.edge_element.0)));
        zero_length_arcs(s, &ids[start..], &mut zero_length);
    }
    ids.sort_unstable();
    ids.dedup();
    map_slice(&ids, |&id| {
        let mut points = edge_curve(s, EdgeCurve::new(id), tolerance).ok()?;
        if zero_length.contains(&id) { points.truncate(1); }
        Some((id, points))
    }).into_iter().flatten().collect()
}

/// Find the arcs of one loop that start and end at the same point without
/// going around.
///
/// Two vertices at one point leave it open whether the edge between them is
/// empty or the full circle; writers produce both. A full turn would retrace
/// any other arc the loop has on the same curve, so next to one it is empty.
fn zero_length_arcs(s: &StepFile, ids: &[usize], zero_length: &mut FastSet<usize>) {
    let arcs: Vec<_> = ids.iter().filter_map(|&id| {
        let ec = s.entity(EdgeCurve::new(id))?;
        let cid = curve_3d(s, ec.edge_geometry);
        if ec.edge_start == ec.edge_end || !matches!(&s[cid], Entity::Circle(_) | Entity::Ellipse(_)) { return None; }
        let coincident = vertex_point(s, ec.edge_start).ok()? == vertex_point(s, ec.edge_end).ok()?;
        Some((id, cid, coincident))
    }).collect();
    for &(id, cid, coincident) in &arcs {
        if coincident && arcs.iter().any(|&(_, other, closed)| other == cid && !closed) { zero_length.insert(id); }
    }
}

fn curve_3d<'a>(s: &StepFile<'a>, mut cid: ap214::Curve<'a>) -> ap214::Curve<'a> {
    loop {
        match &s[cid] {
            Entity::SurfaceCurve(sc) => cid = sc.curve_3d,
            Entity::SeamCurve(sc) => cid = sc.curve_3d,
            _ => return cid,
        }
    }
}

fn edge_curve(s: &StepFile, e: EdgeCurve, tolerance: f64) -> Result<Vec<DVec3>, Error> {
    let ec = s.entity(e).ok_or(Error::InvalidStepEntity("EdgeCurve"))?;
    let (u, v) = (vertex_point(s, ec.edge_start)?, vertex_point(s, ec.edge_end)?);
    let cid = curve_3d(s, ec.edge_geometry);
    if let Entity::Line(line) = &s[cid] {
        let (origin, dir) = line_origin_dir(s, line)?;
        if ec.edge_start == ec.edge_end || u == v { return Ok(vec![u]); }
        let d2 = dir.norm_squared();
        let (pu, pv) = (origin + dir * ((u - origin).dot(&dir) / d2), origin + dir * ((v - origin).dot(&dir) / d2));
        let close = |a: DVec3, b: DVec3| (a - b).norm() <= 1e-12 * a.norm().max(b.norm()).max(1.0);
        return Ok(if close(pu, u) && close(pv, v) { vec![u, v] } else { Curve::attach_endpoints(vec![pu, pv], u, v) });
    }
    build_curve(s, ec, cid)?.build(u, v, ec.edge_start == ec.edge_end, tolerance)
}

fn build_curve(s: &StepFile, ec: &ap214::EdgeCurve_, cid: ap214::Curve) -> Result<Curve, Error> {
    let closed = ec.edge_start == ec.edge_end;
    Ok(match &s[cid] {
        Entity::Circle(c) => { let (l, a, r) = axis2_placement_3d(s, c.position.cast())?; Curve::new_circle(l, a, r, c.radius.0 .0 .0, closed, ec.same_sense)? }
        Entity::Ellipse(c) => { let (l, a, r) = axis2_placement_3d(s, c.position.cast())?; Curve::new_ellipse(l, a, r, c.semi_axis_1.0 .0 .0, c.semi_axis_2.0 .0 .0, closed, ec.same_sense)? }
        Entity::Hyperbola(c) => { let (l, a, r) = axis2_placement_3d(s, c.position.cast())?; Curve::new_hyperbola(l, a, r, c.semi_axis.0 .0 .0, c.semi_imag_axis.0 .0 .0)? }
        Entity::Parabola(c) => { let (l, a, r) = axis2_placement_3d(s, c.position.cast())?; Curve::new_parabola(l, a, r, c.focal_dist.0)? }
        Entity::BSplineCurveWithKnots(_) | Entity::ComplexEntity(_) => {
            let (open, knots, ctrl) = bspline_curve(s, cid, true)?;
            Curve::Spline { curve: NurbsCurve::new(open, knots, ctrl), dir: ec.same_sense }
        }
        e => { warn!("Unsupported curve {:?}", e); return Err(Error::UnknownCurveType) }
    })
}

fn vertex_point(s: &StepFile, v: Vertex) -> Result<DVec3, Error> {
    cartesian_point(s, s.entity(v.cast::<VertexPoint_>()).ok_or(Error::InvalidStepEntity("VertexPoint"))?.vertex_geometry.cast())
}

pub(crate) fn cancel_retraced_edges(pts: &[(f64, f64)], edges: &mut Vec<(usize, usize)>) {
    if edges.len() <= 1 { return; }
    let mut verts: FastMap<(u64, u64), usize> = FastMap::default();
    let canon: Vec<_> = pts.iter().enumerate().map(|(i, &(x, y))| *verts.entry((f64_bits(x), f64_bits(y))).or_insert(i)).collect();
    let (mut segs, mut out, mut odd) = (FastMap::default(), Vec::new(), Vec::new());
    for &(a, b) in edges.iter() {
        let (a, b) = (canon[a], canon[b]);
        if a == b { continue; }
        let idx = *segs.entry(edge_key(a, b)).or_insert_with(|| { out.push((a, b)); odd.push(false); out.len() - 1 });
        odd[idx] ^= true;
    }
    *edges = out.into_iter().zip(odd).filter_map(|(e, o)| o.then_some(e)).collect();
}

fn retain_interior_samples(pts: &mut Vec<(f64, f64)>, verts: &mut Vec<mesh::Vertex>, edges: &[(usize, usize)], first: usize) {
    let coord = |(x, y)| robust::Coord { x, y };
    let scale = pts[..first].iter().fold(1.0_f64, |s, &(x, y)| s.max(x.abs()).max(y.abs()));
    let tol2 = (1e-9 * scale).powi(2);
    let mut end = first;
    for i in first..pts.len() {
        let p = pts[i];
        if pts[..end].iter().any(|&(qx, qy)| (p.0 - qx).powi(2) + (p.1 - qy).powi(2) <= tol2) || edges.iter().any(|&(a, b)| {
            let (a, b) = (pts[a], pts[b]);
            p.0 >= a.0.min(b.0) && p.0 <= a.0.max(b.0) && p.1 >= a.1.min(b.1) && p.1 <= a.1.max(b.1)
                && robust::orient2d(coord(a), coord(b), coord(p)) == 0.0
        }) { continue; }
        pts[end] = p; verts[end] = verts[i]; end += 1;
    }
    pts.truncate(end); verts.truncate(end);
}

fn resolve_crossing_edges(pts: &mut Vec<(f64, f64)>, edges: &mut Vec<(usize, usize, bool)>, verts: &mut Vec<mesh::Vertex>) {
    if edges.len() <= 2 { return; }
    let key = |(x, y): (f64, f64)| (f64_bits(x), f64_bits(y));
    let coord = |(x, y)| robust::Coord { x, y };
    let opp = |a: f64, b: f64| (a < 0.0 && b > 0.0) || (a > 0.0 && b < 0.0);
    let mut vmap: Option<FastMap<(u64, u64), usize>> = None;
    loop {
        let mut boxes: Vec<_> = edges.iter().enumerate().map(|(i, &(a, b, _))| {
            let ((ax, ay), (bx, by)) = (pts[a], pts[b]);
            (ax.min(bx), ax.max(bx), ay.min(by), ay.max(by), i)
        }).collect();
        boxes.sort_unstable_by(|p, q| p.0.total_cmp(&q.0));
        let mut splits: Vec<Vec<([f64; 2], usize)>> = Vec::new();
        for bi in 0..boxes.len() {
            let (_, xmax_i, ymin_i, ymax_i, ei) = boxes[bi];
            for bj in bi + 1..boxes.len() {
                let (xmin_j, _, ymin_j, ymax_j, ej) = boxes[bj];
                if xmin_j > xmax_i { break; }
                if ymin_j > ymax_i || ymax_j < ymin_i { continue; }
                let (i, j) = if (edges[ei].2, std::cmp::Reverse(ei)) >= (edges[ej].2, std::cmp::Reverse(ej)) { (ei, ej) } else { (ej, ei) };
                if edges[i].0 == edges[j].0 || edges[i].0 == edges[j].1 || edges[i].1 == edges[j].0 || edges[i].1 == edges[j].1 { continue; }
                let (pa, pb, pc, pd) = (pts[edges[i].0], pts[edges[i].1], pts[edges[j].0], pts[edges[j].1]);
                let (ca, cb) = (robust::orient2d(coord(pc), coord(pd), coord(pa)), robust::orient2d(coord(pc), coord(pd), coord(pb)));
                let (ac, ad) = (robust::orient2d(coord(pa), coord(pb), coord(pc)), robust::orient2d(coord(pa), coord(pb), coord(pd)));
                if !opp(ca, cb) || !opp(ac, ad) { continue; }
                if splits.is_empty() { splits.resize_with(edges.len(), Vec::new); }
                let vm = vmap.get_or_insert_with(|| {
                    let mut m = FastMap::default();
                    for (idx, &p) in pts.iter().enumerate() { m.entry(key(p)).or_insert(idx); }
                    m
                });
                let w = |a: f64, b: f64| { let s = a.abs() + b.abs(); [b.abs() / s, a.abs() / s] };
                let (t, s_w) = (w(ca, cb), w(ac, ad));
                let (a, b, f) = if t[1] <= t[0] { (edges[i].0, edges[i].1, t[1]) } else { (edges[i].1, edges[i].0, t[0]) };
                let (qa, qb, va, vb) = (pts[a], pts[b], verts[a], verts[b]);
                let pos = va.pos + (vb.pos - va.pos) * f;
                let p = match (pos == va.pos, pos == vb.pos) {
                    (true, false) => qa, (false, true) => qb,
                    _ => (qa.0 + (qb.0 - qa.0) * f, qa.1 + (qb.1 - qa.1) * f),
                };
                let idx = *vm.entry(key(p)).or_insert_with(|| {
                    let idx = pts.len();
                    pts.push(p);
                    verts.push(mesh::Vertex { pos, norm: DVec3::zeros(), color: DVec3::zeros() });
                    idx
                });
                splits[i].push((t, idx));
                splits[j].push((s_w, idx));
            }
        }
        if splits.is_empty() { break; }
        let vm = vmap.as_ref().unwrap();
        let mut divided = Vec::new();
        for (&(a, b, bnd), sp) in edges.iter().zip(&mut splits) {
            sp.sort_by(|x, y| x.0[1].total_cmp(&y.0[1]).then(y.0[0].total_cmp(&x.0[0])).then(x.1.cmp(&y.1)));
            let mut last = vm[&key(pts[a])];
            for next in sp.iter().map(|&(_, i)| i).chain(std::iter::once(vm[&key(pts[b])])) {
                if next != last { divided.push((last, next, bnd)); }
                last = next;
            }
        }
        *edges = divided;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_edges_that_cannot_meet_tolerance_hit_refinement_limit() {
        // No amount of interior subdivision can move these three chords
        // onto the unit sphere. Their midpoints are about 0.29 inside it.
        let mut verts: Vec<_> = [DVec3::x(), DVec3::y(), DVec3::z()].iter().map(|&pos| mesh::Vertex {
            pos, norm: pos, color: DVec3::zeros(),
        }).collect();
        let prepared = Surface::new_sphere(DVec3::zeros(), 1.0).unwrap()
            .prepare(&verts, &[(0, 1), (1, 2), (2, 0)], true, 0.0, false).unwrap();
        let mut pts = prepared.lower_verts(&verts).unwrap();
        let mut triangles = vec![[0, 1, 2]];
        let result = refine_surface_mesh(&prepared, &mut pts, &mut verts, &mut triangles, DVec3::zeros(), 0.2);
        assert_eq!(result, Err(Error::RefinementLimit));
        assert!(verts.len() < 10_000);
    }

    #[test]
    fn flat_spline_with_uneven_knots_needs_no_refinement() {
        // The first 0.1% of the trimmed U interval covers 99% of its width.
        let rows = [-10.0, 0.0, 0.99, 1.0].iter().map(|&x| {
            vec![DVec4::new(x, 0.0, 0.0, 1.0), DVec4::new(x, 1.0, 0.0, 1.0)]
        }).collect();
        let surface = Surface::new_nurbs(NurbsSurface::new(true, true,
            KnotVector::from_multiplicities(1, &[-1.0, 0.0, 0.001, 1.0], &[2, 1, 1, 2]),
            KnotVector::from_multiplicities(1, &[0.0, 1.0], &[2, 2]), rows));
        let mut verts: Vec<_> = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)].iter().map(|&(x, y)| mesh::Vertex {
            pos: DVec3::new(x, y, 0.), norm: DVec3::z(), color: DVec3::zeros(),
        }).collect();
        let prepared = surface.prepare(&verts, &[], true, 0.0, false).unwrap();
        let mut pts = prepared.lower_verts(&verts).unwrap();
        let mut triangles = vec![[0, 1, 2], [2, 3, 0]];
        refine_surface_mesh(&prepared, &mut pts, &mut verts, &mut triangles, DVec3::zeros(), 0.01).unwrap();
        assert_eq!(triangles, [[0, 1, 2], [2, 3, 0]]);
        assert_eq!(verts.len(), 4);
    }

    #[test]
    fn retain_interior_samples_dedups_against_cancelled_and_periodic_points() {
        let mut pts = vec![
            (0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0),
            (1.0, 1.0),                               // cancelled seam vertex (not in edges)
            (1.0, 1.0 + 5e-17),                       // ULP-near cancelled seam vertex
            (0.5, 0.5),                               // valid Steiner sample
            (0.5 - 1.4e-17, 0.5),                     // periodic wrap duplicate of earlier Steiner
            (1.5, 1.5),                               // valid distinct Steiner sample
        ];
        let mut verts: Vec<_> = pts.iter().map(|&(x, y)| mesh::Vertex {
            pos: DVec3::new(x, y, 0.0), norm: DVec3::zeros(), color: DVec3::zeros(),
        }).collect();
        retain_interior_samples(&mut pts, &mut verts, &[(0, 1), (1, 2), (2, 3), (3, 0)], 5);
        assert_eq!(pts.len(), 7);
        assert_eq!(verts.len(), 7);
        assert_eq!(&pts[5..], &[(0.5, 0.5), (1.5, 1.5)]);
    }

    #[test]
    fn share_splits_only_splits_boundary_edges() {
        let verts = [
            DVec3::new(0.0, 0.0, 0.0), DVec3::new(2.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0), DVec3::new(1.0, 1.0, 0.0),
        ].iter().map(|&pos| mesh::Vertex { pos, norm: DVec3::z(), color: DVec3::zeros() }).collect::<Vec<_>>();
        let uv = vec![(0.0, 0.0), (2.0, 0.0), (1.0, 0.0), (1.0, 1.0)];
        let prepared = Surface::new_plane(DVec3::z()).unwrap().prepare(&verts, &[], true, 0.0, false).unwrap();
        let mut face = MeshedFace {
            mesh: Mesh {
                verts: verts.clone(),
                triangles: vec![
                    Triangle { verts: U32Vec3::new(0, 1, 2) },
                    Triangle { verts: U32Vec3::new(1, 0, 3) },
                ],
            },
            splits: Vec::new(),
            boundary: Some((prepared, true, uv)),
        };
        let mut splits = FastSet::default();
        splits.insert(segment(verts[0].pos, verts[1].pos)); // interior edge shared by both triangles
        face.share_splits(&splits);
        assert_eq!(face.mesh.triangles.len(), 2);
    }

    #[test]
    fn try_triangulate_convex_rejects_concave_vertex_at_any_rotation() {
        let dart = [(0.0, 1.0), (1.0, 0.0), (0.0, 5.0), (-1.0, 0.0)];
        for rot in 0..dart.len() {
            let mut ccw = dart;
            ccw.rotate_left(rot);
            assert!(
                try_triangulate_convex(&ccw).is_none(),
                "concave dart rotated by {} must fall back to CDT",
                rot
            );
            let mut cw = ccw;
            cw.reverse();
            assert!(
                try_triangulate_convex(&cw).is_none(),
                "reversed concave dart rotated by {} must fall back to CDT",
                rot
            );
        }

        // Collinear closing turn at vertex 0 must also be rejected.
        assert!(try_triangulate_convex(&[(1.0, 0.0), (2.0, 0.0), (1.0, 2.0), (0.0, 0.0)]).is_none());

        // Strictly convex quad succeeds in both windings and picks the shorter diagonal.
        let rect = [(0.0, 0.0), (3.0, 0.0), (2.0, 1.0), (0.0, 1.0)];
        let tris = try_triangulate_convex(&rect).expect("convex quad should use fast path");
        assert_eq!(tris.len(), 2);
        let mut rect_cw = rect;
        rect_cw.reverse();
        assert_eq!(try_triangulate_convex(&rect_cw).unwrap().len(), 2);
    }
}
