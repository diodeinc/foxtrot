use step::step_file::StepFile;
use triangulate::colored_mesh::{tessellate_step_bytes, SurfaceMaterial, TessellatedMesh};
use triangulate::triangulate::triangulate;

#[test]
fn checked_in_models_tessellate_without_errors() {
    for name in &["abstract_pca.step", "cube_hole.step", "cuboid.step"] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../examples")
            .join(name);
        let data = std::fs::read(path).expect("Could not read example model");
        let flat = StepFile::strip_flatten(&data).unwrap();
        let step = StepFile::parse(&flat).unwrap();
        let (mesh, stats) = triangulate(&step);

        assert!(!mesh.triangles.is_empty(), "{} produced no triangles", name);
        assert!(stats.num_faces > 0, "{} contained no faces", name);
        assert_eq!(stats.num_errors(), 0, "{} had tessellation errors", name);
        assert_eq!(stats.num_panics(), 0, "{} had tessellation panics", name);

        // The models are closed solids. Faces that share an edge share its
        // points, so every edge borders exactly two triangles.
        let mut ids = std::collections::HashMap::new();
        let id: Vec<usize> = mesh
            .verts
            .iter()
            .map(|v| {
                let next = ids.len();
                *ids.entry([v.pos.x, v.pos.y, v.pos.z].map(f64::to_bits)).or_insert(next)
            })
            .collect();
        let mut uses = std::collections::HashMap::new();
        for t in &mesh.triangles {
            let [a, b, c] = [t.verts.x, t.verts.y, t.verts.z].map(|i| id[i as usize]);
            for (p, q) in [(a, b), (b, c), (c, a)] {
                *uses.entry((p.min(q), p.max(q))).or_insert(0) += 1;
            }
        }
        let open = uses.values().filter(|&&n| n != 2).count();
        assert_eq!(open, 0, "{} has {} edges without exactly two triangles", name, open);
    }
}

const CUBOID: &str = include_str!("../../examples/cuboid.step");

fn tessellate(text: &str) -> TessellatedMesh {
    let (mesh, stats) = tessellate_step_bytes(text.as_bytes()).unwrap();
    assert!(stats.is_complete(), "{:?}", stats.failures);
    assert_eq!(stats.num_faces, 6);
    mesh
}

fn add_entities(text: &str, entities: &str) -> String {
    let end = text.rfind("ENDSEC;").unwrap();
    format!("{}\n{}\n{}", &text[..end], entities, &text[end..])
}

fn geometry(mesh: &TessellatedMesh) -> Vec<[[u32; 6]; 3]> {
    let mut triangles = Vec::new();
    for sub in &mesh.submeshes {
        for tri in sub.indices.chunks_exact(3) {
            triangles.push(std::array::from_fn(|i| {
                let p = sub.positions[tri[i] as usize];
                let n = sub.normals[tri[i] as usize];
                [p[0], p[1], p[2], n[0], n[1], n[2]].map(f32::to_bits)
            }));
        }
    }
    triangles.sort();
    triangles
}

#[test]
fn color_only_and_mixed_styles_keep_defaults_and_geometry() {
    let plain = tessellate(CUBOID);
    assert_eq!(plain.submeshes.len(), 1);
    assert_eq!(plain.submeshes[0].color, [157. / 255., 207. / 255., 237. / 255., 1.]);
    assert_eq!(plain.submeshes[0].material, SurfaceMaterial::default());
    assert_eq!(plain.submeshes[0].indices.len(), 36);

    let mixed = CUBOID
        .replace("(#114),#121", "(#204,#114),#121")
        .replace("#116=SURFACE_SIDE_STYLE('',(#117));", "#116=SURFACE_SIDE_STYLE('',(#202,#117));")
        .replace("#118=FILL_AREA_STYLE('',(#119));", "#118=FILL_AREA_STYLE('',(#119,#203));");
    let mixed = tessellate(&add_entities(&mixed, "
        #200=CURVE_STYLE('',#201,POSITIVE_LENGTH_MEASURE(0.1),#120);
        #201=DRAUGHTING_PRE_DEFINED_CURVE_FONT('continuous');
        #202=SURFACE_STYLE_BOUNDARY(#200);
        #203=FILL_AREA_STYLE_COLOUR('another fill',#120);
        #204=PRESENTATION_STYLE_ASSIGNMENT((#200));
    "));
    assert_eq!(mixed.submeshes.len(), 1);
    assert_eq!(mixed.submeshes[0].color, plain.submeshes[0].color);
    assert_eq!(mixed.submeshes[0].material, SurfaceMaterial::default());
    assert_eq!(geometry(&mixed), geometry(&plain));

    let unstyled = tessellate(&CUBOID.replace(
        "#184=MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION('',(#113),\n#185);", ""));
    assert_eq!(unstyled.submeshes[0].color, [128. / 255., 128. / 255., 128. / 255., 1.]);
    assert_eq!(unstyled.submeshes[0].material, SurfaceMaterial::default());
    assert_eq!(geometry(&unstyled), geometry(&plain));
}

#[test]
fn rendering_properties_preserve_authored_values_without_changing_geometry() {
    let styled = CUBOID.replace("#116=SURFACE_SIDE_STYLE('',(#117));",
        "#116=SURFACE_SIDE_STYLE('',(#117,#210));");
    let styled = add_entities(&styled, "
        #210=SURFACE_STYLE_RENDERING_WITH_PROPERTIES(.NORMAL_SHADING.,#213,(#211,#212));
        #211=SURFACE_STYLE_REFLECTANCE_AMBIENT_DIFFUSE_SPECULAR(0.1,0.5,0.35,256.,#214);
        #212=SURFACE_STYLE_TRANSPARENT(0.3);
        #213=COLOUR_RGB('',0.8,0.4,0.2);
        #214=COLOUR_RGB('',0.9,0.6,0.3);
    ");
    let mesh = tessellate(&styled);
    assert_eq!(mesh.submeshes.len(), 1);
    let sub = &mesh.submeshes[0];
    assert_eq!(sub.color, [0.8, 0.4, 0.2, 0.7]);
    assert_eq!(sub.material, SurfaceMaterial {
        opacity: Some(0.7),
        diffuse_strength: Some(0.5),
        specular_color: Some([0.9, 0.6, 0.3]),
        specular_strength: Some(0.35),
        shininess: Some(256.),
    });
    assert_eq!(geometry(&mesh), geometry(&tessellate(CUBOID)));

    let rendering_only = styled.replace("(#117,#210)", "(#210)");
    assert_eq!(tessellate(&rendering_only).submeshes[0].material, sub.material);
    let diffuse_only = styled.replace(
        "SURFACE_STYLE_REFLECTANCE_AMBIENT_DIFFUSE_SPECULAR(0.1,0.5,0.35,256.,#214)",
        "SURFACE_STYLE_REFLECTANCE_AMBIENT_DIFFUSE(0.1,0.5)");
    let diffuse = tessellate(&diffuse_only);
    assert_eq!(diffuse.submeshes[0].color, sub.color);
    assert_eq!(diffuse.submeshes[0].material, SurfaceMaterial {
        opacity: Some(0.7), diffuse_strength: Some(0.5), ..SurfaceMaterial::default()
    });
    let simple = styled.replace(
        "SURFACE_STYLE_RENDERING_WITH_PROPERTIES(.NORMAL_SHADING.,#213,(#211,#212))",
        "SURFACE_STYLE_RENDERING(.NORMAL_SHADING.,#213)");
    let simple = tessellate(&simple);
    assert_eq!(simple.submeshes[0].color, [0.8, 0.4, 0.2, 1.]);
    assert_eq!(simple.submeshes[0].material, SurfaceMaterial::default());
    for (transparency, opacity) in [("0.", 1.), ("1.", 0.)] {
        let boundary = styled.replace("0.35,256.", "0.,0.")
            .replace("TRANSPARENT(0.3)", &format!("TRANSPARENT({})", transparency));
        let boundary = tessellate(&boundary);
        assert_eq!(boundary.submeshes[0].color[3], opacity);
        assert_eq!(boundary.submeshes[0].material, SurfaceMaterial {
            opacity: Some(opacity), specular_strength: Some(0.), shininess: Some(0.), ..sub.material
        });
    }
}

#[test]
fn same_rgb_faces_retain_distinct_materials_and_override_the_solid() {
    let styled = CUBOID
        .replace("#116=SURFACE_SIDE_STYLE('',(#117));", "#116=SURFACE_SIDE_STYLE('',(#210));")
        .replace("(#113),", "(#300,#310,#320,#330,#340,#113),");
    let styled = add_entities(&styled, "
        #210=SURFACE_STYLE_RENDERING_WITH_PROPERTIES(.NORMAL_SHADING.,#120,(#211,#212));
        #211=SURFACE_STYLE_REFLECTANCE_AMBIENT_DIFFUSE_SPECULAR(0.1,1.,0.35,96.,#213);
        #212=SURFACE_STYLE_TRANSPARENT(0.2);
        #213=COLOUR_RGB('',0.9,0.6,0.3);
        #300=STYLED_ITEM('',(#301),#106);
        #301=PRESENTATION_STYLE_ASSIGNMENT((#302));
        #302=SURFACE_STYLE_USAGE(.BOTH.,#303);
        #303=SURFACE_SIDE_STYLE('',(#117));
        #310=STYLED_ITEM('',(#311),#107);
        #311=PRESENTATION_STYLE_ASSIGNMENT((#312));
        #312=SURFACE_STYLE_USAGE(.BOTH.,#313);
        #313=SURFACE_SIDE_STYLE('',(#314));
        #314=SURFACE_STYLE_RENDERING_WITH_PROPERTIES(.NORMAL_SHADING.,#120,(#211,#315));
        #315=SURFACE_STYLE_TRANSPARENT(0.5);
        #320=STYLED_ITEM('',(#321),#108);
        #321=PRESENTATION_STYLE_ASSIGNMENT((#322));
        #322=SURFACE_STYLE_USAGE(.BOTH.,#323);
        #323=SURFACE_SIDE_STYLE('',(#324));
        #324=SURFACE_STYLE_RENDERING_WITH_PROPERTIES(.NORMAL_SHADING.,#120,(#325,#212));
        #325=SURFACE_STYLE_REFLECTANCE_AMBIENT_DIFFUSE_SPECULAR(0.1,1.,0.7,96.,#213);
        #330=STYLED_ITEM('',(#331),#109);
        #331=PRESENTATION_STYLE_ASSIGNMENT((#332));
        #332=SURFACE_STYLE_USAGE(.BOTH.,#333);
        #333=SURFACE_SIDE_STYLE('',(#334));
        #334=SURFACE_STYLE_RENDERING_WITH_PROPERTIES(.NORMAL_SHADING.,#120,(#335,#212));
        #335=SURFACE_STYLE_REFLECTANCE_AMBIENT_DIFFUSE_SPECULAR(0.1,1.,0.35,96.,#336);
        #336=COLOUR_RGB('',0.2,0.5,0.8);
        #340=STYLED_ITEM('',(#341),#110);
        #341=PRESENTATION_STYLE_ASSIGNMENT((#342));
        #342=SURFACE_STYLE_USAGE(.BOTH.,#343);
        #343=SURFACE_SIDE_STYLE('',(#344));
        #344=SURFACE_STYLE_RENDERING_WITH_PROPERTIES(.NORMAL_SHADING.,#120,(#345,#212));
        #345=SURFACE_STYLE_REFLECTANCE_AMBIENT_DIFFUSE_SPECULAR(0.1,1.,0.35,32.,#213);
    ");
    let mesh = tessellate(&styled);
    assert_eq!(mesh.submeshes.len(), 6);
    let base = SurfaceMaterial { opacity: Some(0.8), specular_color: Some([0.9, 0.6, 0.3]),
        diffuse_strength: Some(1.), specular_strength: Some(0.35), shininess: Some(96.) };
    for (expected, normal) in [
        (SurfaceMaterial::default(), [-1., 0., 0.]),
        (base, [0., 0., -1.]),
        (SurfaceMaterial { opacity: Some(0.5), ..base }, [0., -1., 0.]),
        (SurfaceMaterial { specular_strength: Some(0.7), ..base }, [1., 0., 0.]),
        (SurfaceMaterial { specular_color: Some([0.2, 0.5, 0.8]), ..base }, [0., 1., 0.]),
        (SurfaceMaterial { shininess: Some(32.), ..base }, [0., 0., 1.]),
    ] {
        let sub = mesh.submeshes.iter().find(|s| s.material == expected).unwrap();
        assert_eq!(sub.indices.len(), 6);
        assert!(sub.normals.iter().all(|&n| n == normal));
        assert_eq!(&sub.color[..3], &[157. / 255., 207. / 255., 237. / 255.]);
        assert_eq!(sub.color[3], expected.opacity.unwrap_or(1.));
    }
    assert_eq!(geometry(&mesh), geometry(&tessellate(CUBOID)));
    assert_eq!(mesh.submeshes.iter().map(|s| s.material).collect::<Vec<_>>(),
        tessellate(&styled).submeshes.iter().map(|s| s.material).collect::<Vec<_>>());
    let diffuse = tessellate(&styled.replace("(0.1,1.,0.7,96.,#213)", "(0.1,0.4,0.35,96.,#213)"));
    assert_eq!(diffuse.submeshes.len(), 6);
    assert!(diffuse.submeshes.iter().any(|s| s.material == SurfaceMaterial {
        diffuse_strength: Some(0.4), ..base
    }));
}

/// A surface colour style for `target`, overriding `over` when given.
fn color_style(id: u32, target: u32, over: Option<u32>, colour: &str) -> String {
    let item = match over {
        Some(over) => format!("OVER_RIDING_STYLED_ITEM('',(#{}),#{target},#{over})", id + 1),
        None => format!("STYLED_ITEM('',(#{}),#{target})", id + 1),
    };
    let [a, b, c, d, e, f] = std::array::from_fn(|i| id + 1 + i as u32);
    format!("#{id}={item};
        #{a}=PRESENTATION_STYLE_ASSIGNMENT((#{b}));
        #{b}=SURFACE_STYLE_USAGE(.BOTH.,#{c});
        #{c}=SURFACE_SIDE_STYLE('',(#{d}));
        #{d}=SURFACE_STYLE_FILL_AREA(#{e});
        #{e}=FILL_AREA_STYLE('',(#{f}));
        #{f}=FILL_AREA_STYLE_COLOUR('',#{}),;
        #{}={colour};", f + 1, f + 1).replace("),;", ");")
}

#[test]
fn overrides_beat_solid_and_shell_styles_and_predefined_colours_resolve() {
    // Overrides precede the styles they override, so entity order cannot
    // decide. #400 restyles the solid; faces #106-#108 are overridden.
    let styled = CUBOID.replace("(#113),", "(#430,#420,#410,#400,#113,#440),");
    let styled = add_entities(&styled, &[
        color_style(400, 121, Some(113), "COLOUR_RGB('',0.2,0.4,0.6)"),
        color_style(410, 106, Some(113), "DRAUGHTING_PRE_DEFINED_COLOUR('red')"),
        // Overrides the solid's override, through a context style assignment.
        color_style(420, 107, Some(400), "DRAUGHTING_PRE_DEFINED_COLOUR('black')")
            .replace("PRESENTATION_STYLE_ASSIGNMENT((#422))",
                "PRESENTATION_STYLE_BY_CONTEXT((#422),#121)"),
        color_style(430, 108, Some(440), "PRE_DEFINED_COLOUR('yellow')"),
        color_style(440, 108, None, "DRAUGHTING_PRE_DEFINED_COLOUR('green')"),
    ].concat());
    let colors = |mesh: &TessellatedMesh| {
        let mut colors: Vec<_> = mesh.submeshes.iter().flat_map(|s| s.normals.iter()
            .map(move |n| (n.map(|v| v as i8), s.color.map(|c| (c * 255.).round() as u8))))
            .collect();
        colors.sort();
        colors.dedup();
        colors
    };
    let blue = [51, 102, 153, 255];
    let faces = |rest: [u8; 4]| {
        let mut expected = vec![
            ([-1, 0, 0], [255, 0, 0, 255]),
            ([0, -1, 0], [0, 0, 0, 255]),
            ([1, 0, 0], [255, 255, 0, 255]),
            ([0, 0, -1], rest),
            ([0, 1, 0], rest),
            ([0, 0, 1], rest),
        ];
        expected.sort();
        expected
    };
    let mesh = tessellate(&styled);
    assert_eq!(colors(&mesh), faces(blue));
    assert_eq!(geometry(&mesh), geometry(&tessellate(CUBOID)));

    // A shell style beats the solid's but not the faces' overrides.
    let shell = styled.replace("#113,#440),", "#113,#440,#450),");
    let shell = add_entities(&shell, &color_style(450, 112, None, "DRAUGHTING_PRE_DEFINED_COLOUR('cyan')"));
    assert_eq!(colors(&tessellate(&shell)), faces([0, 255, 255, 255]));
}

#[test]
fn assembly_placement_follows_representation_membership() {
    // The cuboid spans (0, 0, 0) to (50.8, 25.4, 76.2) mm. Its placement #300
    // is 10 mm up; the assembly's placement #301 is at x = 100 mm, turned a
    // quarter turn about z.
    let bounds = |child_items: &str, parent_items: &str, reps: &str, items: &str| {
        let text = CUBOID.replace("#123=SHAPE_REPRESENTATION('Part 1',(#124),",
            &format!("#123=SHAPE_REPRESENTATION('Part 1',({}),", child_items));
        let mesh = tessellate(&add_entities(&text, &format!("
            #300=AXIS2_PLACEMENT_3D('',#302,#131,#132);
            #301=AXIS2_PLACEMENT_3D('',#303,#131,#304);
            #302=CARTESIAN_POINT('',(0.,0.,0.01));
            #303=CARTESIAN_POINT('',(0.1,0.,0.));
            #304=DIRECTION('',(0.,1.,0.));
            #310=PRODUCT_DEFINITION('','',#193,#192);
            #311=PRODUCT_DEFINITION_SHAPE('','',#310);
            #312=SHAPE_DEFINITION_REPRESENTATION(#311,#313);
            #313=SHAPE_REPRESENTATION('',({}),#185);
            #320=NEXT_ASSEMBLY_USAGE_OCCURRENCE('1','','',#310,#191,$);
            #321=PRODUCT_DEFINITION_SHAPE('','',#320);
            #322=CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#323,#321);
            #323=(REPRESENTATION_RELATIONSHIP('','',{})
            REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#324)
            SHAPE_REPRESENTATION_RELATIONSHIP());
            #324=ITEM_DEFINED_TRANSFORMATION('','',{});
        ", parent_items, reps, items)));
        let points = || mesh.submeshes.iter().flat_map(|s| &s.positions);
        std::array::from_fn(|i| (
            points().map(|p| p[i]).fold(f32::INFINITY, f32::min),
            points().map(|p| p[i]).fold(f32::NEG_INFINITY, f32::max),
        ))
    };
    let assert_placed = |b: [(f32, f32); 3], case: &str| {
        let expected = [(74.6, 100.), (0., 50.8), (-10., 66.2)];
        assert!(b.iter().zip(&expected).all(|(b, e)| (b.0 - e.0).abs() < 1e-3 && (b.1 - e.1).abs() < 1e-3),
            "{}: {:?}", case, b);
    };
    for reps in ["#123,#313", "#313,#123"] {
        for items in ["#300,#301", "#301,#300"] {
            assert_placed(bounds("#124,#300", "#124,#301", reps, items), &format!("reps {} items {}", reps, items));
        }
    }
    // Membership says nothing when both representations list both placements,
    // so the written order holds.
    let both = "#300,#301";
    assert_placed(bounds(both, both, "#123,#313", "#300,#301"), "both listed, child first");
    assert_placed(bounds(both, both, "#313,#123", "#301,#300"), "both listed, parent first");
}

/// Tessellate one face of an open shell. `#1` is the unit circle at the
/// origin, `#2` the unit circle at z = 2, and `#3` the face's surface.
fn face_mesh(surface: &str, entities: &str) -> triangulate::mesh::Mesh {
    let text = format!("ISO-10303-21;
HEADER;
FILE_DESCRIPTION((''),'2;1');
FILE_NAME('','',(''),(''),'','','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1=CIRCLE('',#10,1.);
#2=CIRCLE('',#11,1.);
#3={surface}
#10=AXIS2_PLACEMENT_3D('',#12,#14,#15);
#11=AXIS2_PLACEMENT_3D('',#13,#14,#15);
#12=CARTESIAN_POINT('',(0.,0.,0.));
#13=CARTESIAN_POINT('',(0.,0.,2.));
#14=DIRECTION('',(0.,0.,1.));
#15=DIRECTION('',(1.,0.,0.));
#16=VECTOR('',#14,1.);
#17=VECTOR('',#15,1.);
#20=CARTESIAN_POINT('',(1.,0.,0.));
#21=CARTESIAN_POINT('',(-1.,0.,0.));
#22=CARTESIAN_POINT('',(1.,0.,2.));
#30=VERTEX_POINT('',#20);
#31=VERTEX_POINT('',#20);
#32=VERTEX_POINT('',#21);
#33=VERTEX_POINT('',#22);
#34=VERTEX_POINT('',#22);
{entities}
#90=FACE_BOUND('',#80,.T.);
#91=ADVANCED_FACE('',(#90),#3,.T.);
#92=OPEN_SHELL('',(#91));
#93=SHELL_BASED_SURFACE_MODEL('',(#92));
ENDSEC;
END-ISO-10303-21;
");
    let flat = StepFile::strip_flatten(text.as_bytes()).unwrap();
    let (mesh, stats) = triangulate(&StepFile::parse(&flat).unwrap());
    assert_eq!(stats.num_faces, 1);
    assert!(stats.is_complete(), "{:?}", stats.failures);
    mesh
}

fn area(mesh: &triangulate::mesh::Mesh) -> f64 {
    mesh.triangles.iter().map(|t| {
        let [a, b, c] = [t.verts.x, t.verts.y, t.verts.z].map(|i| mesh.verts[i as usize].pos);
        (b - a).cross(&(c - a)).norm() / 2.0
    }).sum()
}

#[test]
fn arc_between_coincident_vertices_is_empty_beside_an_arc_of_the_same_circle() {
    // A half disc: the arc from (1,0) to (-1,0), the diameter back, and an
    // arc on the same circle between two vertices at (1,0).
    let mesh = face_mesh("PLANE('',#10);", "
#40=EDGE_CURVE('',#30,#32,#1,.T.);
#41=LINE('',#21,#17);
#42=EDGE_CURVE('',#32,#31,#41,.T.);
#43=EDGE_CURVE('',#31,#30,#1,.T.);
#50=ORIENTED_EDGE('',*,*,#40,.T.);
#51=ORIENTED_EDGE('',*,*,#42,.T.);
#52=ORIENTED_EDGE('',*,*,#43,.T.);
#80=EDGE_LOOP('',(#50,#51,#52));");
    let half = std::f64::consts::PI / 2.0;
    assert!((area(&mesh) - half).abs() < 0.05 * half, "area {}", area(&mesh));
    assert!(mesh.verts.iter().all(|v| v.pos.y > -1e-9));
}

#[test]
fn arc_between_coincident_vertices_is_a_full_circle_otherwise() {
    // The side of a cylinder, cut along a seam. Each rim has two vertices at
    // one point, and the loop has other edges but none on the same circle.
    let mesh = face_mesh("CYLINDRICAL_SURFACE('',#10,1.);", "
#40=EDGE_CURVE('',#30,#31,#1,.T.);
#41=LINE('',#20,#16);
#42=EDGE_CURVE('',#31,#34,#41,.T.);
#43=EDGE_CURVE('',#33,#34,#2,.T.);
#44=EDGE_CURVE('',#30,#33,#41,.T.);
#50=ORIENTED_EDGE('',*,*,#40,.T.);
#51=ORIENTED_EDGE('',*,*,#42,.T.);
#52=ORIENTED_EDGE('',*,*,#43,.F.);
#53=ORIENTED_EDGE('',*,*,#44,.F.);
#80=EDGE_LOOP('',(#50,#51,#52,#53));");
    let side = 4.0 * std::f64::consts::PI;
    assert!((area(&mesh) - side).abs() < 0.05 * side, "area {}", area(&mesh));
}

/// Check a face's area, and that its normals and triangle winding follow
/// `normal`, given as a function of position.
fn assert_face(name: &str, mesh: &triangulate::mesh::Mesh, expected: f64, normal: impl Fn([f64; 3]) -> [f64; 3]) {
    assert!((area(mesh) - expected).abs() < 0.05 * expected, "{}: area {}", name, area(mesh));
    for t in &mesh.triangles {
        let [a, b, c] = [t.verts.x, t.verts.y, t.verts.z].map(|i| &mesh.verts[i as usize]);
        let center = (a.pos + b.pos + c.pos) / 3.0;
        let n = normal([center.x, center.y, center.z]);
        let dot = |v: [f64; 3]| (0..3).map(|i| v[i] * n[i]).sum::<f64>();
        let face = (b.pos - a.pos).cross(&(c.pos - a.pos)).normalize();
        assert!(dot([face.x, face.y, face.z]) > 0.9, "{}: triangle at {:?} faces {:?}", name, center, face);
        // The apex of a cone has no normal of its own.
        for v in [a, b, c].iter().filter(|v| v.pos.xy().norm() > 1e-6) {
            assert!(dot([v.norm.x, v.norm.y, v.norm.z]) > 0.8, "{}: normal {:?} at {:?}", name, v.norm, v.pos);
        }
    }
}

#[test]
fn line_swept_surfaces_tessellate() {
    use std::f64::consts::PI;
    let side = "
#18=AXIS1_PLACEMENT('',#12,#14);
#41=LINE('',#20,#16);
#40=EDGE_CURVE('',#30,#30,#1,.T.);
#42=EDGE_CURVE('',#30,#33,#41,.T.);
#43=EDGE_CURVE('',#33,#33,#2,.T.);
#50=ORIENTED_EDGE('',*,*,#40,.T.);
#51=ORIENTED_EDGE('',*,*,#42,.T.);
#52=ORIENTED_EDGE('',*,*,#43,.F.);
#53=ORIENTED_EDGE('',*,*,#42,.F.);
#80=EDGE_LOOP('',(#50,#51,#52,#53));";
    let mesh = face_mesh("SURFACE_OF_REVOLUTION('',#41,#18);", side);
    assert_face("cylinder", &mesh, 4.0 * PI, |[x, y, _]| [x, y, 0.0]);

    let mesh = face_mesh("SURFACE_OF_REVOLUTION('',#41,#18);", "
#18=AXIS1_PLACEMENT('',#12,#14);
#19=DIRECTION('',(-1.,0.,2.));
#23=VECTOR('',#19,1.);
#35=VERTEX_POINT('',#13);
#41=LINE('',#20,#23);
#40=EDGE_CURVE('',#30,#30,#1,.T.);
#42=EDGE_CURVE('',#30,#35,#41,.T.);
#50=ORIENTED_EDGE('',*,*,#40,.T.);
#51=ORIENTED_EDGE('',*,*,#42,.T.);
#52=ORIENTED_EDGE('',*,*,#42,.F.);
#80=EDGE_LOOP('',(#50,#51,#52));");
    let s = 5.0_f64.sqrt();
    assert_face("cone", &mesh, PI * s, |[x, y, _]| {
        let r = x.hypot(y);
        [2.0 * x / (r * s), 2.0 * y / (r * s), 1.0 / s]
    });

    // A line along x sweeps the plane z = 0 from both sides of the axis. Its
    // origin picks the side, and so which way the disc faces.
    for (origin, z) in [("#20", -1.0), ("#12", -1.0), ("#21", 1.0)] {
        let mesh = face_mesh("SURFACE_OF_REVOLUTION('',#41,#18);", &format!("
#18=AXIS1_PLACEMENT('',#12,#14);
#41=LINE('',{},#17);
#40=EDGE_CURVE('',#30,#30,#1,.T.);
#50=ORIENTED_EDGE('',*,*,#40,.T.);
#80=EDGE_LOOP('',(#50));", origin));
        assert_face("disc", &mesh, PI, |_| [0.0, 0.0, z]);
    }

    // Swept along x, a line along z makes a plane that faces z cross x = y.
    let mesh = face_mesh("SURFACE_OF_LINEAR_EXTRUSION('',#41,#17);", "
#23=CARTESIAN_POINT('',(-1.,0.,2.));
#35=VERTEX_POINT('',#23);
#41=LINE('',#20,#16);
#42=LINE('',#21,#16);
#43=LINE('',#20,#17);
#44=LINE('',#22,#17);
#45=EDGE_CURVE('',#32,#35,#42,.T.);
#46=EDGE_CURVE('',#35,#33,#44,.T.);
#47=EDGE_CURVE('',#30,#33,#41,.T.);
#48=EDGE_CURVE('',#32,#30,#43,.T.);
#50=ORIENTED_EDGE('',*,*,#45,.T.);
#51=ORIENTED_EDGE('',*,*,#46,.T.);
#52=ORIENTED_EDGE('',*,*,#47,.F.);
#53=ORIENTED_EDGE('',*,*,#48,.F.);
#80=EDGE_LOOP('',(#50,#51,#52,#53));");
    assert_face("extrusion", &mesh, 4.0, |_| [0.0, 1.0, 0.0]);
}
