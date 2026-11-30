//! un modelo con datos externos (`location` con `../`, ruta absoluta o UNC) no hace leer ningún archivo: el cargador
//! lo rechaza en todos los lugares donde un `TensorProto` puede aparecer, antes de mirar `location`. Es la clase de CVE
//! que tuvo `onnx` (lectura de archivos arbitrarios por recorrido de rutas en los datos externos).
use std::path::PathBuf;

use nucleo::ErrorMotor;
use onnx::Message;
use onnx::proto::tensor_proto::DataLocation;
use onnx::proto::*;

fn externo(nombre: &str, location: &str, bandera: bool) -> TensorProto {
    let par = |k: &str, v: &str| StringStringEntryProto { key: Some(k.into()), value: Some(v.into()) };
    TensorProto {
        name: Some(nombre.into()),
        data_type: Some(1),
        dims: vec![16],
        data_location: bandera.then_some(DataLocation::External as i32),
        external_data: vec![par("location", location), par("offset", "0"), par("length", "64")],
        ..Default::default()
    }
}

fn nodo(op: &str, ent: &[&str], sal: &[&str], attribute: Vec<AttributeProto>) -> NodeProto {
    NodeProto {
        op_type: Some(op.into()),
        input: ent.iter().map(|s| s.to_string()).collect(),
        output: sal.iter().map(|s| s.to_string()).collect(),
        attribute,
        ..Default::default()
    }
}

fn modelo(initializer: Vec<TensorProto>, mut nodos: Vec<NodeProto>) -> ModelProto {
    nodos.push(nodo("Add", &["x", "w"], &["y"], vec![]));
    ModelProto {
        ir_version: Some(8),
        opset_import: vec![OperatorSetIdProto { domain: Some(String::new()), version: Some(17) }],
        graph: Some(GraphProto { node: nodos, initializer, name: Some("g".into()), ..Default::default() }),
        ..Default::default()
    }
}

fn atr_tensor(t: TensorProto) -> AttributeProto {
    AttributeProto { name: Some("value".into()), r#type: Some(4), t: Some(t), ..Default::default() }
}

/// Todas las variantes de ataque: (nombre, modelo).
fn variantes(canario: &str) -> Vec<(&'static str, ModelProto)> {
    let rel = "../canario.bin";
    let mut v = vec![
        ("legitima", modelo(vec![externo("w", "canario_local.bin", true)], vec![])),
        ("relativa_puntos", modelo(vec![externo("w", rel, true)], vec![])),
        ("absoluta", modelo(vec![externo("w", canario, true)], vec![])),
        ("unc_extendida", modelo(vec![externo("w", &format!("\\\\?\\{canario}"), true)], vec![])),
        ("unc_red", modelo(vec![externo("w", "\\\\127.0.0.1\\c$\\Windows\\win.ini", true)], vec![])),
        ("sin_bandera", modelo(vec![externo("w", rel, false)], vec![])),
        ("bandera_sin_location", {
            let mut t = externo("w", rel, true);
            t.external_data.clear();
            modelo(vec![t], vec![])
        }),
        ("constant", modelo(vec![], vec![nodo("Constant", &[], &["w"], vec![atr_tensor(externo("v", rel, true))])])),
    ];
    let sub = GraphProto { name: Some("s".into()), initializer: vec![externo("ws", rel, true)], ..Default::default() };
    let rama = |n: &str| AttributeProto { name: Some(n.into()), r#type: Some(5), g: Some(sub.clone()), ..Default::default() };
    v.push(("subgrafo", modelo(vec![], vec![nodo("If", &["c"], &["w"], vec![rama("then_branch"), rama("else_branch")])])));
    let mut m = modelo(vec![], vec![]);
    m.graph.as_mut().unwrap().sparse_initializer.push(SparseTensorProto {
        values: Some(externo("w", rel, true)),
        indices: Some(TensorProto { name: Some("i".into()), data_type: Some(7), dims: vec![16], int64_data: (0..16).collect(), ..Default::default() }),
        dims: vec![16],
    });
    v.push(("disperso", m));
    // lugares que el motor hoy no consume (funciones locales y training_info): se validan igual, por si un día se usan
    let mut m = modelo(vec![], vec![]);
    m.functions.push(FunctionProto {
        name: Some("f".into()),
        domain: Some("d".into()),
        node: vec![nodo("Constant", &[], &["k"], vec![atr_tensor(externo("v", rel, true))])],
        ..Default::default()
    });
    v.push(("funcion_local", m));
    let mut m = modelo(vec![], vec![]);
    m.training_info.push(TrainingInfoProto {
        initialization: Some(GraphProto { name: Some("ini".into()), initializer: vec![externo("t", rel, true)], ..Default::default() }),
        ..Default::default()
    });
    v.push(("training_info", m));
    v
}

fn carpeta() -> PathBuf {
    let d = std::env::temp_dir().join(format!("s4_onnx_externo_{}", std::process::id()));
    std::fs::create_dir_all(d.join("modelos")).unwrap();
    d
}

#[test]
fn datos_externos_nunca_se_leen_en_ninguna_variante() {
    let d = carpeta();
    let canario = d.join("canario.bin");
    let contenido: Vec<u8> = (0..16).flat_map(|i| (1000.0f32 + i as f32).to_le_bytes()).collect();
    std::fs::write(&canario, &contenido).unwrap();
    std::fs::write(d.join("modelos").join("canario_local.bin"), &contenido).unwrap();
    let mut rechazos = 0;
    for (nombre, m) in variantes(canario.to_str().unwrap()) {
        let ruta = d.join("modelos").join(format!("{nombre}.onnx"));
        std::fs::write(&ruta, m.encode_to_vec()).unwrap();
        let e = onnx::cargar_archivo(&ruta, &onnx::Limites::default()).expect_err(nombre);
        assert!(matches!(e, ErrorMotor::NoSoportado(ref s) if s.contains("externos")), "{nombre}: {e:?}");
        let texto = format!("{e:?}");
        assert!(!texto.contains("1000") && !texto.contains("canario"), "{nombre}: el error no debe filtrar la ruta ni el contenido: {texto}");
        // tensor_a_nucleo es la otra puerta (la única que convierte datos): también rechaza sin leer
        if let Some(t) = m.graph.as_ref().and_then(|g| g.initializer.first()) {
            assert!(matches!(onnx::tensor_a_nucleo(t), Err(ErrorMotor::NoSoportado(_))), "{nombre}");
        }
        rechazos += 1;
    }
    assert_eq!(rechazos, 12);
    let _ = std::fs::remove_dir_all(&d);
}
