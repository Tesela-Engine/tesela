//! Robustez del camino completo (decodificar, construir el IR, compilar) ante modelos corruptos o hostiles.
//! Nada debe hacer `panic`: todo fallo es un error.

use ejecutor::Plan;
use onnx::proto::*;
use onnx::{Limites, Message, cargar_bytes};
use ops_ref::Registro;

fn modelo_real() -> Option<Vec<u8>> {
    let base = entorno::carpeta_modelos().to_string_lossy().into_owned();
    std::fs::read(std::path::Path::new(&base).join("ch_PP-LCNet_x0_25_textline_ori.onnx")).ok()
}

fn compilar(bytes: &[u8], reg: &Registro) -> bool {
    match cargar_bytes(bytes, &Limites::default()) {
        Ok(m) => Plan::desde_modelo(&m, reg).is_ok(),
        Err(_) => false,
    }
}

#[test]
fn modelo_real_truncado_y_mutado_no_hace_panic() {
    let Some(base) = modelo_real() else { return };
    let reg = Registro::referencia();
    assert!(compilar(&base, &reg), "el modelo real debe compilar");
    let mut s: u64 = 0xDEADBEEF12345;
    let mut sig = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for k in 1..=150 {
        let corte = (base.len() as u64 * k / 151) as usize;
        let _ = compilar(&base[..corte], &reg);
    }
    let mut compilaron = 0;
    for _ in 0..400 {
        let mut v = base.clone();
        for _ in 0..(1 + sig() % 4) {
            let i = (sig() % v.len() as u64) as usize;
            v[i] ^= (1 + sig() % 255) as u8;
        }
        if compilar(&v, &reg) {
            compilaron += 1;
        }
    }
    eprintln!("mutaciones que aún compilan: {compilaron}/400");
}

fn nodo(op: &str, ins: &[&str], outs: &[&str]) -> NodeProto {
    NodeProto {
        input: ins.iter().map(|s| s.to_string()).collect(),
        output: outs.iter().map(|s| s.to_string()).collect(),
        op_type: Some(op.into()),
        name: Some(format!("{op}_{}", outs[0])),
        ..Default::default()
    }
}

fn con_grafo(nodos: Vec<NodeProto>, salida: &str) -> Vec<u8> {
    use onnx::proto::tensor_shape_proto::{Dimension, dimension::Value};
    let vi = |n: &str| ValueInfoProto {
        name: Some(n.into()),
        r#type: Some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: Some(1),
                shape: Some(TensorShapeProto { dim: vec![Dimension { value: Some(Value::DimValue(4)), ..Default::default() }] }),
            })),
            ..Default::default()
        }),
        ..Default::default()
    };
    ModelProto {
        ir_version: Some(8),
        opset_import: vec![OperatorSetIdProto { domain: Some(String::new()), version: Some(14) }],
        graph: Some(GraphProto { node: nodos, input: vec![vi("x")], output: vec![vi(salida)], ..Default::default() }),
        ..Default::default()
    }
    .encode_to_vec()
}

#[test]
fn grafos_incoherentes_dan_error() {
    let reg = Registro::referencia();
    // ciclo
    assert!(!compilar(&con_grafo(vec![nodo("Add", &["x", "b"], &["a"]), nodo("Relu", &["a"], &["b"])], "b"), &reg));
    // valor sin definir
    assert!(!compilar(&con_grafo(vec![nodo("Add", &["x", "nadie"], &["a"])], "a"), &reg));
    // definido dos veces
    assert!(!compilar(&con_grafo(vec![nodo("Relu", &["x"], &["a"]), nodo("Relu", &["x"], &["a"])], "a"), &reg));
    // salida inexistente
    assert!(!compilar(&con_grafo(vec![nodo("Relu", &["x"], &["a"])], "otra"), &reg));
    // operación desconocida y aridad errónea
    assert!(!compilar(&con_grafo(vec![nodo("Fantasia", &["x"], &["a"])], "a"), &reg));
    assert!(!compilar(&con_grafo(vec![nodo("Add", &["x"], &["a"])], "a"), &reg));
    assert!(!compilar(&con_grafo(vec![nodo("Conv", &["x", "x"], &["a"])], "a"), &reg));
    // el bueno compila
    assert!(compilar(&con_grafo(vec![nodo("Relu", &["x"], &["a"])], "a"), &reg));
}
