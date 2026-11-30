//! la normalización L2 fundida (`NormaL2`) da BIT A BIT lo mismo que la cadena sin fundir (`TESELA_SIN_NORMA_L2=1`),
//! en filas de varios largos (1025 va por el respaldo), con NaN, ceros (Clip activo) e Inf, con 1 y 4 hilos.
use ejecutor::Plan;
use nucleo::Tensor;
use onnx::proto::tensor_shape_proto::{Dimension, dimension::Value};
use onnx::proto::*;
use onnx::{Limites, Message, cargar_bytes};
use ops_ref::Registro;

fn nodo(op: &str, ins: &[&str], outs: &[&str]) -> NodeProto {
    NodeProto {
        input: ins.iter().map(|s| s.to_string()).collect(),
        output: outs.iter().map(|s| s.to_string()).collect(),
        op_type: Some(op.into()),
        name: Some(format!("{op}_{}", outs[0])),
        ..Default::default()
    }
}


fn init(nombre: &str, dims: &[i64], datos: Vec<f32>) -> TensorProto {
    TensorProto { name: Some(nombre.into()), dims: dims.to_vec(), data_type: Some(1), float_data: datos, ..Default::default() }
}

fn vi(n: &str, dims: &[i64]) -> ValueInfoProto {
    ValueInfoProto {
        name: Some(n.into()),
        r#type: Some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: Some(1),
                shape: Some(TensorShapeProto { dim: dims.iter().map(|&d| Dimension { value: Some(Value::DimValue(d)), ..Default::default() }).collect() }),
            })),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn modelo(nodos: Vec<NodeProto>, inits: Vec<TensorProto>, entradas: &[(&str, Vec<i64>)], salida: &str) -> Vec<u8> {
    ModelProto {
        ir_version: Some(8),
        opset_import: vec![OperatorSetIdProto { domain: Some(String::new()), version: Some(13) }],
        graph: Some(GraphProto {
            node: nodos,
            initializer: inits,
            input: entradas.iter().map(|(n, d)| vi(n, d)).collect(),
            output: vec![ValueInfoProto { name: Some(salida.into()), ..Default::default() }],
            ..Default::default()
        }),
        ..Default::default()
    }
    .encode_to_vec()
}

fn aleatorio(n: usize, semilla: u64, escala: f32) -> Vec<f32> {
    let mut s = semilla.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * escala
        })
        .collect()
}

fn escalar(nombre: &str, v: f32) -> TensorProto {
    init(nombre, &[], vec![v])
}


fn bytes_l2(filas: usize, l: usize) -> Vec<u8> {
    let nodos = vec![
        nodo("Abs", &["x"], &["a"]),
        nodo("Pow", &["a", "dos"], &["p"]),
        nodo("ReduceSum", &["p", "ejes"], &["r"]),
        nodo("Pow", &["r", "medio"], &["w"]),
        nodo("Clip", &["w", "min"], &["c"]),
        nodo("Div", &["x", "c"], &["y"]),
    ];
    let inits = vec![init_i64("ejes", &[-1]), escalar("dos", 2.0), escalar("medio", 0.5), escalar("min", 1e-12)];
    modelo(nodos, inits, &[("x", vec![2, filas as i64, l as i64])], "y")
}

fn correr(bytes: &[u8], forma: &[usize], datos: &[f32], hilos: usize) -> (Vec<u32>, usize) {
    let m = cargar_bytes(bytes, &Limites::default()).unwrap();
    let reg = Registro::referencia();
    let plan = Plan::desde_modelo_rapido(&m, &reg, hilos).unwrap();
    let ent = [("x", Tensor::desde_f32(forma, datos).unwrap())];
    let (sal, _) = plan.correr(&ent, None).unwrap();
    (sal[0].1.f32s().iter().map(|v| if v.is_nan() { 0x7fc0_0000 } else { v.to_bits() }).collect(), plan.informe.nodos_finales)
}

#[test]
fn norma_l2_fundida_es_bit_a_bit_la_cadena() {
    let mut casos = 0;
    for l in [1usize, 7, 64, 1024, 1025] {
        let filas = 5;
        let mut d = aleatorio(2 * filas * l, 11 + l as u64, 3.0);
        // fila 1: ceros (Clip activo); fila 2: un NaN; fila 3: un Inf; fila 4: valores diminutos.
        for v in &mut d[l..2 * l] {
            *v = 0.0;
        }
        d[2 * l] = f32::NAN;
        d[3 * l + l / 2] = f32::INFINITY;
        for v in &mut d[4 * l..5 * l] {
            *v *= 1e-20;
        }
        let bytes = bytes_l2(filas, l);
        for hilos in [1usize, 4] {
            // SAFETY: este archivo tiene una sola prueba; nadie más toca el entorno a la vez.
            unsafe { std::env::remove_var("TESELA_SIN_NORMA_L2") };
            let (fund, nf) = correr(&bytes, &[2, filas, l], &d, hilos);
            unsafe { std::env::set_var("TESELA_SIN_NORMA_L2", "1") };
            let (sin, ns) = correr(&bytes, &[2, filas, l], &d, hilos);
            unsafe { std::env::remove_var("TESELA_SIN_NORMA_L2") };
            assert!(nf < ns, "l {l}: la normalización debe fundirse (nodos {nf} contra {ns})");
            assert_eq!(fund.len(), sin.len());
            for (i, (a, b)) in fund.iter().zip(&sin).enumerate() {
                assert_eq!(a, b, "l {l} hilos {hilos} elemento {i}: {} contra {}", f32::from_bits(*a), f32::from_bits(*b));
            }
            casos += 1;
        }
    }
    assert_eq!(casos, 10);
}
fn init_i64(nombre: &str, v: &[i64]) -> TensorProto {
    TensorProto { name: Some(nombre.into()), dims: vec![v.len() as i64], data_type: Some(7), int64_data: v.to_vec(), ..Default::default() }
}
