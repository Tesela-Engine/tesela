//! el ejecutor de `MatMulEpi` con la B constante fija en bf16 (empaquetada una vez, `MatMul::fija`)
//! da lo mismo que la referencia f32 dentro de la tolerancia de bf16, es determinista entre corridas y entre hilos, y el
//! MatMul que NO se funde (sin sesgo ni pasos) sigue en su operación bf16 normal. Modelos sintéticos.
use ejecutor::{Plan, bf16::Precision};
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


fn correr(plan: &Plan, x: &Tensor) -> Vec<f32> {
    plan.correr(&[("x", x.clone())], None).unwrap().0[0].1.f32s().to_vec()
}

fn comprobar(nodos: Vec<NodeProto>, inits: Vec<TensorProto>, m: usize, k: usize, esperar_fusion: bool) {
    if !rutinas::hay_bf16() {
        eprintln!("sin AVX512_BF16: se omite");
        return;
    }
    let bytes = modelo(nodos, inits, &[("x", vec![1, m as i64, k as i64])], "y");
    let mo = cargar_bytes(&bytes, &Limites::default()).unwrap();
    let reg = Registro::referencia();
    let x = Tensor::desde_f32(&[1, m, k], &aleatorio(m * k, 9, 1.0)).unwrap();
    let esp = correr(&Plan::desde_modelo(&mo, &reg).unwrap(), &x);
    let mut previa: Option<Vec<f32>> = None;
    for hilos in [1usize, 8] {
        let plan = Plan::desde_modelo_rapido_prec(&mo, &reg, hilos, Precision::Bf16).unwrap();
        assert_eq!(plan.informe.fusionados >= 1, esperar_fusion, "hilos {hilos}: fusionados = {}", plan.informe.fusionados);
        for vuelta in 0..2 {
            let got = correr(&plan, &x);
            assert_eq!(got.len(), esp.len());
            for (i, (a, b)) in got.iter().zip(&esp).enumerate() {
                assert!((a - b).abs() <= 3e-2 * b.abs().max(1.0), "hilos {hilos} vuelta {vuelta} elemento {i}: {a} contra {b}");
            }
            if let Some(p) = &previa {
                assert!(p.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()), "hilos {hilos} vuelta {vuelta}: bits distintos de la corrida anterior");
            }
            previa = Some(got);
        }
    }
}

#[test]
fn matmul_bf16_de_b_fija_con_epilogo() {
    for (m, k, n) in [(198usize, 192usize, 192usize), (70, 64, 100), (5, 300, 80)] {
        let nodos = vec![
            nodo("MatMul", &["x", "b"], &["p"]),
            nodo("Add", &["sesgo", "p"], &["q"]),
            nodo("Div", &["q", "ocho"], &["r"]),
            nodo("Mul", &["r", "esc"], &["y"]),
        ];
        let inits = vec![
            init("b", &[k as i64, n as i64], aleatorio(k * n, 21, 0.3)),
            init("sesgo", &[n as i64], aleatorio(n, 22, 1.0)),
            escalar("ocho", 8.0),
            init("esc", &[n as i64], aleatorio(n, 23, 2.0)),
        ];
        comprobar(nodos, inits, m, k, true);
    }
}

#[test]
fn matmul_bf16_de_b_fija_sin_epilogo_no_se_funde() {
    let (m, k, n) = (198usize, 192usize, 192usize);
    let nodos = vec![nodo("MatMul", &["x", "b"], &["y"])];
    let inits = vec![init("b", &[k as i64, n as i64], aleatorio(k * n, 21, 0.3))];
    comprobar(nodos, inits, m, k, false);
}
