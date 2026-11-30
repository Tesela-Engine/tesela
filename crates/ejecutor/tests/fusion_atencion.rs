//! bloque de atención + MLP con la fusión (Gelu en el epílogo del MatMul, q/k/v en un solo GEMM, MatMul de la
//! atención leyendo por cabeza sin Transpose) contra la referencia, con 1 y 4 hilos, repitiendo la corrida y con tamaños
//! que no encajan en los paneles (respaldo). Modelos sintéticos.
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

fn con_ints(mut n: NodeProto, nombre: &str, v: &[i64]) -> NodeProto {
    n.attribute.push(AttributeProto { name: Some(nombre.into()), r#type: Some(7), ints: v.to_vec(), ..Default::default() });
    n
}

fn con_int(mut n: NodeProto, nombre: &str, v: i64) -> NodeProto {
    n.attribute.push(AttributeProto { name: Some(nombre.into()), r#type: Some(2), i: Some(v), ..Default::default() });
    n
}

fn init(nombre: &str, dims: &[i64], datos: Vec<f32>) -> TensorProto {
    TensorProto { name: Some(nombre.into()), dims: dims.to_vec(), data_type: Some(1), float_data: datos, ..Default::default() }
}

fn init_i64(nombre: &str, datos: &[i64]) -> TensorProto {
    TensorProto { name: Some(nombre.into()), dims: vec![datos.len() as i64], data_type: Some(7), int64_data: datos.to_vec(), ..Default::default() }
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

/// Atención de un bloque (q, k, v con sesgo; K traspuesta a [B,h,dh,S]; escala; softmax; P·V; salida) más un MLP con Gelu.
/// `sesgo_k`: K sin sesgo (como Whisper). `escala_q`: la escala va sobre Q antes del producto (otra colocación).
fn bloque(b: usize, s: usize, h: usize, dh: usize, sesgo_k: bool, escala_q: bool) -> (Vec<u8>, usize) {
    let d = h * dh;
    let (bi, si, hi, dhi, di) = (b as i64, s as i64, h as i64, dh as i64, d as i64);
    let mut nodos = vec![];
    let mut inits = vec![];
    let mut w = 1u64;
    let mut peso = |inits: &mut Vec<TensorProto>, n: &str, dims: &[i64], escala: f32| {
        w += 1;
        inits.push(init(n, dims, aleatorio(dims.iter().product::<i64>() as usize, w, escala)));
    };
    for p in ["q", "k", "v"] {
        peso(&mut inits, &format!("w{p}"), &[di, di], 0.3);
        nodos.push(nodo("MatMul", &["x", &format!("w{p}")], &[&format!("{p}m")]));
        if p != "k" || sesgo_k {
            peso(&mut inits, &format!("b{p}"), &[di], 0.2);
            nodos.push(nodo("Add", &[&format!("{p}m"), &format!("b{p}")], &[&format!("{p}b")]));
        } else {
            nodos.push(nodo("Identity", &[&format!("{p}m")], &[&format!("{p}b")]));
        }
        nodos.push(nodo("Reshape", &[&format!("{p}b"), "forma4"], &[&format!("{p}r")]));
    }
    inits.push(init_i64("forma4", &[bi, si, hi, dhi]));
    inits.push(init_i64("forma3", &[bi, si, di]));
    inits.push(init("escala", &[], vec![(dh as f32).sqrt()]));
    inits.push(init("escalaq", &[], vec![1.0 / (dh as f32).sqrt()]));
    nodos.push(con_ints(nodo("Transpose", &["qr"], &["qt"]), "perm", &[0, 2, 1, 3]));
    nodos.push(con_ints(nodo("Transpose", &["kr"], &["kt"]), "perm", &[0, 2, 3, 1]));
    nodos.push(con_ints(nodo("Transpose", &["vr"], &["vt"]), "perm", &[0, 2, 1, 3]));
    let qq = if escala_q {
        nodos.push(nodo("Mul", &["qt", "escalaq"], &["qs"]));
        "qs"
    } else {
        "qt"
    };
    nodos.push(nodo("MatMul", &[qq, "kt"], &["sc"]));
    let sc = if escala_q {
        "sc"
    } else {
        nodos.push(nodo("Div", &["sc", "escala"], &["sc2"]));
        "sc2"
    };
    nodos.push(con_int(nodo("Softmax", &[sc], &["p"]), "axis", -1));
    nodos.push(nodo("MatMul", &["p", "vt"], &["ctx"]));
    nodos.push(con_ints(nodo("Transpose", &["ctx"], &["ctxt"]), "perm", &[0, 2, 1, 3]));
    nodos.push(nodo("Reshape", &["ctxt", "forma3"], &["ctx2"]));
    peso(&mut inits, "wo", &[di, di], 0.3);
    peso(&mut inits, "bo", &[di], 0.2);
    nodos.push(nodo("MatMul", &["ctx2", "wo"], &["om"]));
    nodos.push(nodo("Add", &["om", "bo"], &["o"]));
    nodos.push(nodo("Add", &["x", "o"], &["r1"]));
    // MLP con Gelu exacto
    peso(&mut inits, "w1", &[di, 4 * di], 0.3);
    peso(&mut inits, "b1", &[4 * di], 0.2);
    peso(&mut inits, "w2", &[4 * di, di], 0.2);
    peso(&mut inits, "b2", &[di], 0.2);
    inits.push(init("raiz2", &[], vec![std::f32::consts::SQRT_2]));
    inits.push(init("uno", &[], vec![1.0]));
    inits.push(init("medio", &[], vec![0.5]));
    nodos.push(nodo("MatMul", &["r1", "w1"], &["f1m"]));
    nodos.push(nodo("Add", &["f1m", "b1"], &["f1"]));
    nodos.push(nodo("Div", &["f1", "raiz2"], &["g1"]));
    nodos.push(nodo("Erf", &["g1"], &["g2"]));
    nodos.push(nodo("Add", &["g2", "uno"], &["g3"]));
    nodos.push(nodo("Mul", &["f1", "g3"], &["g4"]));
    nodos.push(nodo("Mul", &["g4", "medio"], &["g5"]));
    nodos.push(nodo("MatMul", &["g5", "w2"], &["f2m"]));
    nodos.push(nodo("Add", &["f2m", "b2"], &["y"]));
    let n_nodos = nodos.len();
    let bytes = ModelProto {
        ir_version: Some(8),
        opset_import: vec![OperatorSetIdProto { domain: Some(String::new()), version: Some(13) }],
        graph: Some(GraphProto {
            node: nodos,
            initializer: inits,
            input: vec![vi("x", &[bi, si, di])],
            output: vec![ValueInfoProto { name: Some("y".into()), ..Default::default() }],
            ..Default::default()
        }),
        ..Default::default()
    }
    .encode_to_vec();
    (bytes, n_nodos)
}

#[test]
fn atencion_y_mlp_fusionados_coinciden_con_la_referencia() {
    // (batch, secuencia, cabezas, dim por cabeza, sesgo en K, escala sobre Q)
    for &(b, s, h, dh, sk, eq) in &[
        (1usize, 5usize, 2usize, 16usize, true, false),
        (2, 7, 3, 32, false, true),
        (1, 33, 3, 64, true, false),
        (2, 9, 3, 8, true, true), // d = 24: no cabe en paneles, las proyecciones quedan sueltas
        (1, 1, 2, 16, true, false), // secuencia de una fila
        (3, 2, 1, 32, false, false), // una sola cabeza
    ] {
        let (bytes, n_nodos) = bloque(b, s, h, dh, sk, eq);
        let m = cargar_bytes(&bytes, &Limites::default()).unwrap();
        let reg = Registro::referencia();
        let x = Tensor::desde_f32(&[b, s, h * dh], &aleatorio(b * s * h * dh, 99, 1.5)).unwrap();
        let ent = [("x", x)];
        let (esp, _) = Plan::desde_modelo(&m, &reg).unwrap().correr(&ent, None).unwrap();
        let esp = esp[0].1.f32s().to_vec();
        for hilos in [1usize, 4] {
            let plan = Plan::desde_modelo_rapido(&m, &reg, hilos).unwrap();
            assert!(plan.informe.fusionados > 0, "debe fusionar algo ({b},{s},{h},{dh})");
            assert!(plan.informe.nodos_finales < n_nodos, "la fusión debe quitar nodos ({b},{s},{h},{dh}): {} de {n_nodos}", plan.informe.nodos_finales);
            for vuelta in 0..3 {
                let (sal, _) = plan.correr(&ent, None).unwrap();
                let got = sal[0].1.f32s();
                assert_eq!(got.len(), esp.len());
                for (i, (a, e)) in got.iter().zip(&esp).enumerate() {
                    assert!((a - e).abs() <= 5e-4 * e.abs().max(1.0), "({b},{s},{h},{dh}) hilos {hilos} vuelta {vuelta} elemento {i}: {a} contra {e}");
                }
            }
        }
    }
}

/// con S >= 16 MB la atencion por teselas corre en bf16 aunque haya 1, 2 o 3 hilos (en f32 con menos de 4 cae al
/// respaldo). f32: dentro de 5e-4 de la referencia. bf16: error cuadratico medio contra f32 bajo 3 %, y con 1, 2 y 3 hilos
/// la salida coincide (1e-3) con la de 4 hilos (la ruta que ya existia).
#[test]
fn atencion_grande_con_pocos_hilos_en_bf16_y_f32() {
    use ejecutor::bf16::Precision;
    let (b, s, h, dh) = (2usize, 1100usize, 3usize, 32usize); // S = 2*3*1100^2*4 = 29 MB (>= 16 MB)
    let (bytes, _) = bloque(b, s, h, dh, true, true);
    let m = cargar_bytes(&bytes, &Limites::default()).unwrap();
    let reg = Registro::referencia();
    let x = Tensor::desde_f32(&[b, s, h * dh], &aleatorio(b * s * h * dh, 7, 1.5)).unwrap();
    let ent = [("x", x)];
    let (esp, _) = Plan::desde_modelo(&m, &reg).unwrap().correr(&ent, None).unwrap();
    let esp = esp[0].1.f32s().to_vec();
    let corre = |hilos: usize, prec: Precision| -> Vec<f32> {
        let plan = Plan::desde_modelo_rapido_prec(&m, &reg, hilos, prec).unwrap();
        let a = plan.correr(&ent, None).unwrap().0[0].1.f32s().to_vec();
        let b2 = plan.correr(&ent, None).unwrap().0[0].1.f32s().to_vec();
        assert_eq!(a, b2, "{prec:?} hilos {hilos}: no determinista");
        a
    };
    for hilos in [1usize, 2, 3, 4] {
        let got = corre(hilos, Precision::F32);
        for (i, (a, e)) in got.iter().zip(&esp).enumerate() {
            assert!((a - e).abs() <= 5e-4 * e.abs().max(1.0), "f32 hilos {hilos} elemento {i}: {a} contra {e}");
        }
    }
    if !rutinas::hay_bf16() {
        return;
    }
    let cuatro = corre(4, Precision::Bf16);
    let ecm = |x: &[f32]| (x.iter().zip(&esp).map(|(a, e)| ((a - e) as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
    let rms = (esp.iter().map(|e| (*e as f64).powi(2)).sum::<f64>() / esp.len() as f64).sqrt();
    assert!(ecm(&cuatro) < 0.03 * rms, "bf16 4 hilos lejos de f32: {} contra {rms}", ecm(&cuatro));
    for hilos in [1usize, 2, 3] {
        let got = corre(hilos, Precision::Bf16);
        for (i, (a, e)) in got.iter().zip(&cuatro).enumerate() {
            assert!((a - e).abs() <= 1e-3 * e.abs().max(1.0), "bf16 hilos {hilos} elemento {i}: {a} contra {e} (4 hilos)");
        }
    }
}
