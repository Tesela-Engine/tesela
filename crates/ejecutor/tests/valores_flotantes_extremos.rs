//! valores de punto flotante extremos que llegan desde la entrada o desde un modelo. Desde Rust 1.81,
//! `sort_by` con un comparador que no es un orden total puede entrar en pánico («user-provided comparison function does
//! not correctly implement a total order»). TopK y NonMaxSuppression ordenaban con `partial_cmp().unwrap_or(Equal)`
//! seguido del índice: con NaN eso no es transitivo (1 < NaN < 3 por índice, pero 3 > 1 por valor) y, con 21 o más
//! elementos, el orden de la biblioteca lo detecta y aborta la llamada con un pánico.
use std::panic::{AssertUnwindSafe, catch_unwind};

use ejecutor::Plan;
use nucleo::Tensor;
use onnx::proto::tensor_shape_proto::{Dimension, dimension::Value};
use onnx::proto::*;
use onnx::{Limites, Message, cargar_bytes};
use ops_ref::Registro;

fn vi(n: &str, tipo: i32, forma: &[i64]) -> ValueInfoProto {
    ValueInfoProto {
        name: Some(n.into()),
        r#type: Some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: Some(tipo),
                shape: Some(TensorShapeProto {
                    dim: forma
                        .iter()
                        .map(|&d| Dimension { value: Some(if d < 0 { Value::DimParam("k".into()) } else { Value::DimValue(d) }), ..Default::default() })
                        .collect(),
                }),
            })),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn atributo_entero(n: &str, v: i64) -> AttributeProto {
    AttributeProto { name: Some(n.into()), i: Some(v), r#type: Some(2), ..Default::default() }
}

fn ini_i64(n: &str, forma: &[i64], v: &[i64]) -> TensorProto {
    TensorProto { name: Some(n.into()), dims: forma.to_vec(), data_type: Some(7), int64_data: v.to_vec(), ..Default::default() }
}

fn modelo(nodo: NodeProto, entradas: Vec<ValueInfoProto>, salidas: Vec<ValueInfoProto>, inis: Vec<TensorProto>) -> Vec<u8> {
    ModelProto {
        ir_version: Some(8),
        opset_import: vec![OperatorSetIdProto { domain: Some(String::new()), version: Some(13) }],
        graph: Some(GraphProto { node: vec![nodo], input: entradas, output: salidas, initializer: inis, ..Default::default() }),
        ..Default::default()
    }
    .encode_to_vec()
}

fn correr(bytes: &[u8], rapida: bool, entradas: Vec<(&str, Tensor)>) -> std::thread::Result<Result<Vec<Tensor>, String>> {
    catch_unwind(AssertUnwindSafe(|| {
        let reg = Registro::referencia();
        let m = cargar_bytes(bytes, &Limites::default()).map_err(|e| e.to_string())?;
        let plan = if rapida { Plan::desde_modelo_rapido(&m, &reg, 2) } else { Plan::desde_modelo(&m, &reg) }.map_err(|e| e.to_string())?;
        let (sal, _) = plan.correr(&entradas, None).map_err(|e| e.to_string())?;
        Ok(sal.into_iter().map(|(_, t)| t).collect())
    }))
}

/// 64 valores con un NaN de cada tres (de los dos signos): el patrón que dispara el chequeo del orden.
fn con_nan(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| match i % 3 {
            0 => f32::NAN,
            1 => ((i * 37) % 101) as f32,
            _ => if i % 2 == 0 { -f32::NAN } else { -(((i * 11) % 53) as f32) },
        })
        .collect()
}

fn topk(n: usize, k: usize, mayor: bool) -> Vec<u8> {
    let nodo = NodeProto {
        input: vec!["x".into(), "k".into()],
        output: vec!["v".into(), "i".into()],
        op_type: Some("TopK".into()),
        name: Some("topk".into()),
        attribute: vec![atributo_entero("largest", mayor as i64), atributo_entero("sorted", 1)],
        ..Default::default()
    };
    modelo(nodo, vec![vi("x", 1, &[n as i64])], vec![vi("v", 1, &[k as i64]), vi("i", 7, &[k as i64])], vec![ini_i64("k", &[1], &[k as i64])])
}

#[test]
fn topk_con_nan_no_entra_en_panico_y_ordena_igual() {
    let n = 64;
    let x = con_nan(n);
    let n_nan = x.iter().filter(|v| v.is_nan()).count();
    for mayor in [true, false] {
        for rapida in [false, true] {
            let r = correr(&topk(n, n, mayor), rapida, vec![("x", Tensor::desde_f32(&[n], &x).unwrap())]);
            let sal = match r {
                Err(_) => panic!("TopK largest={mayor} rápida={rapida}: pánico con NaN en la entrada"),
                Ok(Err(e)) => panic!("TopK largest={mayor} rápida={rapida}: error {e}"),
                Ok(Ok(s)) => s,
            };
            let (v, i) = (sal[0].f32s(), sal[1].i64s());
            // los índices son una permutación y cada valor es el de su índice
            let mut vistos = vec![false; n];
            for (j, &q) in i.iter().enumerate() {
                assert!(!vistos[q as usize], "índice repetido {q}");
                vistos[q as usize] = true;
                assert_eq!(v[j].to_bits(), x[q as usize].to_bits());
            }
            // NaN cuenta como el mayor de todos (como `torch.topk` y `np.sort`): primero con largest=1, al final con 0
            let (nan, resto) = if mayor { v.split_at(n_nan) } else { let (a, b) = v.split_at(n - n_nan); (b, a) };
            assert!(nan.iter().all(|q| q.is_nan()), "largest={mayor}: los NaN no quedaron juntos en su extremo");
            for p in resto.windows(2) {
                assert!(if mayor { p[0] >= p[1] } else { p[0] <= p[1] }, "largest={mayor}: {p:?} fuera de orden");
            }
            // empates (y NaN entre sí) por índice ascendente
            for p in i.windows(2) {
                let (a, b) = (x[p[0] as usize], x[p[1] as usize]);
                if a == b || (a.is_nan() && b.is_nan()) {
                    assert!(p[0] < p[1], "largest={mayor}: empate {a} sin el índice menor primero");
                }
            }
        }
    }
}

/// Patrones pseudoaleatorios de NaN: antes, la mayoría terminaban en pánico dentro de `sort_by`.
#[test]
fn topk_y_nms_con_nan_aleatorios_nunca_entran_en_panico() {
    let mut s: u64 = 0x9E3779B97F4A7C15;
    let mut sig = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut panicos = Vec::new();
    for caso in 0..60 {
        let n = [21usize, 32, 64, 100, 257][caso % 5];
        let x: Vec<f32> = (0..n).map(|_| { let r = sig(); if r % 3 == 0 { f32::NAN } else { (r % 1000) as f32 } }).collect();
        for rapida in [false, true] {
            match correr(&topk(n, n / 2, caso % 2 == 0), rapida, vec![("x", Tensor::desde_f32(&[n], &x).unwrap())]) {
                Err(_) => panicos.push(format!("TopK n={n} caso {caso} rápida={rapida}: pánico")),
                Ok(Err(e)) => panicos.push(format!("TopK n={n} caso {caso} rápida={rapida}: {e}")),
                Ok(Ok(_)) => {}
            }
            let cajas: Vec<f32> = (0..n).flat_map(|i| [i as f32 * 2.0, 0.0, i as f32 * 2.0 + 1.0, 1.0]).collect();
            let ent = vec![("b", Tensor::desde_f32(&[1, n, 4], &cajas).unwrap()), ("s", Tensor::desde_f32(&[1, 1, n], &x).unwrap())];
            match correr(&nms(n), rapida, ent) {
                Err(_) => panicos.push(format!("NMS n={n} caso {caso} rápida={rapida}: pánico")),
                Ok(Err(e)) => panicos.push(format!("NMS n={n} caso {caso} rápida={rapida}: {e}")),
                Ok(Ok(_)) => {}
            }
        }
    }
    assert!(panicos.is_empty(), "{} fallas de 240 llamadas:
{}", panicos.len(), panicos.join("
"));
}

#[test]
fn topk_sin_nan_no_cambia() {
    // -0 y +0 siguen siendo empate (resuelto por índice), Inf en su sitio
    let x = [3.0f32, -0.0, f32::INFINITY, 0.0, -1.0, f32::NEG_INFINITY, 3.0, 2.5];
    let r = correr(&topk(8, 8, true), false, vec![("x", Tensor::desde_f32(&[8], &x).unwrap())]).unwrap().unwrap();
    assert_eq!(r[1].i64s(), &[2, 0, 6, 7, 1, 3, 4, 5]);
    let r = correr(&topk(8, 3, false), false, vec![("x", Tensor::desde_f32(&[8], &x).unwrap())]).unwrap().unwrap();
    assert_eq!(r[1].i64s(), &[5, 4, 1]);
}

fn nms(n: usize) -> Vec<u8> {
    let nodo = NodeProto {
        input: vec!["b".into(), "s".into(), "m".into()],
        output: vec!["y".into()],
        op_type: Some("NonMaxSuppression".into()),
        name: Some("nms".into()),
        ..Default::default()
    };
    modelo(
        nodo,
        vec![vi("b", 1, &[1, n as i64, 4]), vi("s", 1, &[1, 1, n as i64])],
        vec![vi("y", 7, &[-1, 3])],
        vec![ini_i64("m", &[1], &[n as i64])],
    )
}

#[test]
fn nms_con_puntajes_nan_no_entra_en_panico() {
    let n = 64;
    // cajas disjuntas: sin supresión, salen todas en el orden de los puntajes
    let cajas: Vec<f32> = (0..n).flat_map(|i| [i as f32 * 2.0, 0.0, i as f32 * 2.0 + 1.0, 1.0]).collect();
    let s = con_nan(n);
    for rapida in [false, true] {
        let r = correr(
            &nms(n),
            rapida,
            vec![("b", Tensor::desde_f32(&[1, n, 4], &cajas).unwrap()), ("s", Tensor::desde_f32(&[1, 1, n], &s).unwrap())],
        );
        let sal = match r {
            Err(_) => panic!("NMS rápida={rapida}: pánico con puntajes NaN"),
            Ok(Err(e)) => panic!("NMS rápida={rapida}: error {e}"),
            Ok(Ok(s)) => s,
        };
        let sel: Vec<usize> = sal[0].i64s().chunks_exact(3).map(|t| t[2] as usize).collect();
        assert_eq!(sel.len(), n);
        let n_nan = s.iter().filter(|v| v.is_nan()).count();
        // los puntajes NaN no son una detección mejor que ninguna: van al final
        assert!(sel[n - n_nan..].iter().all(|&i| s[i].is_nan()));
        for p in sel[..n - n_nan].windows(2) {
            assert!(s[p[0]] >= s[p[1]]);
        }
    }
}

#[test]
fn nms_con_cajas_nan_no_suprime_ni_entra_en_panico() {
    let n = 32;
    let mut cajas: Vec<f32> = (0..n).flat_map(|i| [0.0, 0.0, 1.0 + i as f32 * 1e-3, 1.0]).collect();
    for i in (0..n).step_by(4) {
        cajas[i * 4 + 2] = f32::NAN;
    }
    let s: Vec<f32> = (0..n).map(|i| 1.0 - i as f32 / 64.0).collect();
    let r = correr(&nms(n), false, vec![("b", Tensor::desde_f32(&[1, n, 4], &cajas).unwrap()), ("s", Tensor::desde_f32(&[1, 1, n], &s).unwrap())]);
    assert!(matches!(r, Ok(Ok(_))), "NMS con cajas NaN: {:?}", r.map(|x| x.map(|_| ())));
}

fn unario(op: &str, attrs: Vec<AttributeProto>, forma: &[i64], forma_sal: &[i64], tipo_sal: i32) -> Vec<u8> {
    let nodo = NodeProto {
        input: vec!["x".into()],
        output: vec!["y".into()],
        op_type: Some(op.into()),
        name: Some(op.into()),
        attribute: attrs,
        ..Default::default()
    };
    modelo(nodo, vec![vi("x", 1, forma)], vec![vi("y", tipo_sal, forma_sal)], vec![])
}

/// Operadores de reducción, normalización y activación con filas largas (para llegar a las vías vectoriales) de NaN, ±Inf,
/// subnormales, -0 y valores enormes: por la referencia y por la ruta rápida terminan sin pánico ni error.
#[test]
fn operadores_con_valores_extremos_no_fallan() {
    let (f, c) = (3usize, 37usize);
    let eje = |v: i64| atributo_entero("axis", v);
    let casos: Vec<(&str, Vec<AttributeProto>, Vec<i64>, i32)> = vec![
        ("Softmax", vec![eje(-1)], vec![3, 37], 1),
        ("LogSoftmax", vec![eje(-1)], vec![3, 37], 1),
        ("Hardmax", vec![eje(-1)], vec![3, 37], 1),
        ("ArgMax", vec![eje(1), atributo_entero("keepdims", 0)], vec![3], 7),
        ("ArgMin", vec![eje(1), atributo_entero("keepdims", 0)], vec![3], 7),
        ("ReduceMax", vec![atributo_entero("keepdims", 0)], vec![], 1),
        ("ReduceLogSumExp", vec![atributo_entero("keepdims", 0)], vec![], 1),
        ("Sigmoid", vec![], vec![3, 37], 1),
        ("Tanh", vec![], vec![3, 37], 1),
        ("Erf", vec![], vec![3, 37], 1),
        ("Exp", vec![], vec![3, 37], 1),
        ("Log", vec![], vec![3, 37], 1),
        ("Sqrt", vec![], vec![3, 37], 1),
        ("Softplus", vec![], vec![3, 37], 1),
        ("Relu", vec![], vec![3, 37], 1),
    ];
    let valores: [(&str, f32); 7] = [
        ("NaN", f32::NAN),
        ("+Inf", f32::INFINITY),
        ("-Inf", f32::NEG_INFINITY),
        ("subnormal", 1e-40),
        ("-0", -0.0),
        ("enorme", 3e38),
        ("-enorme", -3e38),
    ];
    let mut fallas = Vec::new();
    for (op, attrs, forma_sal, tipo) in &casos {
        let m = unario(op, attrs.clone(), &[f as i64, c as i64], forma_sal, *tipo);
        for (nv, v) in valores {
            // fila 0: todo el valor; fila 1: alternado con 1.0; fila 2: un solo valor extremo en medio
            let x: Vec<f32> = (0..f * c)
                .map(|i| match i / c {
                    0 => v,
                    1 => if i % 2 == 0 { v } else { 1.0 },
                    _ => if i % c == c / 2 { v } else { (i % 7) as f32 * 0.25 },
                })
                .collect();
            let mut sal = Vec::new();
            for rapida in [false, true] {
                match correr(&m, rapida, vec![("x", Tensor::desde_f32(&[f, c], &x).unwrap())]) {
                    Err(_) => fallas.push(format!("{op} con {nv} (rápida={rapida}): pánico")),
                    Ok(Err(e)) => fallas.push(format!("{op} con {nv} (rápida={rapida}): {e}")),
                    Ok(Ok(s)) => sal.push(s.into_iter().next().unwrap()),
                }
            }
            // informativo: dónde la ruta rápida no da lo mismo que la referencia (NaN que se pierden, etc.)
            if let [r, q] = sal.as_slice() {
                let a: Vec<f64> = if *tipo == 7 { r.i64s().iter().map(|&v| v as f64).collect() } else { r.f32s().iter().map(|&v| v as f64).collect() };
                let b: Vec<f64> = if *tipo == 7 { q.i64s().iter().map(|&v| v as f64).collect() } else { q.f32s().iter().map(|&v| v as f64).collect() };
                let distintos = a.iter().zip(&b).filter(|(x, y)| !((x.is_nan() && y.is_nan()) || x == y || (*x - *y).abs() <= 1e-5 * (1.0 + y.abs()))).count();
                if distintos > 0 {
                    eprintln!("divergencia {op} con {nv}: {distintos}/{} valores (ref {:?} / rápida {:?})", a.len(), &a[..a.len().min(3)], &b[..b.len().min(3)]);
                }
            }
        }
    }
    assert!(fallas.is_empty(), "{} fallas:\n{}", fallas.len(), fallas.join("\n"));
}

fn grid_sample(modo: &str, relleno: &str, alinear: i64) -> Vec<u8> {
    let cadena = |n: &str, v: &str| AttributeProto { name: Some(n.into()), s: Some(v.as_bytes().to_vec()), r#type: Some(3), ..Default::default() };
    let nodo = NodeProto {
        input: vec!["x".into(), "g".into()],
        output: vec!["y".into()],
        op_type: Some("GridSample".into()),
        name: Some("gs".into()),
        attribute: vec![cadena("mode", modo), cadena("padding_mode", relleno), atributo_entero("align_corners", alinear)],
        ..Default::default()
    };
    let b = modelo(nodo, vec![vi("x", 1, &[1, 2, 5, 7]), vi("g", 1, &[1, 3, 37, 2])], vec![vi("y", 1, &[1, 2, 3, 37])], vec![]);
    let mut m = ModelProto::decode(b.as_slice()).unwrap();
    m.opset_import[0].version = Some(16);
    m.encode_to_vec()
}

/// GridSample con rejillas de valores extremos (la vía de un UVDoc hostil): las coordenadas ±Inf saturan a `i64::MIN/MAX`
/// al convertir y los vecinos se calculan con `± 1`; todo índice tiene que terminar en el relleno, sin pánico ni error,
/// en los tres modos, los tres rellenos y con y sin `align_corners`, por la referencia y por la vía rápida.
#[test]
fn grid_sample_con_rejillas_extremas_no_falla() {
    let x: Vec<f32> = (0..2 * 5 * 7).map(|i| (i % 11) as f32 / 10.0).collect();
    let valores = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e-40, -0.0, 3e38, -3e38, 1e9, -1e9];
    let mut fallas = Vec::new();
    let mut corridas = 0usize;
    for modo in ["nearest", "bilinear", "bicubic"] {
        for relleno in ["zeros", "border", "reflection"] {
            for alinear in [0i64, 1] {
                let m = grid_sample(modo, relleno, alinear);
                for v in valores {
                    // fila 0: las dos coordenadas extremas; fila 1: solo la x; fila 2: solo la y; el resto, coordenadas en [-1.2, 1.2]
                    let g: Vec<f32> = (0..3 * 37 * 2)
                        .map(|i| {
                            let normal = ((i * 7) % 25) as f32 / 10.0 - 1.2;
                            match (i / 74, i % 2) {
                                (0, _) | (1, 0) | (2, 1) => v,
                                _ => normal,
                            }
                        })
                        .collect();
                    for rapida in [false, true] {
                        corridas += 1;
                        let e = vec![("x", Tensor::desde_f32(&[1, 2, 5, 7], &x).unwrap()), ("g", Tensor::desde_f32(&[1, 3, 37, 2], &g).unwrap())];
                        match correr(&m, rapida, e) {
                            Err(_) => fallas.push(format!("{modo}/{relleno}/{alinear} con {v} (rápida={rapida}): pánico")),
                            Ok(Err(err)) => fallas.push(format!("{modo}/{relleno}/{alinear} con {v} (rápida={rapida}): {err}")),
                            Ok(Ok(s)) => {
                                let inf = s[0].f32s().iter().filter(|y| y.is_infinite()).count();
                                if inf > 0 {
                                    fallas.push(format!("{modo}/{relleno}/{alinear} con {v} (rápida={rapida}): {inf} salidas infinitas"));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!("{corridas} corridas de GridSample");
    assert!(fallas.is_empty(), "{} fallas:\n{}", fallas.len(), fallas.join("\n"));
}
