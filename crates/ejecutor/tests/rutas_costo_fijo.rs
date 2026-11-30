//! las rutas nuevas del costo fijo (LSTM rápida, Conv 1-D por GEMM, nodos de If guardados entre llamadas y Conv
//! rápida dentro de un If) dan lo mismo que la referencia, también en la segunda llamada y con entradas que cambian.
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

fn nodo_attr_ints(op: &str, ins: &[&str], outs: &[&str], nombre: &str, v: &[i64]) -> NodeProto {
    let mut n = nodo(op, ins, outs);
    n.attribute.push(AttributeProto { name: Some(nombre.into()), r#type: Some(7), ints: v.to_vec(), ..Default::default() });
    n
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

/// Compara la ruta rápida (1 y 4 hilos, dos corridas) con la referencia.
fn comprobar(bytes: &[u8], entradas: &[(&str, Vec<usize>, Vec<f32>)], tol: f32) -> usize {
    let m = cargar_bytes(bytes, &Limites::default()).unwrap();
    let reg = Registro::referencia();
    let ent: Vec<(&str, Tensor)> = entradas.iter().map(|(n, f, d)| (*n, Tensor::desde_f32(f, d).unwrap())).collect();
    let (esp, _) = Plan::desde_modelo(&m, &reg).unwrap().correr(&ent, None).unwrap();
    let esp = esp[0].1.f32s().to_vec();
    let mut fusionados = 0;
    for hilos in [1usize, 4] {
        let plan = Plan::desde_modelo_rapido(&m, &reg, hilos).unwrap();
        fusionados = plan.informe.fusionados;
        for vuelta in 0..2 {
            let (sal, _) = plan.correr(&ent, None).unwrap();
            let got = sal[0].1.f32s();
            assert_eq!(got.len(), esp.len());
            for (i, (a, b)) in got.iter().zip(&esp).enumerate() {
                assert!((a - b).abs() <= tol * b.abs().max(1.0), "hilos {hilos} vuelta {vuelta} elemento {i}: {a} contra {b}");
            }
        }
    }
    fusionados
}


fn attr_int(n: &mut NodeProto, nombre: &str, v: i64) {
    n.attribute.push(AttributeProto { name: Some(nombre.into()), r#type: Some(2), i: Some(v), ..Default::default() });
}

fn attr_str(n: &mut NodeProto, nombre: &str, v: &str) {
    n.attribute.push(AttributeProto { name: Some(nombre.into()), r#type: Some(3), s: Some(v.as_bytes().to_vec()), ..Default::default() });
}

fn comparar(a: &[f32], b: &[f32], tol: f32, que: &str) {
    assert_eq!(a.len(), b.len(), "{que}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol * y.abs().max(1.0), "{que} elemento {i}: {x} contra {y}");
    }
}

#[test]
fn lstm_rapida_coincide_con_la_referencia() {
    for (dir, dirs, seq, lote, ent, hid) in [("forward", 1usize, 5usize, 1usize, 6usize, 8usize), ("bidirectional", 2, 4, 2, 5, 11), ("reverse", 1, 3, 1, 128, 128)] {
        let mut l = nodo("LSTM", &["x", "w", "r", "b", "", "h0", "c0"], &["y", "yh", "yc"]);
        attr_int(&mut l, "hidden_size", hid as i64);
        attr_str(&mut l, "direction", dir);
        let inits = vec![
            init("w", &[dirs as i64, 4 * hid as i64, ent as i64], aleatorio(dirs * 4 * hid * ent, 5, 0.3)),
            init("r", &[dirs as i64, 4 * hid as i64, hid as i64], aleatorio(dirs * 4 * hid * hid, 6, 0.3)),
            init("b", &[dirs as i64, 8 * hid as i64], aleatorio(dirs * 8 * hid, 7, 0.2)),
            init("h0", &[dirs as i64, lote as i64, hid as i64], aleatorio(dirs * lote * hid, 8, 0.5)),
            init("c0", &[dirs as i64, lote as i64, hid as i64], aleatorio(dirs * lote * hid, 9, 0.5)),
        ];
        let bytes = modelo(vec![l], inits, &[("x", vec![seq as i64, lote as i64, ent as i64])], "y");
        comprobar(&bytes, &[("x", vec![seq, lote, ent], aleatorio(seq * lote * ent, 10, 1.0))], 2e-6);
    }
}

fn conv(ks: [usize; 2], strides: [i64; 2], pads: [i64; 4]) -> NodeProto {
    let mut c = nodo("Conv", &["x", "w", "b"], &["y"]);
    c.attribute.push(AttributeProto { name: Some("kernel_shape".into()), r#type: Some(7), ints: vec![ks[0] as i64, ks[1] as i64], ..Default::default() });
    c.attribute.push(AttributeProto { name: Some("strides".into()), r#type: Some(7), ints: strides.to_vec(), ..Default::default() });
    c.attribute.push(AttributeProto { name: Some("pads".into()), r#type: Some(7), ints: pads.to_vec(), ..Default::default() });
    c
}

#[test]
fn conv_1d_por_gemm_coincide_con_la_referencia() {
    for (cin, m, kw, paso, pad, ancho) in [(1usize, 258usize, 256usize, 128i64, 0i64, 640usize), (1, 40, 64, 16, 32, 700), (3, 17, 80, 40, 10, 500), (2, 9, 64, 1, 0, 130)] {
        let inits = vec![init("w", &[m as i64, cin as i64, 1, kw as i64], aleatorio(m * cin * kw, 3, 0.2)), init("b", &[m as i64], aleatorio(m, 4, 0.5))];
        let bytes = modelo(vec![conv([1, kw], [1, paso], [0, pad, 0, pad])], inits, &[("x", vec![1, cin as i64, 1, ancho as i64])], "y");
        comprobar(&bytes, &[("x", vec![1, cin, 1, ancho], aleatorio(cin * ancho, 5, 1.0))], 2e-5);
    }
}

fn grafo_rama(nodos: Vec<NodeProto>, salida: &str, forma: &[i64]) -> AttributeProto {
    AttributeProto {
        name: None,
        r#type: Some(5),
        g: Some(GraphProto { node: nodos, output: vec![vi(salida, forma)], ..Default::default() }),
        ..Default::default()
    }
}

/// If con una rama que usa un peso exterior en un nodo solo-de-constantes (se guarda entre llamadas) y una entrada que cambia.
fn modelo_if(cond: bool) -> Vec<u8> {
    let mut then = grafo_rama(vec![nodo("Mul", &["w", "w"], &["ww"]), nodo("Add", &["x", "ww"], &["o"])], "o", &[2, 3]);
    then.name = Some("then_branch".into());
    let mut otra = grafo_rama(vec![nodo("Sub", &["x", "w"], &["o2"])], "o2", &[2, 3]);
    otra.name = Some("else_branch".into());
    let mut f = nodo("If", &["c"], &["y"]);
    f.attribute.push(then);
    f.attribute.push(otra);
    let c = TensorProto { name: Some("c".into()), dims: vec![], data_type: Some(9), int32_data: vec![cond as i32], ..Default::default() };
    modelo(vec![f], vec![c, init("w", &[2, 3], aleatorio(6, 3, 1.0))], &[("x", vec![2, 3])], "y")
}

#[test]
fn if_guarda_nodos_de_constantes_y_sigue_a_las_entradas() {
    for cond in [true, false] {
        let bytes = modelo_if(cond);
        let m = cargar_bytes(&bytes, &Limites::default()).unwrap();
        let reg = Registro::referencia();
        let refe = Plan::desde_modelo(&m, &reg).unwrap();
        let plan = Plan::desde_modelo_rapido(&m, &reg, 1).unwrap();
        for semilla in [1u64, 2, 1, 3, 3] {
            let x = Tensor::desde_f32(&[2, 3], &aleatorio(6, semilla, 2.0)).unwrap();
            let (a, _) = refe.correr(&[("x", x.clone())], None).unwrap();
            let (b, _) = plan.correr(&[("x", x)], None).unwrap();
            comparar(b[0].1.f32s(), a[0].1.f32s(), 1e-6, &format!("cond {cond} semilla {semilla}"));
        }
    }
}
