//! la fusión de pasos elementales (cadenas, LayerNorm, epílogo del MatMul) da lo mismo que la referencia en f64,
//! con 1 y 4 hilos y repitiendo la corrida (la segunda usa los pesos empaquetados), y cuando las formas no encajan en la
//! ruta fundida (respaldo) también. Modelos sintéticos.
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
    modelo_v(nodos, inits, entradas, salida, 13)
}

fn modelo_v(nodos: Vec<NodeProto>, inits: Vec<TensorProto>, entradas: &[(&str, Vec<i64>)], salida: &str, version: i64) -> Vec<u8> {
    ModelProto {
        ir_version: Some(8),
        opset_import: vec![OperatorSetIdProto { domain: Some(String::new()), version: Some(version) }],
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

#[test]
fn layernorm_fundida() {
    for (b, t, l) in [(2usize, 5usize, 64usize), (1, 3, 19), (3, 40, 200)] {
        let nodos = vec![
            nodo_attr_ints("ReduceMean", &["x"], &["m"], "axes", &[-1]),
            nodo("Sub", &["x", "m"], &["s"]),
            nodo("Pow", &["s", "dos"], &["p"]),
            nodo_attr_ints("ReduceMean", &["p"], &["v"], "axes", &[-1]),
            nodo("Add", &["v", "eps"], &["a"]),
            nodo("Sqrt", &["a"], &["q"]),
            nodo("Div", &["s", "q"], &["d"]),
            nodo("Mul", &["d", "gamma"], &["g"]),
            nodo("Add", &["g", "beta"], &["y"]),
        ];
        let inits = vec![escalar("dos", 2.0), escalar("eps", 1e-5), init("gamma", &[l as i64], aleatorio(l, 3, 1.5)), init("beta", &[l as i64], aleatorio(l, 4, 1.0))];
        let bytes = modelo(nodos, inits, &[("x", vec![b as i64, t as i64, l as i64])], "y");
        let f = comprobar(&bytes, &[("x", vec![b, t, l], aleatorio(b * t * l, 7, 3.0))], 2e-5);
        assert!(f >= 1, "la LayerNorm debe fundirse");
    }
}

#[test]
fn gelu_y_silu_fundidos() {
    let nodos = vec![
        nodo("Div", &["x", "raiz2"], &["a"]),
        nodo("Erf", &["a"], &["b"]),
        nodo("Add", &["b", "uno"], &["c"]),
        nodo("Mul", &["x", "c"], &["d"]),
        nodo("Mul", &["d", "medio"], &["y"]),
    ];
    let inits = vec![escalar("raiz2", std::f32::consts::SQRT_2), escalar("uno", 1.0), escalar("medio", 0.5)];
    let bytes = modelo(nodos, inits, &[("x", vec![3, 2000])], "y");
    let f = comprobar(&bytes, &[("x", vec![3, 2000], aleatorio(6000, 11, 4.0))], 2e-6);
    assert!(f >= 1, "el Gelu debe fundirse");

    // Silu seguido de pasos por columna, por fila y un Relu
    let nodos = vec![
        nodo("Sigmoid", &["x"], &["s"]),
        nodo("Mul", &["x", "s"], &["m"]),
        nodo("Sub", &["m", "col"], &["c"]),
        nodo("Mul", &["fila", "c"], &["f"]),
        nodo("Relu", &["f"], &["y"]),
    ];
    let inits = vec![init("col", &[4, 1], aleatorio(4, 5, 1.0)), init("fila", &[100], aleatorio(100, 6, 2.0))];
    let bytes = modelo(nodos, inits, &[("x", vec![4, 100])], "y");
    let f = comprobar(&bytes, &[("x", vec![4, 100], aleatorio(400, 12, 3.0))], 2e-6);
    assert!(f >= 1);
}

#[test]
fn cadena_con_formas_que_no_encajan_usa_el_respaldo() {
    // La salida es más grande que la cabeza: la ruta fundida no aplica y corren los nodos sueltos.
    let nodos = vec![nodo("Mul", &["x", "w"], &["a"]), nodo("Relu", &["a"], &["b"]), nodo("Add", &["b", "uno"], &["y"])];
    let inits = vec![init("w", &[2, 1, 100], aleatorio(200, 8, 1.0)), escalar("uno", 1.0)];
    let bytes = modelo(nodos, inits, &[("x", vec![4, 100])], "y");
    comprobar(&bytes, &[("x", vec![4, 100], aleatorio(400, 13, 2.0))], 1e-6);
}

#[test]
fn matmul_con_epilogo() {
    for (m, k, n) in [(70usize, 48usize, 100usize), (5, 300, 33), (198, 192, 192)] {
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
        let bytes = modelo(nodos, inits, &[("x", vec![1, m as i64, k as i64])], "y");
        let f = comprobar(&bytes, &[("x", vec![1, m, k], aleatorio(m * k, 9, 1.0))], 2e-5);
        assert!(f >= 1, "el epílogo debe fundirse");
    }
}

#[test]
fn gemm_rapido() {
    for (tb, n, k) in [(false, 40usize, 30usize), (true, 1000, 512), (true, 17, 9)] {
        let mut g = nodo("Gemm", &["x", "w", "c"], &["y"]);
        g.attribute.push(AttributeProto { name: Some("transB".into()), r#type: Some(2), i: Some(tb as i64), ..Default::default() });
        let dims = if tb { vec![n as i64, k as i64] } else { vec![k as i64, n as i64] };
        let inits = vec![init("w", &dims, aleatorio(n * k, 31, 0.2)), init("c", &[n as i64], aleatorio(n, 32, 1.0))];
        let bytes = modelo(vec![g], inits, &[("x", vec![3, k as i64])], "y");
        comprobar(&bytes, &[("x", vec![3, k], aleatorio(3 * k, 33, 1.0))], 2e-5);
    }
}

fn init_i64(nombre: &str, v: &[i64]) -> TensorProto {
    TensorProto { name: Some(nombre.into()), dims: vec![v.len() as i64], data_type: Some(7), int64_data: v.to_vec(), ..Default::default() }
}

#[test]
fn slice_con_pasos() {
    // (inicio, fin, ejes, pasos) sobre [2, 3, 9, 8]
    let casos: Vec<(Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>)> = vec![
        (vec![0, 0], vec![9, 8], vec![2, 3], vec![2, 2]),
        (vec![1, 1], vec![9, 8], vec![2, 3], vec![2, 1]),
        (vec![0, 1], vec![3, 8], vec![1, 3], vec![1, 3]),
        (vec![1], vec![2], vec![0], vec![1]),
        (vec![0, 0, 0], vec![2, 9, 8], vec![0, 2, 3], vec![2, 4, 3]),
    ];
    for (ini, fin, ejes, pasos) in casos {
        let nodos = vec![nodo("Slice", &["x", "i", "f", "e", "p"], &["y"])];
        let inits = vec![init_i64("i", &ini), init_i64("f", &fin), init_i64("e", &ejes), init_i64("p", &pasos)];
        let bytes = modelo(nodos, inits, &[("x", vec![2, 3, 9, 8])], "y");
        comprobar(&bytes, &[("x", vec![2, 3, 9, 8], aleatorio(432, 41, 2.0))], 0.0);
    }
}

/// Revisión: una constante de un elemento y rango alto no es un escalar para el epílogo, porque sube el rango de
/// la salida. Fundirla dejaba `[3, 5]` donde la referencia y ORT dan `[1, 1, 3, 5]`.
#[test]
fn escala_de_rango_alto_conserva_la_forma() {
    let bytes = modelo(
        vec![nodo("MatMul", &["a", "b"], &["m"]), nodo("Mul", &["m", "k"], &["s"])],
        vec![init("b", &[4, 5], aleatorio(20, 3, 1.0)), init("k", &[1, 1, 1, 1], vec![2.0])],
        &[("a", vec![3, 4])],
        "s",
    );
    let m = cargar_bytes(&bytes, &Limites::default()).unwrap();
    let reg = Registro::referencia();
    let ent = [("a", Tensor::desde_f32(&[3, 4], &aleatorio(12, 7, 1.0)).unwrap())];
    let (esp, _) = Plan::desde_modelo(&m, &reg).unwrap().correr(&ent, None).unwrap();
    assert_eq!(esp[0].1.forma(), [1, 1, 3, 5]);
    for hilos in [1usize, 4] {
        let plan = Plan::desde_modelo_rapido(&m, &reg, hilos).unwrap();
        let (sal, _) = plan.correr(&ent, None).unwrap();
        assert_eq!(sal[0].1.forma(), esp[0].1.forma(), "hilos {hilos}");
    }
}

/// la atención fundida (S de 17.6 MB, por encima del umbral) da lo mismo que la referencia, con 1 hilo (respaldo)
/// y con 4 (teselas), y repitiendo la corrida.
#[test]
fn atencion_fundida_da_lo_mismo() {
    let n = 2100usize;
    let d = 8usize;
    let bytes = modelo(
        vec![
            nodo_attr_ints("Transpose", &["k"], &["kt"], "perm", &[0, 2, 1]),
            nodo("MatMul", &["q", "kt"], &["qk"]),
            nodo("Mul", &["qk", "esc"], &["e"]),
            nodo("Softmax", &["e"], &["s"]),
            nodo("MatMul", &["s", "v"], &["sal"]),
        ],
        vec![escalar("esc", 0.35)],
        &[("q", vec![1, n as i64, d as i64]), ("k", vec![1, n as i64, d as i64]), ("v", vec![1, n as i64, d as i64])],
        "sal",
    );
    let ents = [
        ("q", vec![1, n, d], aleatorio(n * d, 11, 1.0)),
        ("k", vec![1, n, d], aleatorio(n * d, 12, 1.0)),
        ("v", vec![1, n, d], aleatorio(n * d, 13, 1.0)),
    ];
    assert!(comprobar(&bytes, &ents, 1e-3) >= 1, "no se fundió");
}

/// la normalización L2 (Abs, Pow 2, ReduceSum, Pow 0.5, Clip, Div) se funde y da lo mismo, también con filas largas (respaldo).
#[test]
fn norma_l2_fundida() {
    for (b, t, l) in [(2usize, 5usize, 32usize), (1, 3, 19), (4, 7, 1500)] {
        let mut rs = nodo_attr_ints("ReduceSum", &["p"], &["r"], "axes", &[-1]);
        rs.attribute.push(AttributeProto { name: Some("keepdims".into()), r#type: Some(2), i: Some(1), ..Default::default() });
        let nodos = vec![
            nodo("Abs", &["x"], &["a"]),
            nodo("Pow", &["a", "dos"], &["p"]),
            rs,
            nodo("Pow", &["r", "medio"], &["w"]),
            nodo("Clip", &["w", "minimo"], &["c"]),
            nodo("Div", &["x", "c"], &["y"]),
        ];
        let inits = vec![escalar("dos", 2.0), escalar("medio", 0.5), escalar("minimo", 1e-12)];
        let bytes = modelo_v(nodos, inits, &[("x", vec![b as i64, t as i64, l as i64])], "y", 11);
        let f = comprobar(&bytes, &[("x", vec![b, t, l], aleatorio(b * t * l, 5, 3.0))], 2e-5);
        assert!(f >= 1, "la norma L2 debe fundirse");
    }
}
