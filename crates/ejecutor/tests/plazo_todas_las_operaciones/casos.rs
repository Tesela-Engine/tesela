//! El peor caso de cada operación del registro: la forma grande y los atributos que multiplican el trabajo. Los
//! casos lineales van a `N` elementos y su `factor` lleva el tiempo medido al tope por tensor (2^30); los que tienen
//! multiplicadores (núcleo, repeticiones, cajas, eslabones) se arman con el multiplicador y su `factor` lleva al peor
//! que admiten los topes vigentes.
use nucleo::Tensor;
use onnx::proto::NodeProto;

use super::comun::*;

pub struct Caso {
    /// Tipo del registro que cubre (o el núcleo rápido, entre corchetes, si es una fusión de varios nodos).
    pub tipo: &'static str,
    pub nombre: String,
    pub bytes: Vec<u8>,
    pub ents: Vec<(String, Tensor)>,
    /// Trabajo del peor caso que pasan los topes / trabajo de este caso.
    pub factor: f64,
    pub cota: &'static str,
}

pub const N: usize = 1 << 24;
const LADO: usize = 1 << 12;
const TOPE: f64 = (1u64 << 30) as f64;
const LINEAL: &str = "tope por tensor (2^30)";

fn runs(ents: &[Ent]) -> Vec<(String, Tensor)> {
    ents.iter().enumerate().filter_map(|(i, x)| if let Ent::Run(t) = x { Some((format!("e{i}"), t.clone())) } else { None }).collect()
}

fn uno(tipo: &'static str, nombre: &str, opset: i64, ents: Vec<Ent>, n_sal: usize, atr: Vec<onnx::proto::AttributeProto>, factor: f64, cota: &'static str) -> Caso {
    Caso { tipo, nombre: nombre.to_string(), bytes: modelo(tipo, opset, &ents, n_sal, atr), ents: runs(&ents), factor, cota }
}

fn lineal(tipo: &'static str, opset: i64, ents: Vec<Ent>, n_sal: usize, atr: Vec<onnx::proto::AttributeProto>) -> Caso {
    uno(tipo, tipo, opset, ents, n_sal, atr, TOPE / N as f64, LINEAL)
}

/// Grafo de varios nodos: `ents` son (nombre, entrada).
fn grafo(tipo: &'static str, nombre: &str, opset: i64, nodos: Vec<NodeProto>, ents: Vec<(&str, Ent)>, sal: &str, factor: f64, cota: &'static str) -> Caso {
    let mut g = onnx::proto::GraphProto { name: Some("g".into()), node: nodos, ..Default::default() };
    let mut run = Vec::new();
    for (n, x) in ents {
        match x {
            Ent::Run(t) => {
                g.input.push(info(n, Some(&t)));
                run.push((n.to_string(), t));
            }
            Ent::Cte(t) => g.initializer.push(proto_de(n, &t)),
            Ent::No => {}
        }
    }
    g.output = vec![info(sal, None)];
    Caso { tipo, nombre: nombre.to_string(), bytes: codificar(g, opset), ents: run, factor, cota }
}

pub type Hacer = Box<dyn Fn() -> Caso>;

/// Los casos, perezosos: cada uno arma sus tensores solo al pedirlo.
pub fn casos() -> Vec<Hacer> {
    use Ent::{Cte, No, Run};
    let x = || Run(f(&[N]));
    let uno_f = || Run(fv(&[1], 0.75));
    let bits = |n: usize| Run(e(&[n], |i| (i % 2) as i64));
    let ent = |n: usize| Run(e(&[n], |i| (i % 1000) as i64 + 1));
    let esc_i = |v: i64| Run(Tensor::desde_i64(&[1], &[v]).unwrap());
    let cuad = || Run(f(&[LADO, LADO]));
    let img = || Run(f(&[1, 64, 512, 512]));
    let canal = || Cte(f(&[64]));
    let mut v: Vec<Hacer> = Vec::new();
    macro_rules! p {
        ($e:expr) => {
            v.push(Box::new(move || $e))
        };
    }

    // Elementales de una entrada: un recorrido de la entrada.
    for t in [
        "Abs", "Acos", "Acosh", "Asin", "Asinh", "Atan", "Atanh", "Ceil", "Celu", "Cos", "Cosh", "Elu", "Erf", "Exp", "Floor",
        "HardSigmoid", "HardSwish", "IsInf", "IsNaN", "LeakyRelu", "Log", "Mish", "Neg", "Reciprocal", "Relu", "Round", "Selu",
        "Shrink", "Sigmoid", "Sign", "Sin", "Sinh", "Softplus", "Softsign", "Sqrt", "Tan", "Tanh", "ThresholdedRelu", "Dropout",
        "Identity",
    ] {
        p!(lineal(t, 21, vec![x()], 1, vec![]));
    }
    p!(lineal("Gelu", 20, vec![x()], 1, vec![]));
    p!(lineal("Swish", 24, vec![x()], 1, vec![]));
    p!(lineal("Not", 21, vec![bits(N)], 1, vec![]));
    p!(lineal("BitwiseNot", 21, vec![ent(N)], 1, vec![]));
    p!(lineal("Cast", 21, vec![x()], 1, vec![ai("to", 7)]));
    p!(lineal("CastLike", 21, vec![x(), esc_i(1)], 1, vec![]));
    p!(lineal("Clip", 21, vec![x(), Run(fv(&[], 0.2)), Run(fv(&[], 0.8))], 1, vec![]));
    // Binarias con transmisión: la salida manda.
    for t in ["Add", "Sub", "Mul", "Div", "Pow", "Max", "Min", "Sum", "Mean", "Equal", "Less", "Greater", "LessOrEqual", "GreaterOrEqual", "PRelu"] {
        p!(lineal(t, 21, vec![x(), uno_f()], 1, vec![]));
    }
    p!(lineal("Mod", 21, vec![x(), uno_f()], 1, vec![ai("fmod", 1)]));
    for t in ["And", "Or", "Xor"] {
        p!(lineal(t, 21, vec![bits(N), bits(1)], 1, vec![]));
    }
    for t in ["BitwiseAnd", "BitwiseOr", "BitwiseXor"] {
        p!(lineal(t, 21, vec![ent(N), esc_i(3)], 1, vec![]));
    }
    p!(lineal("BitShift", 21, vec![ent(N), esc_i(3)], 1, vec![a_s("direction", "LEFT")]));
    p!(lineal("Where", 21, vec![bits(N), x(), uno_f()], 1, vec![]));
    // Reducciones y normalizaciones: unos pocos recorridos de la entrada.
    for t in ["ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp", "ReduceMax", "ReduceMean", "ReduceMin", "ReduceProd", "ReduceSum", "ReduceSumSquare"] {
        p!(lineal(t, 21, vec![x()], 1, vec![]));
    }
    p!(lineal("ArgMax", 21, vec![x()], 1, vec![ai("axis", 0)]));
    p!(lineal("ArgMin", 21, vec![x()], 1, vec![ai("axis", 0)]));
    for t in ["Softmax", "LogSoftmax", "Hardmax"] {
        p!(lineal(t, 21, vec![cuad()], 1, vec![]));
    }
    p!(lineal("CumSum", 21, vec![x(), Run(Tensor::desde_i64(&[], &[0]).unwrap())], 1, vec![]));
    p!(lineal("CumProd", 21, vec![x(), Run(Tensor::desde_i64(&[], &[0]).unwrap())], 1, vec![]));
    p!(uno("TopK", "TopK k=n", 21, vec![x(), esc_i(N as i64)], 2, vec![], TOPE / N as f64 * 30.0 / 24.0, "tope por tensor; n log n"));
    p!(lineal("NonZero", 21, vec![bits(N)], 1, vec![]));
    p!(lineal("Compress", 21, vec![x(), bits(N)], 1, vec![ai("axis", 0)]));
    p!(lineal("LayerNormalization", 21, vec![cuad(), Cte(f(&[LADO])), Cte(f(&[LADO]))], 1, vec![]));
    p!(lineal("RMSNormalization", 23, vec![cuad(), Cte(f(&[LADO]))], 1, vec![]));
    p!(lineal("LpNormalization", 21, vec![cuad()], 1, vec![]));
    p!(lineal("GroupNormalization", 21, vec![img(), canal(), canal()], 1, vec![ai("num_groups", 8)]));
    p!(lineal("InstanceNormalization", 21, vec![img(), canal(), canal()], 1, vec![]));
    p!(lineal("MeanVarianceNormalization", 21, vec![img()], 1, vec![]));
    p!(lineal("BatchNormalization", 21, vec![img(), canal(), canal(), canal(), Cte(fv(&[64], 1.0))], 1, vec![]));
    p!(lineal("GlobalAveragePool", 21, vec![img()], 1, vec![]));
    p!(lineal("GlobalMaxPool", 21, vec![img()], 1, vec![]));
    // Forma y copia: la salida manda.
    p!(lineal("Concat", 21, vec![Run(f(&[N / 2])), Run(f(&[N / 2]))], 1, vec![ai("axis", 0)]));
    p!(lineal("Expand", 21, vec![uno_f(), esc_i(N as i64)], 1, vec![]));
    p!(lineal("Tile", 21, vec![uno_f(), esc_i(N as i64)], 1, vec![]));
    p!(lineal("Flatten", 21, vec![cuad()], 1, vec![]));
    p!(lineal("Reshape", 21, vec![x(), Run(Tensor::desde_i64(&[2], &[LADO as i64, LADO as i64]).unwrap())], 1, vec![]));
    p!(lineal("Squeeze", 21, vec![Run(f(&[1, N])), esc_i(0)], 1, vec![]));
    p!(lineal("Unsqueeze", 21, vec![x(), esc_i(0)], 1, vec![]));
    p!(lineal("Transpose", 21, vec![cuad()], 1, vec![ais("perm", &[1, 0])]));
    p!(lineal("Slice", 21, vec![x(), esc_i(N as i64 - 1), esc_i(-(N as i64) - 1), esc_i(0), esc_i(-1)], 1, vec![]));
    p!(lineal("Gather", 21, vec![x(), Run(e(&[N], |i| (N - 1 - i) as i64))], 1, vec![]));
    p!(lineal("GatherElements", 21, vec![x(), Run(e(&[N], |i| (N - 1 - i) as i64))], 1, vec![]));
    p!(lineal("GatherND", 21, vec![x(), Run(e(&[N, 1], |i| (N - 1 - i) as i64))], 1, vec![]));
    p!(lineal("ScatterElements", 21, vec![x(), Run(e(&[N], |i| (N - 1 - i) as i64)), x()], 1, vec![]));
    p!(lineal("Scatter", 10, vec![x(), Run(e(&[N], |i| (N - 1 - i) as i64)), x()], 1, vec![]));
    p!(lineal("ScatterND", 21, vec![x(), Run(e(&[N, 1], |i| (N - 1 - i) as i64)), x()], 1, vec![]));
    p!(lineal("Split", 21, vec![x()], 2, vec![ai("num_outputs", 2)]));
    p!(lineal("Pad", 21, vec![uno_f(), Run(Tensor::desde_i64(&[2], &[0, N as i64 - 1]).unwrap())], 1, vec![]));
    p!(uno("Pad", "Pad reflect", 21, vec![cuad(), Run(Tensor::desde_i64(&[4], &[1, 1, 1, 1]).unwrap())], 1, vec![a_s("mode", "reflect")], TOPE / N as f64, LINEAL));
    p!(lineal("SpaceToDepth", 21, vec![Run(f(&[1, 16, 1024, 1024]))], 1, vec![ai("blocksize", 2)]));
    p!(lineal("DepthToSpace", 21, vec![Run(f(&[1, 64, 512, 512]))], 1, vec![ai("blocksize", 2)]));
    p!(lineal("OneHot", 21, vec![Run(e(&[1 << 14], |i| (i % 1024) as i64)), esc_i(1024), Run(Tensor::desde_f32(&[2], &[0.0, 1.0]).unwrap())], 1, vec![]));
    p!(lineal("Trilu", 21, vec![cuad()], 1, vec![]));
    p!(lineal("EyeLike", 21, vec![cuad()], 1, vec![]));
    p!(lineal("Range", 21, vec![Run(fv(&[], 0.0)), Run(fv(&[], N as f32)), Run(fv(&[], 1.0))], 1, vec![]));
    p!(uno("Range", "Range delta 1e-30", 21, vec![Run(fv(&[], 0.0)), Run(fv(&[], 1.0)), Run(fv(&[], 1e-30))], 1, vec![], 1.0, "tope por tensor antes de reservar"));
    p!(lineal("ConstantOfShape", 21, vec![esc_i(N as i64)], 1, vec![]));
    p!(lineal("ReverseSequence", 21, vec![cuad(), Run(e(&[LADO], |_| LADO as i64))], 1, vec![ai("batch_axis", 1), ai("time_axis", 0)]));
    p!(uno("Shape", "Shape", 21, vec![x()], 1, vec![], 1.0, "O(rango)"));
    p!(uno("Size", "Size", 21, vec![x()], 1, vec![], 1.0, "O(rango)"));
    p!(uno("Constant", "Constant", 21, vec![], 1, vec![at("value", &f(&[1 << 20]))], TOPE / (1 << 20) as f64, "max_elementos_tensor del cargador"));
    p!(uno("Resize", "Resize cúbica x4", 19, vec![Run(f(&[1, 1, 1024, 1024])), No, Run(Tensor::desde_f32(&[4], &[1.0, 1.0, 4.0, 4.0]).unwrap())], 1, vec![a_s("mode", "cubic")], TOPE / N as f64, LINEAL));
    p!(uno("Resize", "Resize antialias a 1x1", 19, vec![cuad().reshape4(), No, No, Run(Tensor::desde_i64(&[4], &[1, 1, 1, 1]).unwrap())], 1, vec![a_s("mode", "linear"), ai("antialias", 1)], TOPE / N as f64, "tope por tensor (lineal en la entrada)"));
    p!(uno("GridSample", "GridSample bicúbica", 16, vec![Run(f(&[1, 1, 1024, 1024])), Run(fv(&[1, LADO, LADO, 2], 0.3))], 1, vec![a_s("mode", "bicubic")], TOPE / N as f64, LINEAL));
    // Con multiplicadores: núcleo, n², pasos, eslabones.
    let k = 1500usize;
    for t in ["MaxPool", "AveragePool"] {
        p!(uno(t, &format!("{t} núcleo {k}"), 21, vec![Run(f(&[1, 1, 64, 64]))], 1, vec![ais("kernel_shape", &[k as i64; 2]), ais("pads", &[k as i64 - 1; 4])], 1.0, "plazo"));
    }
    let n_nms = 1usize << 14;
    let cajas = move || Run(Tensor::desde_f32(&[1, n_nms, 4], &(0..n_nms * 4).map(|i| if i % 4 < 2 { (i / 4) as f32 * 0.01 } else { (i / 4) as f32 * 0.01 + 0.5 }).collect::<Vec<_>>()).unwrap());
    p!(uno("NonMaxSuppression", "NMS 2^14 cajas", 21, vec![cajas(), Run(f(&[1, 1, n_nms])), esc_i(n_nms as i64), Run(fv(&[1], 0.99))], 1, vec![], 1.0, "plazo (R4-A), uno por candidata"));
    p!(uno("LRN", "LRN size 4095", 21, vec![Run(f(&[1, LADO, 64, 64]))], 1, vec![ai("size", 4095)], 1.0, "plazo, uno por canal"));
    let hid = 512usize;
    p!(uno("LSTM", "LSTM 64 pasos", 21, vec![Run(f(&[64, 1, hid])), Run(fv(&[1, 4 * hid, hid], 0.01)), Run(fv(&[1, 4 * hid, hid], 0.01))], 1, vec![ai("hidden_size", hid as i64)], 1.0, "plazo"));
    p!(uno("Einsum", "Einsum ij,jk->ik", 21, vec![cuad(), cuad()], 1, vec![a_s("equation", "ij,jk->ik")], 1.0, "plazo"));
    p!(uno("MatMul", "MatMul 4096^3", 21, vec![cuad(), cuad()], 1, vec![], 512.0, "MAC <= A^1.5"));
    p!(uno("Gemm", "Gemm 4096^3, B constante", 21, vec![cuad(), Cte(f(&[LADO, LADO]))], 1, vec![], 512.0, "MAC <= A^1.5"));
    p!(uno("Gemm", "Gemm 4096^3, B de ejecución", 21, vec![cuad(), cuad()], 1, vec![], 512.0, "MAC <= A^1.5"));
    p!(uno("Conv", "Conv 512x512 de ejecución", 21, vec![Run(f(&[1, 1, 64, 64])), Run(fv(&[1, 1, 512, 512], 0.001))], 1, vec![ais("pads", &[511; 4]), ais("kernel_shape", &[512, 512])], 1.0, "plazo (R2-B), uno por fila"));
    p!(uno("Conv", "Conv densa constante 63x63 (rápida)", 21, vec![Run(f(&[1, 16, 256, 256])), Cte(fv(&[16, 16, 63, 63], 0.001))], 1, vec![ais("pads", &[31; 4])], 1024.0, "MAC <= 2^26 x pesos del modelo"));
    // ConvGemm: ventana larga de un canal (h = 1); el peor: n = 2^26 lotes de 2^30 MAC
    let (lotes, kw, m) = (8usize, 1usize << 13, 1usize << 10);
    p!(uno("Conv", "Conv 1D ventana 8192 (ConvGemm)", 21, vec![Run(f(&[lotes, 1, 1, 1])), Run(fv(&[m, 1, 1, kw], 0.001))], 1, vec![ais("pads", &[0, kw as i64 - 1, 0, kw as i64 - 1]), ais("kernel_shape", &[1, kw as i64])], (1u64 << 56) as f64 / (lotes * kw * kw * m) as f64, "MAC <= 2^56 (2^26 lotes)"));
    p!(uno("ConvTranspose", "ConvTranspose 16x16, 64 canales", 21, vec![Run(f(&[1, 64, 256, 256])), Cte(fv(&[64, 64, 16, 16], 0.001))], 1, vec![ais("kernel_shape", &[16, 16])], 1.0, "plazo (R2-B) en la referencia"));
    // Sum con 1024 entradas iguales (max_aridad): 1024 recorridos de la salida en un solo nodo.
    let m_sum = 1usize << 16;
    p!(grafo("Sum", "Sum de 1024 entradas", 21, vec![nodo("Sum", &["x"; 1024], &["y"], vec![])], vec![("x", Run(f(&[m_sum])))], "y", TOPE / m_sum as f64, "max_aridad 1024 x tope por tensor"));
    p!(grafo("Max", "Max de 1024 entradas", 21, vec![nodo("Max", &["x"; 1024], &["y"], vec![])], vec![("x", Run(f(&[m_sum])))], "y", TOPE / m_sum as f64, "max_aridad 1024 x tope por tensor"));
    // Cadena elemental fundida: 2000 Mul/Add/Sigmoid por constantes en un solo nodo de la ruta rápida.
    let eslabones = 2000usize;
    let m_cad = 1usize << 20;
    p!({
        let mut nodos = Vec::new();
        let mut prev = "x".to_string();
        for i in 0..eslabones {
            let sal = format!("c{i}");
            nodos.push(match i % 3 {
                0 => nodo("Mul", &[&prev, "k"], &[&sal], vec![]),
                1 => nodo("Add", &[&prev, "k"], &[&sal], vec![]),
                _ => nodo("Sigmoid", &[&prev], &[&sal], vec![]),
            });
            prev = sal;
        }
        grafo("[cadena]", "cadena fundida de 2000 eslabones", 21, nodos, vec![("x", Run(f(&[m_cad]))), ("k", Cte(fv(&[1], 0.999)))], &prev, 100_000.0 / eslabones as f64 * TOPE / m_cad as f64, "max_nodos 10^5 x tope por tensor")
    });
    // MaxPool sobre NCHWc16 (sale de una Conv rápida): la referencia no lo entiende.
    let kp = 700usize;
    p!(grafo(
        "[maxpool c16]",
        "Conv rápida -> MaxPool núcleo 700 (NCHWc16)",
        21,
        vec![
            nodo("Conv", &["x", "w"], &["c"], vec![ais("pads", &[1; 4])]),
            nodo("MaxPool", &["c"], &["p"], vec![ais("kernel_shape", &[kp as i64; 2]), ais("pads", &[kp as i64 - 1; 4])]),
            nodo("Conv", &["p", "w"], &["y"], vec![ais("pads", &[1; 4])]),
        ],
        vec![("x", Run(f(&[1, 16, 64, 64]))), ("w", Cte(fv(&[16, 16, 3, 3], 0.01)))],
        "y",
        1.0,
        "núcleo atributo: sin cota",
    ));
    // Control
    let cuerpo = || onnx::proto::GraphProto {
        name: Some("cuerpo".into()),
        node: vec![nodo("Identity", &["c_in"], &["c_out"], vec![]), nodo("Add", &["v_in", "uno"], &["v_out"], vec![])],
        initializer: vec![proto_de("uno", &fv(&[1], 1.0))],
        input: vec![info("i", Some(&Tensor::desde_i64(&[], &[0]).unwrap())), info("c_in", Some(&Tensor::desde_i64(&[], &[1]).unwrap())), info("v_in", Some(&fv(&[1], 0.0)))],
        output: vec![info("c_out", None), info("v_out", None)],
        ..Default::default()
    };
    p!(grafo("Loop", "Loop de 2^22 vueltas", 21, vec![nodo("Loop", &["m", "", "v"], &["y"], vec![ag("body", cuerpo())])], vec![("m", Run(Tensor::desde_i64(&[], &[1 << 22]).unwrap())), ("v", Run(fv(&[1], 0.0)))], "y", 1.0, "plazo (R2-B), uno por vuelta"));
    let rama = |op: &str| onnx::proto::GraphProto { name: Some(op.into()), node: vec![nodo(op, &["xr"], &["r"], vec![])], output: vec![info("r", None)], ..Default::default() };
    p!(grafo("If", "If con Relu sobre 2^24", 21, vec![nodo("If", &["c"], &["y"], vec![ag("then_branch", rama("Relu")), ag("else_branch", rama("Neg"))])], vec![("c", Run(Tensor::desde_i64(&[], &[1]).unwrap())), ("xr", x())], "y", TOPE / N as f64, LINEAL));
    v
}

trait A4 {
    fn reshape4(self) -> Ent;
}
impl A4 for Ent {
    fn reshape4(self) -> Ent {
        match self {
            Ent::Run(t) => {
                let n = t.forma()[0];
                Ent::Run(t.con_forma(&[1, 1, n, n]).unwrap())
            }
            o => o,
        }
    }
}
