//! Operaciones tipadas del IR, con sus atributos ya validados.
//!
//! Los atributos que cambian de forma entre versiones del opset (por ejemplo `axes` de `ReduceMean`, que desde el
//! opset 18 es una entrada) se guardan tal como llegan, como `Option`; la semántica de cada versión la aplica la
//! implementación registrada para ese opset.

use nucleo::{ErrorMotor, Resultado, Tensor};
use onnx::{AttributeProto, NodeProto, tensor_a_nucleo, tipo_atributo as ta};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoPad {
    NoUsado,
    Valido,
    MismoSuperior,
    MismoInferior,
}

impl AutoPad {
    /// Relleno `[arriba, izquierda, abajo, derecha]` que fija `auto_pad` cuando NO depende del tamaño de la entrada
    /// (especificación ONNX): `VALID` es cero y `SAME_*` con stride 1 es `dilación*(k-1)` por eje (`SAME_UPPER` deja el
    /// sobrante abajo/derecha, `SAME_LOWER` arriba/izquierda). Con `SAME_*` y stride > 1 el total depende de la paridad del
    /// tamaño de entrada y devuelve `None`; `NoUsado` también (el relleno viene de `pads`).
    pub fn pads_estaticos(self, k: [usize; 2], s: [usize; 2], d: [usize; 2]) -> Option<[usize; 4]> {
        match self {
            AutoPad::NoUsado => None,
            AutoPad::Valido => Some([0; 4]),
            AutoPad::MismoSuperior | AutoPad::MismoInferior => {
                if s != [1, 1] || k.contains(&0) || d.contains(&0) {
                    return None;
                }
                let total = [d[0].checked_mul(k[0] - 1)?, d[1].checked_mul(k[1] - 1)?];
                let ini = [total[0] / 2, total[1] / 2];
                let fin = [total[0] - ini[0], total[1] - ini[1]];
                Some(if self == AutoPad::MismoSuperior { [ini[0], ini[1], fin[0], fin[1]] } else { [fin[0], fin[1], ini[0], ini[1]] })
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AtribConv {
    pub auto_pad: AutoPad,
    pub dilaciones: Option<Vec<usize>>,
    pub grupo: usize,
    pub kernel: Option<Vec<usize>>,
    pub pads: Option<Vec<usize>>,
    pub strides: Option<Vec<usize>>,
    /// Solo ConvTranspose.
    pub output_padding: Option<Vec<usize>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AtribPool {
    pub auto_pad: AutoPad,
    pub ceil_mode: bool,
    pub count_include_pad: bool,
    pub dilaciones: Option<Vec<usize>>,
    pub kernel: Vec<usize>,
    pub pads: Option<Vec<usize>>,
    pub strides: Option<Vec<usize>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModoResize {
    Nearest,
    Linear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoordResize {
    HalfPixel,
    PytorchHalfPixel,
    AlignCorners,
    Asymmetric,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModoNearest {
    RoundPreferFloor,
    RoundPreferCeil,
    Floor,
    Ceil,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AtribResize {
    pub modo: ModoResize,
    pub coord: CoordResize,
    pub nearest: ModoNearest,
    pub excluir_fuera: bool,
    pub extrapolacion: f32,
}

/// Valor de un atributo ONNX sin interpretar (para las operaciones «generales», que lo leen por nombre).
#[derive(Debug, Clone)]
pub enum Atrib {
    Int(i64),
    Real(f32),
    Cadena(String),
    Enteros(Vec<i64>),
    Reales(Vec<f32>),
    Cadenas(Vec<String>),
    Tensor(Tensor),
    /// Subgrafo (If, Loop, Scan).
    Grafo(Box<onnx::GraphProto>),
}

/// Operación identificada por su nombre y con todos sus atributos tal como llegaron.
#[derive(Debug, Clone)]
pub struct OpGeneral {
    pub tipo: &'static str,
    pub atribs: Vec<(String, Atrib)>,
}

impl OpGeneral {
    fn buscar(&self, n: &str) -> Option<&Atrib> {
        self.atribs.iter().find(|(k, _)| k == n).map(|(_, v)| v)
    }
    pub fn entero(&self, n: &str) -> Option<i64> {
        match self.buscar(n)? {
            Atrib::Int(v) => Some(*v),
            _ => None,
        }
    }
    pub fn real(&self, n: &str) -> Option<f32> {
        match self.buscar(n)? {
            Atrib::Real(v) => Some(*v),
            _ => None,
        }
    }
    pub fn cadena(&self, n: &str) -> Option<&str> {
        match self.buscar(n)? {
            Atrib::Cadena(v) => Some(v),
            _ => None,
        }
    }
    pub fn cadenas(&self, n: &str) -> Option<&[String]> {
        match self.buscar(n)? {
            Atrib::Cadenas(v) => Some(v),
            _ => None,
        }
    }
    pub fn enteros(&self, n: &str) -> Option<&[i64]> {
        match self.buscar(n)? {
            Atrib::Enteros(v) => Some(v),
            _ => None,
        }
    }
    pub fn reales(&self, n: &str) -> Option<&[f32]> {
        match self.buscar(n)? {
            Atrib::Reales(v) => Some(v),
            _ => None,
        }
    }
    pub fn tensor(&self, n: &str) -> Option<&Tensor> {
        match self.buscar(n)? {
            Atrib::Tensor(v) => Some(v),
            _ => None,
        }
    }
    pub fn grafo(&self, n: &str) -> Option<&onnx::GraphProto> {
        match self.buscar(n)? {
            Atrib::Grafo(v) => Some(v),
            _ => None,
        }
    }
}

/// Operaciones que el IR acepta sin variante propia (se leen por nombre de atributo en `ops_ref`).
pub const GENERALES: &[&str] = &[
    "Cast", "Expand", "Where", "Range", "LayerNormalization", "Tile", "Equal", "Split", "ReduceMin", "ReduceMax", "ReduceSum",
    "ReduceProd", "ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp", "ReduceSumSquare", "Less", "Floor", "Ceil",
    "Round", "Not", "And", "Or", "Xor", "Loop", "If", "Scan", "ArgMax", "ArgMin", "GatherND", "GatherElements", "TopK",
    "GridSample", "Mod", "ConstantOfShape", "Pad", "Einsum", "Max", "Min", "Sum", "Mean", "Clip", "Log", "Exp", "BitwiseNot",
    "BitwiseAnd", "BitwiseOr", "BitwiseXor", "CumSum", "CumProd", "GreaterOrEqual", "LessOrEqual", "Greater", "OneHot", "Tanh",
    "ScatterElements", "ScatterND", "Scatter", "Gemm", "DequantizeLinear", "QuantizeLinear", "DynamicQuantizeLinear",
    "MatMulInteger", "NonMaxSuppression", "PRelu", "Neg", "Abs", "Reciprocal", "Sign", "LeakyRelu", "Elu", "Selu",
    "Softplus", "Softsign", "Sin", "Cos", "Tan", "Asin", "Acos", "Atan", "Sinh", "Cosh", "Asinh", "Acosh", "Atanh",
    "Gelu", "Mish", "IsNaN", "IsInf", "Flatten", "LogSoftmax", "Hardmax", "Dropout", "NonZero", "Size", "Trilu",
    "DepthToSpace", "SpaceToDepth", "InstanceNormalization", "GroupNormalization", "LRN", "Celu", "ThresholdedRelu",
    "Shrink", "Compress", "ReverseSequence", "Det", "EyeLike", "Constant", "ConstantOfShape", "Upsample", "Softmax",
    "MeanVarianceNormalization", "LpNormalization", "GlobalMaxPool", "GlobalLpPool", "LpPool", "CastLike", "Swish",
    "Identity", "Reshape", "Squeeze", "Unsqueeze", "RandomNormal", "RandomUniform", "OptionalHasElement",
    "RoiAlign", "ConvInteger", "ReduceMean", "Sub", "Add", "Mul", "Div", "Pow", "Concat", "Gather", "Transpose", "Slice",
    "Resize", "MatMul", "Sqrt", "Erf", "Sigmoid", "Relu", "HardSigmoid", "HardSwish", "Shape", "BatchNormalization",
    "AveragePool", "MaxPool", "Conv", "ConvTranspose", "GlobalAveragePool", "Unique", "Col2Im", "LpNormalization",
    "LSTM", "Bernoulli", "Multinomial", "Pad", "AffineGrid", "GlobalLpPool", "MaxRoiPool", "NegativeLogLikelihoodLoss",
    "SoftmaxCrossEntropyLoss", "BitShift", "Hardswish", "Einsum", "StringNormalizer", "Optional", "Sequence",
    "ImageDecoder", "CenterCropPad", "Bitwise", "RMSNormalization", "RotaryEmbedding", "Attention", "TfIdfVectorizer",
];

#[derive(Debug, Clone)]
pub enum Op {
    /// Operación sin variante propia: nombre + atributos crudos.
    General(OpGeneral),
    Conv(AtribConv),
    ConvTranspose(AtribConv),
    MaxPool(AtribPool),
    AveragePool(AtribPool),
    GlobalAveragePool,
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Relu,
    Sigmoid,
    HardSigmoid { alfa: f32, beta: f32 },
    HardSwish,
    Erf,
    Sqrt,
    Softmax { eje: Option<i64> },
    ReduceMean { ejes: Option<Vec<i64>>, mantener_dims: bool, noop_si_vacio: bool },
    Concat { eje: i64 },
    Resize(AtribResize),
    BatchNormalization { epsilon: f32 },
    MatMul,
    Reshape { permitir_cero: bool },
    Transpose { perm: Option<Vec<i64>> },
    Squeeze { ejes: Option<Vec<i64>> },
    Unsqueeze { ejes: Option<Vec<i64>> },
    /// Forma de atributos (opset < 10): `starts`, `ends` y `axes` como atributos.
    Slice { inicios: Option<Vec<i64>>, fines: Option<Vec<i64>>, ejes: Option<Vec<i64>> },
    Shape { inicio: Option<i64>, fin: Option<i64> },
    Gather { eje: i64 },
    Constant(Tensor),
    Identity,
}

impl Op {
    /// Nombre ONNX de la operación.
    pub fn tipo(&self) -> &'static str {
        match self {
            Op::General(g) => g.tipo,
            Op::Conv(_) => "Conv",
            Op::ConvTranspose(_) => "ConvTranspose",
            Op::MaxPool(_) => "MaxPool",
            Op::AveragePool(_) => "AveragePool",
            Op::GlobalAveragePool => "GlobalAveragePool",
            Op::Add => "Add",
            Op::Sub => "Sub",
            Op::Mul => "Mul",
            Op::Div => "Div",
            Op::Pow => "Pow",
            Op::Relu => "Relu",
            Op::Sigmoid => "Sigmoid",
            Op::HardSigmoid { .. } => "HardSigmoid",
            Op::HardSwish => "HardSwish",
            Op::Erf => "Erf",
            Op::Sqrt => "Sqrt",
            Op::Softmax { .. } => "Softmax",
            Op::ReduceMean { .. } => "ReduceMean",
            Op::Concat { .. } => "Concat",
            Op::Resize(_) => "Resize",
            Op::BatchNormalization { .. } => "BatchNormalization",
            Op::MatMul => "MatMul",
            Op::Reshape { .. } => "Reshape",
            Op::Transpose { .. } => "Transpose",
            Op::Squeeze { .. } => "Squeeze",
            Op::Unsqueeze { .. } => "Unsqueeze",
            Op::Slice { .. } => "Slice",
            Op::Shape { .. } => "Shape",
            Op::Gather { .. } => "Gather",
            Op::Constant(_) => "Constant",
            Op::Identity => "Identity",
        }
    }

    /// Convierte un nodo ONNX en una operación tipada. Rechaza atributos desconocidos o mal formados.
    pub fn analizar(dominio: &str, nodo: &NodeProto) -> Resultado<Op> {
        if !dominio.is_empty() && dominio != "ai.onnx" {
            return Err(ErrorMotor::NoSoportado(format!("dominio '{dominio}' (nodo '{}')", nodo.name())));
        }
        let tipo = nodo.op_type();
        let mut a = Atribs::nuevo(nodo);
        let op = match tipo {
            "Conv" | "ConvTranspose" => {
                let auto_pad = a.auto_pad()?;
                let at = AtribConv {
                    auto_pad,
                    dilaciones: a.usizes("dilations")?,
                    grupo: a.entero_opt("group")?.map(|g| positivo(g, "group")).transpose()?.unwrap_or(1),
                    kernel: a.usizes("kernel_shape")?,
                    pads: a.usizes("pads")?,
                    strides: a.usizes("strides")?,
                    output_padding: if tipo == "ConvTranspose" { a.usizes("output_padding")? } else { None },
                };
                if at.grupo == 0 {
                    return Err(a.error("group debe ser positivo"));
                }
                if tipo == "Conv" { Op::Conv(at) } else { Op::ConvTranspose(at) }
            }
            "MaxPool" | "AveragePool" => {
                let auto_pad = a.auto_pad()?;
                let kernel = a.usizes("kernel_shape")?.ok_or_else(|| a.error("falta kernel_shape"))?;
                let at = AtribPool {
                    auto_pad,
                    ceil_mode: a.entero_opt("ceil_mode")?.unwrap_or(0) != 0,
                    count_include_pad: if tipo == "AveragePool" { a.entero_opt("count_include_pad")?.unwrap_or(0) != 0 } else { false },
                    dilaciones: a.usizes("dilations")?,
                    kernel,
                    pads: a.usizes("pads")?,
                    strides: a.usizes("strides")?,
                };
                if tipo == "MaxPool" {
                    if a.entero_opt("storage_order")?.unwrap_or(0) != 0 {
                        return Err(ErrorMotor::NoSoportado("MaxPool con storage_order != 0".into()));
                    }
                    Op::MaxPool(at)
                } else {
                    Op::AveragePool(at)
                }
            }
            "GlobalAveragePool" => Op::GlobalAveragePool,
            "Add" => Op::Add,
            "Sub" => Op::Sub,
            "Mul" => Op::Mul,
            "Div" => Op::Div,
            "Pow" => Op::Pow,
            "Relu" => Op::Relu,
            "Sigmoid" => Op::Sigmoid,
            "HardSigmoid" => Op::HardSigmoid {
                alfa: a.real_opt("alpha")?.unwrap_or(0.2),
                beta: a.real_opt("beta")?.unwrap_or(0.5),
            },
            "HardSwish" => Op::HardSwish,
            "Erf" => Op::Erf,
            "Sqrt" => Op::Sqrt,
            "Softmax" => Op::Softmax { eje: a.entero_opt("axis")? },
            "ReduceMean" => Op::ReduceMean {
                ejes: a.enteros("axes")?,
                mantener_dims: a.entero_opt("keepdims")?.unwrap_or(1) != 0,
                noop_si_vacio: a.entero_opt("noop_with_empty_axes")?.unwrap_or(0) != 0,
            },
            "Concat" => Op::Concat { eje: a.entero_opt("axis")?.ok_or_else(|| a.error("falta axis"))? },
            "Resize" => Op::Resize(a.resize()?),
            "BatchNormalization" => {
                if a.entero_opt("training_mode")?.unwrap_or(0) != 0 {
                    return Err(ErrorMotor::NoSoportado("BatchNormalization en modo de entrenamiento".into()));
                }
                a.ignorar("momentum");
                a.ignorar("spatial");
                Op::BatchNormalization { epsilon: a.real_opt("epsilon")?.unwrap_or(1e-5) }
            }
            "MatMul" => Op::MatMul,
            "Reshape" => Op::Reshape { permitir_cero: a.entero_opt("allowzero")?.unwrap_or(0) != 0 },
            "Transpose" => Op::Transpose { perm: a.enteros("perm")? },
            "Squeeze" => Op::Squeeze { ejes: a.enteros("axes")? },
            "Unsqueeze" => Op::Unsqueeze { ejes: a.enteros("axes")? },
            "Slice" => Op::Slice { inicios: a.enteros("starts")?, fines: a.enteros("ends")?, ejes: a.enteros("axes")? },
            "Shape" => Op::Shape { inicio: a.entero_opt("start")?, fin: a.entero_opt("end")? },
            "Gather" => Op::Gather { eje: a.entero_opt("axis")?.unwrap_or(0) },
            "Constant" => {
                let t = if let Some(t) = a.tensor("value")? {
                    t
                } else if let Some(v) = a.real_opt("value_float")? {
                    Tensor::desde_f32(&[], &[v])?
                } else if let Some(v) = a.entero_opt("value_int")? {
                    Tensor::desde_i64(&[], &[v])?
                } else if let Some(v) = a.enteros("value_ints")? {
                    Tensor::desde_i64(&[v.len()], &v)?
                } else if let Some(at) = a.buscar("value_floats") {
                    Tensor::desde_f32(&[at.floats.len()], &at.floats)?
                } else {
                    return Err(ErrorMotor::NoSoportado("Constant sin value, value_float/int(s) (sparse_value o cadenas no soportados)".into()));
                };
                Op::Constant(t)
            }
            "Identity" => Op::Identity,
            otro => match GENERALES.iter().find(|g| **g == otro) {
                Some(&tipo) => {
                    let mut atribs = Vec::new();
                    for at in &nodo.attribute {
                        let v = match at.r#type() as i32 {
                            ta::INT => Atrib::Int(at.i()),
                            ta::FLOAT => Atrib::Real(at.f()),
                            ta::STRING => Atrib::Cadena(String::from_utf8_lossy(at.s()).into_owned()),
                            ta::INTS => Atrib::Enteros(at.ints.clone()),
                            ta::FLOATS => Atrib::Reales(at.floats.clone()),
                            ta::STRINGS => Atrib::Cadenas(at.strings.iter().map(|s| String::from_utf8_lossy(s).into_owned()).collect()),
                            ta::TENSOR => match &at.t {
                                Some(t) => Atrib::Tensor(tensor_a_nucleo(t)?),
                                None => return Err(a.error("atributo tensor vacío")),
                            },
                            ta::GRAPH => match &at.g {
                                Some(g) => Atrib::Grafo(Box::new(g.clone())),
                                None => return Err(a.error("atributo grafo vacío")),
                            },
                            otro => return Err(ErrorMotor::NoSoportado(format!("atributo '{}' de tipo {otro} en {tipo}", at.name()))),
                        };
                        a.ignorar(at.name());
                        atribs.push((at.name().to_string(), v));
                    }
                    Op::General(OpGeneral { tipo, atribs })
                }
                None => {
                    return Err(ErrorMotor::NoSoportado(format!("operación '{otro}' (nodo '{}')", nodo.name())));
                }
            },
        };
        a.verificar_todo_usado()?;
        Ok(op)
    }
}

fn positivo(v: i64, nombre: &str) -> Resultado<usize> {
    usize::try_from(v).map_err(|_| ErrorMotor::Grafo(format!("atributo '{nombre}' negativo: {v}")))
}

/// Acceso a los atributos de un nodo con registro de los usados, para rechazar los desconocidos.
struct Atribs<'a> {
    nodo: &'a NodeProto,
    usados: Vec<String>,
}

impl<'a> Atribs<'a> {
    fn nuevo(nodo: &'a NodeProto) -> Self {
        Atribs { nodo, usados: Vec::new() }
    }

    fn error(&self, m: &str) -> ErrorMotor {
        ErrorMotor::Grafo(format!("{} '{}': {m}", self.nodo.op_type(), self.nodo.name()))
    }

    fn buscar(&mut self, nombre: &str) -> Option<&'a AttributeProto> {
        self.usados.push(nombre.to_string());
        self.nodo.attribute.iter().find(|a| a.name() == nombre)
    }

    fn ignorar(&mut self, nombre: &str) {
        self.usados.push(nombre.to_string());
    }

    fn verificar_todo_usado(&self) -> Resultado<()> {
        for at in &self.nodo.attribute {
            if !self.usados.iter().any(|u| u == at.name()) {
                return Err(ErrorMotor::NoSoportado(format!(
                    "atributo '{}' de {} '{}'",
                    at.name(),
                    self.nodo.op_type(),
                    self.nodo.name()
                )));
            }
        }
        Ok(())
    }

    fn entero_opt(&mut self, n: &str) -> Resultado<Option<i64>> {
        match self.buscar(n) {
            None => Ok(None),
            Some(at) if at.r#type() as i32 == ta::INT || at.r#type.is_none() => Ok(Some(at.i())),
            Some(_) => Err(self.error(&format!("el atributo '{n}' no es entero"))),
        }
    }

    fn real_opt(&mut self, n: &str) -> Resultado<Option<f32>> {
        match self.buscar(n) {
            None => Ok(None),
            Some(at) if at.r#type() as i32 == ta::FLOAT || at.r#type.is_none() => Ok(Some(at.f())),
            Some(_) => Err(self.error(&format!("el atributo '{n}' no es real"))),
        }
    }

    fn cadena_opt(&mut self, n: &str) -> Resultado<Option<String>> {
        match self.buscar(n) {
            None => Ok(None),
            Some(at) if at.r#type() as i32 == ta::STRING || at.r#type.is_none() => {
                String::from_utf8(at.s().to_vec()).map(Some).map_err(|_| self.error(&format!("'{n}' no es UTF-8")))
            }
            Some(_) => Err(self.error(&format!("el atributo '{n}' no es cadena"))),
        }
    }

    fn enteros(&mut self, n: &str) -> Resultado<Option<Vec<i64>>> {
        match self.buscar(n) {
            None => Ok(None),
            Some(at) if at.r#type() as i32 == ta::INTS || at.r#type.is_none() => Ok(Some(at.ints.clone())),
            Some(_) => Err(self.error(&format!("el atributo '{n}' no es lista de enteros"))),
        }
    }

    fn usizes(&mut self, n: &str) -> Resultado<Option<Vec<usize>>> {
        match self.enteros(n)? {
            None => Ok(None),
            Some(v) => {
                let r: Result<Vec<usize>, _> = v.iter().map(|&x| positivo(x, n)).collect();
                if let Ok(ref lista) = r
                    && (lista.len() > 8)
                {
                    return Err(self.error(&format!("'{n}' con demasiados elementos")));
                }
                r.map(Some)
            }
        }
    }

    fn tensor(&mut self, n: &str) -> Resultado<Option<Tensor>> {
        match self.buscar(n) {
            None => Ok(None),
            Some(at) => match &at.t {
                Some(t) => tensor_a_nucleo(t).map(Some),
                None => Err(self.error(&format!("el atributo '{n}' no es tensor"))),
            },
        }
    }

    fn auto_pad(&mut self) -> Resultado<AutoPad> {
        Ok(match self.cadena_opt("auto_pad")?.as_deref() {
            None | Some("NOTSET") | Some("") => AutoPad::NoUsado,
            Some("VALID") => AutoPad::Valido,
            Some("SAME_UPPER") => AutoPad::MismoSuperior,
            Some("SAME_LOWER") => AutoPad::MismoInferior,
            Some(o) => return Err(self.error(&format!("auto_pad desconocido '{o}'"))),
        })
    }

    fn resize(&mut self) -> Resultado<AtribResize> {
        let modo = match self.cadena_opt("mode")?.as_deref() {
            None | Some("nearest") => ModoResize::Nearest,
            Some("linear") => ModoResize::Linear,
            Some(o) => return Err(ErrorMotor::NoSoportado(format!("Resize con mode '{o}'"))),
        };
        let coord = match self.cadena_opt("coordinate_transformation_mode")?.as_deref() {
            None | Some("half_pixel") => CoordResize::HalfPixel,
            Some("pytorch_half_pixel") => CoordResize::PytorchHalfPixel,
            Some("align_corners") => CoordResize::AlignCorners,
            Some("asymmetric") => CoordResize::Asymmetric,
            Some(o) => return Err(ErrorMotor::NoSoportado(format!("Resize con coordinate_transformation_mode '{o}'"))),
        };
        let nearest = match self.cadena_opt("nearest_mode")?.as_deref() {
            None | Some("round_prefer_floor") => ModoNearest::RoundPreferFloor,
            Some("round_prefer_ceil") => ModoNearest::RoundPreferCeil,
            Some("floor") => ModoNearest::Floor,
            Some("ceil") => ModoNearest::Ceil,
            Some(o) => return Err(self.error(&format!("nearest_mode desconocido '{o}'"))),
        };
        let excluir_fuera = self.entero_opt("exclude_outside")?.unwrap_or(0) != 0;
        let extrapolacion = self.real_opt("extrapolation_value")?.unwrap_or(0.0);
        self.ignorar("cubic_coeff_a");
        if self.entero_opt("antialias")?.unwrap_or(0) != 0 {
            return Err(ErrorMotor::NoSoportado("Resize con antialias".into()));
        }
        Ok(AtribResize { modo, coord, nearest, excluir_fuera, extrapolacion })
    }
}
