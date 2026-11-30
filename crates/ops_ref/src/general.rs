//! Marco de las operaciones «generales» (las que el IR guarda con nombre y atributos crudos, `Op::General`) y las
//! elementales nuevas: Cast, unarias, comparaciones, lógicas, Max/Min/Sum/Mean, Where, Clip, PRelu, Mod.
//!
//! Solo hay dos familias de almacenamiento: reales (f32) y enteros (i64, también para bool). Los reales de otros
//! anchos (f16, f64) se estrechan o ensanchan al cargar el modelo.

use ir::{Dim, InfoTensor, Nodo, Op, OpGeneral};
use nucleo::{DType, Resultado, Tensor};

use crate::registro::{Operacion, Registro};
use crate::util::*;

/// Lo que una operación general necesita al ejecutarse.
pub(crate) struct Ctx<'a> {
    pub g: &'a OpGeneral,
    pub opset: i64,
    pub n_salidas: usize,
}

pub(crate) type Ej = fn(&Ctx, &[Option<&Tensor>]) -> Resultado<Vec<Tensor>>;

/// Tipo de una salida cuando la forma no se conoce.
#[derive(Clone, Copy)]
pub(crate) enum Sd {
    Ent0,
    Real,
    Entero,
}

/// Cómo se infieren dtype y forma de las salidas.
#[derive(Clone, Copy)]
pub(crate) enum Inf {
    /// Misma forma y tipo que la entrada 0.
    Igual,
    /// Misma forma que la entrada 0, tipo entero (booleano).
    IgualBool,
    /// Transmisión de todas las entradas; tipo de la entrada 0.
    Bcast,
    /// Transmisión de todas las entradas; tipo entero (booleano).
    BcastBool,
    /// Where: transmisión de las tres; tipo de la entrada 1.
    Donde,
    /// Cast: forma de la entrada 0, tipo del atributo `to`.
    Cast,
    /// Forma desconocida; un tipo por salida.
    Desc(&'static [Sd]),
    /// Forma desconocida; tipo de la entrada i (OneHot).
    DescDe(usize),
    /// Forma desconocida; tipo del atributo `value` (ConstantOfShape: f32 si falta).
    DescValor,
}

pub(crate) struct General {
    pub nombre: &'static str,
    pub ej: Ej,
    pub inf: Inf,
    pub g: OpGeneral,
    pub opset: i64,
    pub n_salidas: usize,
}

pub(crate) fn construir(nombre: &'static str, ej: Ej, inf: Inf, n: &Nodo) -> Resultado<Box<dyn Operacion>> {
    let origen = match &n.op {
        Op::General(g) => Some(g.clone()),
        // Pow tiene variante propia en el IR (la usa el compilador rápido), pero se ejecuta aquí.
        Op::Pow => Some(OpGeneral { tipo: "Pow", atribs: Vec::new() }),
        _ => None,
    };
    match origen {
        Some(mut g) => {
            if std::mem::size_of::<f32>() == 8 {
                // Oráculo de doble precisión: los tensores de atributo (valor de ConstantOfShape...) se ensanchan.
                for (_, a) in g.atribs.iter_mut() {
                    if let ir::Atrib::Tensor(t) = a {
                        *t = t.a_f64()?;
                    }
                }
            }
            Ok(Box::new(General { nombre, ej, inf, g, opset: n.opset, n_salidas: n.salidas.len() }))
        }
        None => Err(grafo(format!("{nombre} mal formada"))),
    }
}

macro_rules! reg {
    ($r:expr, $nombre:expr, $desde:expr, $ej:expr, $inf:expr) => {
        $r.registrar("", $nombre, $desde, |n: &Nodo| crate::general::construir($nombre, $ej, $inf, n))
    };
}
pub(crate) use reg;

pub(crate) fn dtype_de_onnx(codigo: i64) -> Resultado<DType> {
    let d = DType::desde_onnx(codigo as i32).ok_or_else(|| grafo(format!("tipo de dato ONNX {codigo} sin soporte")))?;
    // Los reales son f32 en la referencia y f64 en el oráculo (el texto `DType::F32` se reescribe al generarlo).
    Ok(if d == DType::desde_onnx(1).unwrap_or(d) { DType::F32 } else { d })
}

impl Operacion for General {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        let nombre = self.nombre;
        let sd = |s: &Sd| match s {
            Sd::Ent0 => e.first().copied().flatten().map(|i| i.dtype).unwrap_or(DType::F32),
            Sd::Real => DType::F32,
            Sd::Entero => DType::I64,
        };
        let bcast = |idx: &[usize]| -> Option<Vec<Dim>> {
            let mut acc: Option<Vec<Dim>> = None;
            for &i in idx {
                let f = e.get(i).copied().flatten()?.forma.clone()?;
                acc = Some(match acc {
                    None => f,
                    Some(a) => dims_broadcast(&a, &f),
                });
            }
            acc
        };
        let todas: Vec<usize> = (0..e.len()).filter(|&i| e[i].is_some()).collect();
        Ok(match self.inf {
            Inf::Igual => {
                let x = info(e, 0, nombre)?;
                vec![InfoTensor { dtype: x.dtype, forma: x.forma.clone(), valor: None, constante: None }]
            }
            Inf::IgualBool => {
                let x = info(e, 0, nombre)?;
                vec![InfoTensor { dtype: DType::I64, forma: x.forma.clone(), valor: None, constante: None }]
            }
            Inf::Bcast => {
                let x = info(e, 0, nombre)?;
                vec![InfoTensor { dtype: x.dtype, forma: bcast(&todas), valor: None, constante: None }]
            }
            Inf::BcastBool => vec![InfoTensor { dtype: DType::I64, forma: bcast(&todas), valor: None, constante: None }],
            Inf::Donde => {
                let x = info(e, 1, nombre)?;
                vec![InfoTensor { dtype: x.dtype, forma: bcast(&[0, 1, 2]), valor: None, constante: None }]
            }
            Inf::Cast => {
                let x = info(e, 0, nombre)?;
                let dt = dtype_de_onnx(self.g.entero("to").ok_or_else(|| grafo("Cast sin atributo 'to'"))?)?;
                // Un vector de forma entero que se convierte a entero sigue siendo el mismo vector de forma.
                let valor = if dt == DType::I64 && x.dtype == DType::I64 { x.valor.clone() } else { None };
                vec![InfoTensor { dtype: dt, forma: x.forma.clone(), valor, constante: None }]
            }
            Inf::DescDe(i) => vec![InfoTensor::desconocido(info(e, i, nombre)?.dtype)],
            Inf::DescValor => {
                vec![InfoTensor::desconocido(self.g.tensor("value").map(|t| t.dtype()).unwrap_or(DType::F32))]
            }
            Inf::Desc(tipos) => {
                let n = self.n_salidas.max(tipos.len()).max(1);
                (0..n).map(|k| InfoTensor::desconocido(sd(tipos.get(k).unwrap_or(&tipos[tipos.len() - 1])))).collect()
            }
        })
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        (self.ej)(&Ctx { g: &self.g, opset: self.opset, n_salidas: self.n_salidas }, e)
    }
}

pub(crate) fn registrar(r: &mut Registro) {
    reg!(r, "Cast", 6, cast, Inf::Cast);
    reg!(r, "Floor", 6, |_c, e| un_r(e, "Floor", |x| x.floor()), Inf::Igual);
    reg!(r, "Ceil", 6, |_c, e| un_r(e, "Ceil", |x| x.ceil()), Inf::Igual);
    reg!(r, "Round", 11, |_c, e| un_r(e, "Round", redondeo_par), Inf::Igual);
    reg!(r, "Log", 6, |_c, e| un_r(e, "Log", |x| ((x as f64).ln()) as f32), Inf::Igual);
    reg!(r, "Exp", 6, |_c, e| un_r(e, "Exp", |x| ((x as f64).exp()) as f32), Inf::Igual);
    reg!(r, "Tanh", 6, |_c, e| un_r(e, "Tanh", |x| ((x as f64).tanh()) as f32), Inf::Igual);
    reg!(r, "Sin", 7, |_c, e| un_r(e, "Sin", |x| ((x as f64).sin()) as f32), Inf::Igual);
    reg!(r, "Cos", 7, |_c, e| un_r(e, "Cos", |x| ((x as f64).cos()) as f32), Inf::Igual);
    reg!(r, "Tan", 7, |_c, e| un_r(e, "Tan", |x| ((x as f64).tan()) as f32), Inf::Igual);
    reg!(r, "Asin", 7, |_c, e| un_r(e, "Asin", |x| ((x as f64).asin()) as f32), Inf::Igual);
    reg!(r, "Acos", 7, |_c, e| un_r(e, "Acos", |x| ((x as f64).acos()) as f32), Inf::Igual);
    reg!(r, "Atan", 7, |_c, e| un_r(e, "Atan", |x| ((x as f64).atan()) as f32), Inf::Igual);
    reg!(r, "Sinh", 9, |_c, e| un_r(e, "Sinh", |x| ((x as f64).sinh()) as f32), Inf::Igual);
    reg!(r, "Cosh", 9, |_c, e| un_r(e, "Cosh", |x| ((x as f64).cosh()) as f32), Inf::Igual);
    reg!(r, "Asinh", 9, |_c, e| un_r(e, "Asinh", |x| ((x as f64).asinh()) as f32), Inf::Igual);
    reg!(r, "Acosh", 9, |_c, e| un_r(e, "Acosh", |x| ((x as f64).acosh()) as f32), Inf::Igual);
    reg!(r, "Atanh", 9, |_c, e| un_r(e, "Atanh", |x| ((x as f64).atanh()) as f32), Inf::Igual);
    reg!(r, "Reciprocal", 6, |_c, e| un_r(e, "Reciprocal", |x| 1.0 / x), Inf::Igual);
    reg!(r, "Softplus", 1, |_c, e| un_r(e, "Softplus", |x| (1.0 + (x as f64).exp()).ln() as f32), Inf::Igual);
    reg!(r, "Softsign", 1, |_c, e| un_r(e, "Softsign", |x| x / (1.0 + x.abs())), Inf::Igual);
    reg!(r, "Mish", 18, |_c, e| un_r(e, "Mish", |x| x * ((1.0 + (x as f64).exp()).ln().tanh() as f32)), Inf::Igual);
    reg!(r, "Neg", 6, |_c, e| un_re(e, "Neg", |x| -x, |x| x.wrapping_neg()), Inf::Igual);
    reg!(r, "Abs", 6, |_c, e| un_re(e, "Abs", |x| x.abs(), |x| x.wrapping_abs()), Inf::Igual);
    reg!(r, "Sign", 9, |_c, e| un_re(e, "Sign", signo_r, |x| x.signum()), Inf::Igual);
    reg!(r, "Not", 1, |_c, e| un_e(e, "Not", |x| if x == 0 { 1 } else { 0 }), Inf::IgualBool);
    reg!(r, "BitwiseNot", 18, |_c, e| un_e(e, "BitwiseNot", |x| !x), Inf::Igual);
    reg!(r, "IsNaN", 9, |_c, e| pred_r(e, "IsNaN", |x| x.is_nan()), Inf::IgualBool);
    reg!(r, "IsInf", 10, es_inf, Inf::IgualBool);
    reg!(r, "LeakyRelu", 6, leaky, Inf::Igual);
    reg!(r, "Elu", 6, elu, Inf::Igual);
    reg!(r, "Selu", 6, selu, Inf::Igual);
    reg!(r, "Celu", 12, celu, Inf::Igual);
    reg!(r, "ThresholdedRelu", 10, thresholded, Inf::Igual);
    reg!(r, "Shrink", 9, shrink, Inf::Igual);
    reg!(r, "Gelu", 20, gelu, Inf::Igual);
    reg!(r, "Clip", 6, clip, Inf::Igual);
    reg!(r, "PRelu", 6, prelu, Inf::Igual);

    reg!(r, "Equal", 7, |_c, e| cmp(e, "Equal", |a, b| a == b, |a, b| a == b), Inf::BcastBool);
    reg!(r, "Less", 7, |_c, e| cmp(e, "Less", |a, b| a < b, |a, b| a < b), Inf::BcastBool);
    reg!(r, "Greater", 7, |_c, e| cmp(e, "Greater", |a, b| a > b, |a, b| a > b), Inf::BcastBool);
    reg!(r, "LessOrEqual", 12, |_c, e| cmp(e, "LessOrEqual", |a, b| a <= b, |a, b| a <= b), Inf::BcastBool);
    reg!(r, "GreaterOrEqual", 12, |_c, e| cmp(e, "GreaterOrEqual", |a, b| a >= b, |a, b| a >= b), Inf::BcastBool);
    reg!(r, "And", 7, |_c, e| logica(e, "And", |a, b| a != 0 && b != 0), Inf::BcastBool);
    reg!(r, "Or", 7, |_c, e| logica(e, "Or", |a, b| a != 0 || b != 0), Inf::BcastBool);
    reg!(r, "Xor", 7, |_c, e| logica(e, "Xor", |a, b| (a != 0) != (b != 0)), Inf::BcastBool);
    reg!(r, "BitwiseAnd", 18, |_c, e| bits(e, "BitwiseAnd", |a, b| a & b), Inf::Bcast);
    reg!(r, "BitwiseOr", 18, |_c, e| bits(e, "BitwiseOr", |a, b| a | b), Inf::Bcast);
    reg!(r, "BitwiseXor", 18, |_c, e| bits(e, "BitwiseXor", |a, b| a ^ b), Inf::Bcast);
    reg!(r, "Mod", 10, modulo, Inf::Bcast);
    reg!(r, "Max", 6, |_c, e| nario(e, "Max", |a, b| if a.is_nan() || b.is_nan() { f32::NAN } else if a >= b { a } else { b }, |a, b| a.max(b)), Inf::Bcast);
    reg!(r, "Min", 6, |_c, e| nario(e, "Min", |a, b| if a.is_nan() || b.is_nan() { f32::NAN } else if a <= b { a } else { b }, |a, b| a.min(b)), Inf::Bcast);
    reg!(r, "Sum", 6, |_c, e| nario(e, "Sum", |a, b| a + b, |a, b| a.wrapping_add(b)), Inf::Bcast);
    reg!(r, "Mean", 6, media, Inf::Bcast);
    reg!(r, "Where", 9, donde, Inf::Donde);
    reg!(r, "Pow", 7, potencia, Inf::Bcast);
    reg!(r, "CastLike", 15, cast_like, Inf::DescDe(1));
    reg!(r, "Swish", 24, swish, Inf::Igual);
    reg!(r, "BitShift", 11, desplazar, Inf::Bcast);
}

// ---------------------------------------------------------------------------------------------------------------
// Ayudas

/// Recorre todos los índices de `forma` en orden C, con el índice multidimensional y el lineal.
/// Como `recorrer`, para recorridos que pueden ser enormes aunque la salida sea chica (Einsum: el producto de TODAS las
/// etiquetas).: el número de pasos se calcula sin desbordar (antes `product` envolvía y el recorrido se
/// acortaba en silencio) y el plazo se mira cada 2^16 pasos: un solo nodo no puede pasar de `TESELA_PLAZO_MS`.
pub(crate) fn recorrer_vigilado(forma: &[usize], mut f: impl FnMut(&[usize])) -> Resultado<()> {
    let n = forma.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or_else(|| ejec(format!("recorrido de {forma:?} pasos: no cabe en usize")))?;
    let r = forma.len();
    let mut idx = vec![0usize; r];
    for lin in 0..n {
        if lin & 0xFFFF == 0 {
            nucleo::presupuesto::comprobar()?;
        }
        f(&idx);
        let mut d = r;
        while d > 0 {
            d -= 1;
            idx[d] += 1;
            if idx[d] < forma[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Ok(())
}

pub(crate) fn recorrer(forma: &[usize], mut f: impl FnMut(&[usize], usize)) {
    let n: usize = forma.iter().product();
    if n == 0 {
        return;
    }
    let r = forma.len();
    let mut idx = vec![0usize; r];
    for lin in 0..n {
        f(&idx, lin);
        let mut d = r;
        while d > 0 {
            d -= 1;
            idx[d] += 1;
            if idx[d] < forma[d] {
                break;
            }
            idx[d] = 0;
        }
    }
}

/// Posición lineal en `origen` para cada elemento de `destino` (transmisión numpy).
/// la lista (8 B por elemento) cuenta en el presupuesto antes de reservarse.
pub(crate) fn indices_bcast(origen: &[usize], destino: &[usize]) -> Resultado<crate::util::Lista<usize>> {
    let st = strides_transmitidos(origen, destino);
    let mut v = crate::util::reservar(destino)?;
    recorrer(destino, |idx, _| v.push(idx.iter().zip(&st).map(|(i, s)| i * s).sum()));
    Ok(v)
}

/// Un valor suelto, real o entero, según el tipo del tensor del que sale.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Val {
    R(f32),
    E(i64),
}

/// `(0..n).map(f)` con un punto de control cada 2^22 elementos si hay plazo y `n` pasa de 2^24 (una operación de la
/// referencia sobre el tope por tensor tardaba hasta minutos sin mirar el plazo); sin plazo, el mismo `collect`.
///
/// la lista cuenta en el presupuesto como memoria de trabajo del nodo antes de reservarse.
pub(crate) fn mapear<T>(n: usize, f: impl Fn(usize) -> T) -> Resultado<crate::util::Lista<T>> {
    const TROZO: usize = 1 << 22;
    let mut v = crate::util::Lista::nueva(n)?;
    if n <= 4 * TROZO || !nucleo::presupuesto::vigilado() {
        v.extend((0..n).map(f));
        return Ok(v);
    }
    for i0 in (0..n).step_by(TROZO) {
        nucleo::presupuesto::comprobar()?;
        v.extend((i0..n.min(i0 + TROZO)).map(&f));
    }
    Ok(v)
}

/// Bytes de trabajo por elemento de un `Val`.
const B_VAL: u64 = std::mem::size_of::<Val>() as u64;

/// Copia a una lista de valores sueltos (para operaciones que no distinguen el tipo). La lista cuenta en el presupuesto
/// como memoria de trabajo del nodo.
pub(crate) fn valores(t: &Tensor) -> Resultado<Vec<Val>> {
    nucleo::presupuesto::cargar_trabajo((t.len() as u64).saturating_mul(B_VAL))?;
    match t.dtype() {
        DType::F32 => Ok(t.f32s().iter().map(|&v| Val::R(v)).collect()),
        DType::I64 => Ok(t.i64s().iter().map(|&v| Val::E(v)).collect()),
        o => Err(ejec(format!("tipo {o:?} sin soporte"))),
    }
}

/// Tensor del tipo `dtype` desde valores sueltos (un `E` en un tensor real se convierte, y al revés se trunca).
pub(crate) fn desde_valores(forma: &[usize], dtype: DType, v: &[Val]) -> Resultado<Tensor> {
    // directo al tensor (antes, una copia intermedia del tamaño de la salida fuera del presupuesto).
    let largo = |t: &Tensor| {
        if t.len() == v.len() { Ok(()) } else { Err(ejec(format!("la forma {forma:?} pide {} elementos y hay {}", t.len(), v.len()))) }
    };
    match dtype {
        DType::F32 => {
            let mut t = Tensor::sin_iniciar_f32(forma)?;
            largo(&t)?;
            for (o, x) in t.f32s_mut().iter_mut().zip(v) {
                *o = match x { Val::R(r) => *r, Val::E(i) => *i as f32 };
            }
            Ok(t)
        }
        DType::I64 => {
            let mut t = Tensor::ceros_i64(forma)?;
            largo(&t)?;
            for (o, x) in t.i64s_mut().iter_mut().zip(v) {
                *o = match x { Val::E(i) => *i, Val::R(r) => *r as i64 };
            }
            Ok(t)
        }
        o => Err(ejec(format!("tipo {o:?} sin soporte"))),
    }
}

/// `salida[i] = x[idx[i]]`, con `None` = valor de relleno.
///
/// directo al tensor de salida (antes, una copia intermedia del tamaño de la salida fuera del presupuesto).
pub(crate) fn mover(x: &Tensor, forma: &[usize], idx: &[Option<usize>], relleno: Val) -> Resultado<Tensor> {
    let largo = |n: usize| {
        if n == idx.len() { Ok(()) } else { Err(ejec(format!("la forma {forma:?} pide {n} elementos y hay {}", idx.len()))) }
    };
    match x.dtype() {
        DType::F32 => {
            let s = x.f32s();
            let r = match relleno { Val::R(v) => v, Val::E(v) => v as f32 };
            let mut t = Tensor::sin_iniciar_f32(forma)?;
            largo(t.len())?;
            for (o, i) in t.f32s_mut().iter_mut().zip(idx) {
                *o = i.map(|i| s[i]).unwrap_or(r);
            }
            Ok(t)
        }
        DType::I64 => {
            let s = x.i64s();
            let r = match relleno { Val::E(v) => v, Val::R(v) => v as i64 };
            let mut t = Tensor::ceros_i64(forma)?;
            largo(t.len())?;
            for (o, i) in t.i64s_mut().iter_mut().zip(idx) {
                *o = i.map(|i| s[i]).unwrap_or(r);
            }
            Ok(t)
        }
        o => Err(ejec(format!("tipo {o:?} sin soporte"))),
    }
}

/// Orden total para ordenar valores que pueden traer NaN (TopK, NonMaxSuppression): los NaN, de cualquier signo, forman
/// una clase propia en un extremo (`nan_mayor`: por encima de +Inf; si no, por debajo de -Inf) y, entre los demás, -0 y
/// +0 empatan como en `partial_cmp`. `partial_cmp().unwrap_or(Equal)` no es transitivo con NaN y, desde Rust 1.81,
/// `sort_by` puede entrar en pánico con un comparador así.
pub(crate) fn cmp_con_nan(a: f64, b: f64, nan_mayor: bool) -> std::cmp::Ordering {
    use std::cmp::Ordering::*;
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Equal,
        (true, false) => if nan_mayor { Greater } else { Less },
        (false, true) => if nan_mayor { Less } else { Greater },
        (false, false) => a.partial_cmp(&b).unwrap_or(Equal),
    }
}

pub(crate) fn enteros_de(t: &Tensor) -> Resultado<Vec<i64>> {
    nucleo::presupuesto::cargar_trabajo((t.len() as u64).saturating_mul(8))?;
    match t.dtype() {
        DType::I64 => Ok(t.i64s().to_vec()),
        DType::F32 => Ok(t.f32s().iter().map(|&v| v as i64).collect()),
        o => Err(ejec(format!("tipo {o:?} sin soporte"))),
    }
}

fn redondeo_par(x: f32) -> f32 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 { r - x.signum() } else { r }
}

fn signo_r(x: f32) -> f32 {
    if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { x }
}

fn un_r(e: &[Option<&Tensor>], nom: &str, f: impl Fn(f32) -> f32) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, nom)?;
    let x_ = x.exigir_f32()?;
    let d: crate::util::Lista<f32> = mapear(x_.len(), |i| f(x_[i]))?;
    Ok(vec![Tensor::desde_f32(x.forma(), &d)?])
}

fn un_e(e: &[Option<&Tensor>], nom: &str, f: impl Fn(i64) -> i64) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, nom)?;
    let x_ = x.exigir_i64()?;
    let d: crate::util::Lista<i64> = mapear(x_.len(), |i| f(x_[i]))?;
    Ok(vec![Tensor::desde_i64(x.forma(), &d)?])
}

fn un_re(e: &[Option<&Tensor>], nom: &str, fr: impl Fn(f32) -> f32, fe: impl Fn(i64) -> i64) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, nom)?;
    match x.dtype() {
        DType::I64 => un_e(e, nom, fe),
        _ => un_r(e, nom, fr),
    }
}

fn pred_r(e: &[Option<&Tensor>], nom: &str, f: impl Fn(f32) -> bool) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, nom)?;
    let x_ = x.exigir_f32()?;
    let d: crate::util::Lista<i64> = mapear(x_.len(), |i| f(x_[i]) as i64)?;
    Ok(vec![Tensor::desde_i64(x.forma(), &d)?])
}

fn es_inf(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let neg = c.g.entero("detect_negative").unwrap_or(1) != 0;
    let pos = c.g.entero("detect_positive").unwrap_or(1) != 0;
    pred_r(e, "IsInf", |x| (x == f32::INFINITY && pos) || (x == f32::NEG_INFINITY && neg))
}

fn leaky(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let a = c.g.real("alpha").unwrap_or(0.01) as f32;
    un_r(e, "LeakyRelu", move |x| if x < 0.0 { a * x } else { x })
}

fn elu(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let a = c.g.real("alpha").unwrap_or(1.0) as f32;
    un_r(e, "Elu", move |x| if x < 0.0 { a * (((x as f64).exp() - 1.0) as f32) } else { x })
}

fn selu(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let a = c.g.real("alpha").unwrap_or(1.673_263_2) as f32;
    let g = c.g.real("gamma").unwrap_or(1.050_701) as f32;
    un_r(e, "Selu", move |x| if x <= 0.0 { g * (a * ((x as f64).exp() as f32) - a) } else { g * x })
}

fn celu(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let a = c.g.real("alpha").unwrap_or(1.0) as f32;
    un_r(e, "Celu", move |x| x.max(0.0) + (a * (((x / a) as f64).exp() as f32 - 1.0)).min(0.0))
}

fn thresholded(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let a = c.g.real("alpha").unwrap_or(1.0) as f32;
    un_r(e, "ThresholdedRelu", move |x| if x > a { x } else { 0.0 })
}

fn shrink(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let l = c.g.real("lambd").unwrap_or(0.5) as f32;
    let b = c.g.real("bias").unwrap_or(0.0) as f32;
    un_r(e, "Shrink", move |x| if x < -l { x + b } else if x > l { x - b } else { 0.0 })
}

fn gelu(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let tanh = c.g.cadena("approximate") == Some("tanh");
    un_r(e, "Gelu", move |x| {
        let xd = x as f64;
        if tanh {
            (0.5 * xd * (1.0 + (0.797_884_560_802_865_4 * (xd + 0.044_715 * xd * xd * xd)).tanh())) as f32
        } else {
            (0.5 * xd * (1.0 + crate::elementales::erf(xd * std::f64::consts::FRAC_1_SQRT_2))) as f32
        }
    })
}

/// Convierte entre tipos. Reales a enteros trunca hacia cero; a booleano compara con cero; a enteros estrechos
/// envuelve como lo hace C.
fn cast(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "Cast")?;
    let to = c.g.entero("to").ok_or_else(|| grafo("Cast sin atributo 'to'"))?;
    let ajustar = |v: i64| -> i64 {
        match to {
            9 => (v != 0) as i64,
            2 => v as u8 as i64,
            3 => v as i8 as i64,
            4 => v as u16 as i64,
            5 => v as i16 as i64,
            6 => v as i32 as i64,
            12 => v as u32 as i64,
            _ => v,
        }
    };
    match (dtype_de_onnx(to)?, x.dtype()) {
        (DType::F32, DType::F32) => {
            if to == 10 {
                let d: Vec<f32> = x.f32s().iter().map(|&v| a_f16(v)).collect();
                Ok(vec![Tensor::desde_f32(x.forma(), &d)?])
            } else {
                Ok(vec![x.clone()])
            }
        }
        (DType::F32, DType::I64) => {
            let d: Vec<f32> = x.i64s().iter().map(|&v| v as f32).collect();
            Ok(vec![Tensor::desde_f32(x.forma(), &d)?])
        }
        (DType::I64, DType::F32) => {
            let d: Vec<i64> = x
                .f32s()
                .iter()
                .map(|&v| if to == 9 { (v != 0.0) as i64 } else { ajustar(v as i64) })
                .collect();
            Ok(vec![Tensor::desde_i64(x.forma(), &d)?])
        }
        (DType::I64, DType::I64) => {
            let d: Vec<i64> = x.i64s().iter().map(|&v| ajustar(v)).collect();
            Ok(vec![Tensor::desde_i64(x.forma(), &d)?])
        }
        _ => Err(ejec("Cast: tipos sin soporte")),
    }
}

/// Redondea a la precisión de f16 (round-to-nearest-even) y vuelve a f32.
fn a_f16(x: f32) -> f32 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let a = (x as f64).abs();
    if a >= 65520.0 {
        return if x > 0.0 { f32::INFINITY } else { f32::NEG_INFINITY };
    }
    // Paso entre valores f16 vecinos: 2^(exp-10), con el mínimo subnormal 2^-24.
    let exp = a.log2().floor().max(-14.0);
    let paso = (2.0f64).powf(exp - 10.0);
    let q = a / paso;
    let mut r = q.round();
    if (q - q.floor() - 0.5).abs() < 1e-12 && r % 2.0 != 0.0 {
        r -= 1.0;
    }
    ((r * paso) * (x as f64).signum()) as f32
}

fn clip(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let x = entrada(e, 0, "Clip")?;
    let (lo, hi): (Option<Val>, Option<Val>) = if c.opset < 11 {
        (c.g.real("min").map(|v| Val::R(v as f32)), c.g.real("max").map(|v| Val::R(v as f32)))
    } else {
        let v = |i: usize| -> Resultado<Option<Val>> {
            match entrada_opt(e, i) {
                None => Ok(None),
                Some(t) => Ok(valores(t)?.first().copied()),
            }
        };
        (v(1)?, v(2)?)
    };
    match x.dtype() {
        DType::F32 => {
            let a = match lo { Some(Val::R(v)) => v, Some(Val::E(v)) => v as f32, None => f32::NEG_INFINITY };
            let b = match hi { Some(Val::R(v)) => v, Some(Val::E(v)) => v as f32, None => f32::INFINITY };
            let d: Vec<f32> = x.f32s().iter().map(|&v| if v.is_nan() { v } else { v.max(a).min(b) }).collect();
            Ok(vec![Tensor::desde_f32(x.forma(), &d)?])
        }
        DType::I64 => {
            let a = match lo { Some(Val::E(v)) => v, Some(Val::R(v)) => v as i64, None => i64::MIN };
            let b = match hi { Some(Val::E(v)) => v, Some(Val::R(v)) => v as i64, None => i64::MAX };
            let d: Vec<i64> = x.i64s().iter().map(|&v| v.max(a).min(b)).collect();
            Ok(vec![Tensor::desde_i64(x.forma(), &d)?])
        }
        o => Err(ejec(format!("Clip: tipo {o:?}"))),
    }
}

fn prelu(_c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let (x, s) = (entrada(e, 0, "PRelu")?, entrada(e, 1, "PRelu")?);
    if forma_broadcast(s.forma(), x.forma())? != x.forma() {
        return Err(ejec(format!("PRelu: la pendiente {:?} no se transmite a {:?}", s.forma(), x.forma())));
    }
    let ib = indices_bcast(s.forma(), x.forma())?;
    let (xs, ss) = (x.exigir_f32()?, s.exigir_f32()?);
    let mut t = Tensor::sin_iniciar_f32(x.forma())?;
    for ((o, &v), &i) in t.f32s_mut().iter_mut().zip(xs).zip(ib.iter()) {
        *o = if v < 0.0 { ss[i] * v } else { v };
    }
    Ok(vec![t])
}

/// Aplica una función a cada par transmitido; la salida toma `forma_broadcast` y el tipo que dé `sal`.
fn par_a_par(
    a: &Tensor,
    b: &Tensor,
    nom: &str,
    fr: &dyn Fn(f32, f32) -> Val,
    fe: &dyn Fn(i64, i64) -> Val,
    dsal: Option<DType>,
) -> Resultado<Tensor> {
    if a.dtype() != b.dtype() {
        return Err(ejec(format!("{nom}: tipos distintos {:?} y {:?}", a.dtype(), b.dtype())));
    }
    let forma = forma_broadcast(a.forma(), b.forma())?;
    // Los índices (8 + 8 B) y los valores (16 B) por elemento cuentan al reservarse.
    let (ia, ib) = (indices_bcast(a.forma(), &forma)?, indices_bcast(b.forma(), &forma)?);
    let v: crate::util::Lista<Val> = match a.dtype() {
        DType::F32 => {
            let (x, y) = (a.f32s(), b.f32s());
            mapear(ia.len(), |i| fr(x[ia[i]], y[ib[i]]))?
        }
        DType::I64 => {
            let (x, y) = (a.i64s(), b.i64s());
            mapear(ia.len(), |i| fe(x[ia[i]], y[ib[i]]))?
        }
        o => return Err(ejec(format!("{nom}: tipo {o:?}"))),
    };
    desde_valores(&forma, dsal.unwrap_or(a.dtype()), &v)
}

fn cmp(e: &[Option<&Tensor>], nom: &str, fr: fn(f32, f32) -> bool, fe: fn(i64, i64) -> bool) -> Resultado<Vec<Tensor>> {
    let (a, b) = (entrada(e, 0, nom)?, entrada(e, 1, nom)?);
    Ok(vec![par_a_par(a, b, nom, &|x, y| Val::E(fr(x, y) as i64), &|x, y| Val::E(fe(x, y) as i64), Some(DType::I64))?])
}

fn logica(e: &[Option<&Tensor>], nom: &str, f: fn(i64, i64) -> bool) -> Resultado<Vec<Tensor>> {
    let (a, b) = (entrada(e, 0, nom)?, entrada(e, 1, nom)?);
    Ok(vec![par_a_par(a, b, nom, &|_, _| Val::E(0), &|x, y| Val::E(f(x, y) as i64), Some(DType::I64))?])
}

fn bits(e: &[Option<&Tensor>], nom: &str, f: fn(i64, i64) -> i64) -> Resultado<Vec<Tensor>> {
    let (a, b) = (entrada(e, 0, nom)?, entrada(e, 1, nom)?);
    Ok(vec![par_a_par(a, b, nom, &|_, _| Val::E(0), &|x, y| Val::E(f(x, y)), None)?])
}

fn modulo(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let fmod = c.g.entero("fmod").unwrap_or(0) != 0;
    let (a, b) = (entrada(e, 0, "Mod")?, entrada(e, 1, "Mod")?);
    Ok(vec![par_a_par(
        a,
        b,
        "Mod",
        &move |x, y| {
            Val::R(if y == 0.0 {
                f32::NAN
            } else {
                let r = (x as f64) % (y as f64);
                (if !fmod && r != 0.0 && ((r < 0.0) != ((y as f64) < 0.0)) { r + y as f64 } else { r }) as f32
            })
        },
        &|x, y| {
            Val::E(if y == 0 {
                0
            } else if fmod {
                x.wrapping_rem(y)
            } else {
                let r = x.wrapping_rem(y);
                if r != 0 && ((r < 0) != (y < 0)) { r + y } else { r }
            })
        },
        None,
    )?])
}

fn nario(e: &[Option<&Tensor>], nom: &str, fr: fn(f32, f32) -> f32, fe: fn(i64, i64) -> i64) -> Resultado<Vec<Tensor>> {
    let mut acc = entrada(e, 0, nom)?.clone();
    for i in 1..e.len() {
        // hasta max_aridad (1024) entradas, cada una un recorrido de la salida: un punto de control por entrada
        nucleo::presupuesto::comprobar()?;
        let t = entrada(e, i, nom)?;
        acc = par_a_par(&acc, t, nom, &|x, y| Val::R(fr(x, y)), &|x, y| Val::E(fe(x, y)), None)?;
    }
    Ok(vec![acc])
}

fn media(_c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let s = nario(e, "Mean", |a, b| a + b, |a, b| a.wrapping_add(b))?.remove(0);
    let n = e.len() as f32;
    let d: Vec<f32> = s.exigir_f32()?.iter().map(|&v| v / n).collect();
    Ok(vec![Tensor::desde_f32(s.forma(), &d)?])
}

fn potencia(_c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let (x, y) = (entrada(e, 0, "Pow")?, entrada(e, 1, "Pow")?);
    let forma = forma_broadcast(x.forma(), y.forma())?;
    let (ix, iy) = (indices_bcast(x.forma(), &forma)?, indices_bcast(y.forma(), &forma)?);
    let (vx, vy) = (valores(x)?, valores(y)?);
    let v: crate::util::Lista<Val> = mapear(ix.len(), |i| match (vx[ix[i]], vy[iy[i]]) {
            (Val::R(a), Val::R(b)) => Val::R(if b == 2.0 { a * a } else { a.powf(b) }),
            (Val::R(a), Val::E(b)) => Val::R(if b == 2 { a * a } else { a.powf(b as f32) }),
            (Val::E(a), Val::R(b)) => Val::E((a as f64).powf(b as f64) as i64),
            (Val::E(a), Val::E(b)) => Val::E(if b < 0 {
                match a { 1 => 1, -1 => if b % 2 == 0 { 1 } else { -1 }, _ => 0 }
            } else {
                a.wrapping_pow(b.min(u32::MAX as i64) as u32)
            }),
        })?;
    Ok(vec![desde_valores(&forma, x.dtype(), &v)?])
}

fn cast_like(_c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let (x, t) = (entrada(e, 0, "CastLike")?, entrada(e, 1, "CastLike")?);
    let v = valores(x)?;
    Ok(vec![desde_valores(x.forma(), t.dtype(), &v)?])
}

fn swish(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let a = c.g.real("alpha").unwrap_or(1.0) as f64;
    un_r(e, "Swish", move |x| (x as f64 / (1.0 + (-(a * x as f64)).exp())) as f32)
}

fn desplazar(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let izq = c.g.cadena("direction").unwrap_or("LEFT") == "LEFT";
    let (a, b) = (entrada(e, 0, "BitShift")?, entrada(e, 1, "BitShift")?);
    Ok(vec![par_a_par(
        a,
        b,
        "BitShift",
        &|_, _| Val::E(0),
        &move |x, y| {
            let s = y.clamp(0, 63) as u32;
            Val::E(if izq { ((x as u64) << s) as i64 } else { ((x as u64) >> s) as i64 })
        },
        None,
    )?])
}

fn donde(_c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let (cnd, x, y) = (entrada(e, 0, "Where")?, entrada(e, 1, "Where")?, entrada(e, 2, "Where")?);
    if x.dtype() != y.dtype() {
        return Err(ejec("Where: x e y de tipos distintos"));
    }
    let forma = forma_broadcast(&forma_broadcast(cnd.forma(), x.forma())?, y.forma())?;
    let (ic, ix, iy) = (
        indices_bcast(cnd.forma(), &forma)?,
        indices_bcast(x.forma(), &forma)?,
        indices_bcast(y.forma(), &forma)?,
    );
    let cs = cnd.exigir_i64()?;
    match x.dtype() {
        DType::F32 => {
            let (xs, ys) = (x.f32s(), y.f32s());
            let mut t = Tensor::sin_iniciar_f32(&forma)?;
            for (i, o) in t.f32s_mut().iter_mut().enumerate() {
                *o = if cs[ic[i]] != 0 { xs[ix[i]] } else { ys[iy[i]] };
            }
            Ok(vec![t])
        }
        DType::I64 => {
            let (xs, ys) = (x.i64s(), y.i64s());
            let mut t = Tensor::ceros_i64(&forma)?;
            for (i, o) in t.i64s_mut().iter_mut().enumerate() {
                *o = if cs[ic[i]] != 0 { xs[ix[i]] } else { ys[iy[i]] };
            }
            Ok(vec![t])
        }
        o => Err(ejec(format!("Where: tipo {o:?}"))),
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn f16_redondea_como_ieee() {
        assert_eq!(a_f16(1.0), 1.0);
        assert_eq!(a_f16(65504.0), 65504.0);
        assert_eq!(a_f16(1e-8), 0.0);
        assert_eq!(a_f16(0.1), 0.099975586);
    }

    #[test]
    fn redondeo_a_par() {
        assert_eq!(redondeo_par(2.5), 2.0);
        assert_eq!(redondeo_par(3.5), 4.0);
        assert_eq!(redondeo_par(-2.5), -2.0);
        assert_eq!(redondeo_par(2.4), 2.0);
    }
}
