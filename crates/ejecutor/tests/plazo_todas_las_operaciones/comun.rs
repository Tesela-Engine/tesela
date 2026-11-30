//! Piezas comunes del banco y de las pruebas: asignador que cuenta el pico, armado de modelos de un nodo y
//! corrida con plazo.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use ejecutor::Plan;
use nucleo::presupuesto;
use nucleo::{DType, Resultado, Tensor};
use onnx::Message as _;
use onnx::proto::tensor_shape_proto::{Dimension, dimension::Value};
use onnx::proto::*;
use ops_ref::Registro;

/// Cuenta los bytes vivos del montón y su pico (todo el proceso de la prueba).
pub struct Contador;
pub static VIVOS: AtomicUsize = AtomicUsize::new(0);
pub static PICO: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Contador {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // SAFETY: se delega en el asignador del sistema con el mismo `Layout`.
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            let v = VIVOS.fetch_add(l.size(), Relaxed) + l.size();
            PICO.fetch_max(v, Relaxed);
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        // SAFETY: ídem.
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            let v = VIVOS.fetch_add(l.size(), Relaxed) + l.size();
            PICO.fetch_max(v, Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: `p` salió de este asignador con este `Layout`.
        unsafe { System.dealloc(p, l) };
        VIVOS.fetch_sub(l.size(), Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, nuevo: usize) -> *mut u8 {
        // SAFETY: `p` salió de este asignador con `l`; el sistema copia y libera.
        let q = unsafe { System.realloc(p, l, nuevo) };
        if !q.is_null() {
            if nuevo >= l.size() {
                let v = VIVOS.fetch_add(nuevo - l.size(), Relaxed) + nuevo - l.size();
                PICO.fetch_max(v, Relaxed);
            } else {
                VIVOS.fetch_sub(l.size() - nuevo, Relaxed);
            }
        }
        q
    }
}

pub fn ai(n: &str, v: i64) -> AttributeProto {
    AttributeProto { name: Some(n.into()), r#type: Some(2), i: Some(v), ..Default::default() }
}
pub fn ais(n: &str, v: &[i64]) -> AttributeProto {
    AttributeProto { name: Some(n.into()), r#type: Some(7), ints: v.to_vec(), ..Default::default() }
}
pub fn a_s(n: &str, v: &str) -> AttributeProto {
    AttributeProto { name: Some(n.into()), r#type: Some(3), s: Some(v.as_bytes().to_vec()), ..Default::default() }
}
pub fn at(n: &str, t: &Tensor) -> AttributeProto {
    AttributeProto { name: Some(n.into()), r#type: Some(4), t: Some(proto_de(n, t)), ..Default::default() }
}
pub fn ag(n: &str, g: GraphProto) -> AttributeProto {
    AttributeProto { name: Some(n.into()), r#type: Some(5), g: Some(g), ..Default::default() }
}

pub fn proto_de(nombre: &str, t: &Tensor) -> TensorProto {
    let (dt, raw): (i32, Vec<u8>) = match t.dtype() {
        DType::F32 => (1, t.f32s().iter().flat_map(|x| x.to_le_bytes()).collect()),
        _ => (7, t.i64s().iter().flat_map(|x| x.to_le_bytes()).collect()),
    };
    TensorProto { dims: t.forma().iter().map(|&d| d as i64).collect(), data_type: Some(dt), name: Some(nombre.into()), raw_data: Some(raw), ..Default::default() }
}

pub fn info(nombre: &str, t: Option<&Tensor>) -> ValueInfoProto {
    let Some(t) = t else { return ValueInfoProto { name: Some(nombre.into()), ..Default::default() } };
    let dim = (0..t.rango()).map(|k| Dimension { value: Some(Value::DimParam(format!("{nombre}_{k}"))), ..Default::default() }).collect();
    let elem = if t.dtype() == DType::F32 { 1 } else { 7 };
    ValueInfoProto {
        name: Some(nombre.into()),
        r#type: Some(TypeProto { value: Some(type_proto::Value::TensorType(type_proto::Tensor { elem_type: Some(elem), shape: Some(TensorShapeProto { dim }) })), ..Default::default() }),
        ..Default::default()
    }
}

pub fn nodo(op: &str, ins: &[&str], outs: &[&str], atr: Vec<AttributeProto>) -> NodeProto {
    NodeProto {
        input: ins.iter().map(|s| s.to_string()).collect(),
        output: outs.iter().map(|s| s.to_string()).collect(),
        op_type: Some(op.into()),
        name: Some(format!("{op}_{}", outs[0])),
        attribute: atr,
        ..Default::default()
    }
}

thread_local! {
    /// En seco (para recorrer los casos sin armarlos): todos los tensores con lados 1. Por hilo: las otras pruebas del
    /// binario corren a la vez y arman sus tensores de verdad.
    pub static SECO: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn lados(forma: &[usize]) -> Vec<usize> {
    if SECO.with(|s| s.get()) { vec![1; forma.len()] } else { forma.to_vec() }
}

/// f32 positivos en (0.1, 1.1), sin patrón corto.
pub fn f(forma: &[usize]) -> Tensor {
    let forma = &lados(forma)[..];
    let n: usize = forma.iter().product();
    let v: Vec<f32> = (0..n).map(|i| ((i as u64).wrapping_mul(2654435761) % 1000) as f32 / 1000.0 + 0.1).collect();
    Tensor::desde_f32(forma, &v).unwrap()
}
pub fn fv(forma: &[usize], v: f32) -> Tensor {
    let forma = &lados(forma)[..];
    Tensor::desde_f32(forma, &vec![v; forma.iter().product()]).unwrap()
}
pub fn e(forma: &[usize], g: impl Fn(usize) -> i64) -> Tensor {
    let forma = &lados(forma)[..];
    let n: usize = forma.iter().product();
    Tensor::desde_i64(forma, &(0..n).map(g).collect::<Vec<_>>()).unwrap()
}

/// Una entrada del nodo: tensor de ejecución, constante del grafo u omitida.
pub enum Ent {
    Run(Tensor),
    Cte(Tensor),
    No,
}

/// Modelo de un solo nodo (o de varios, con `extra`): las entradas `Run` son entradas del grafo con dimensiones
/// simbólicas; las `Cte`, inicializadores.
pub fn modelo(op: &str, opset: i64, ents: &[Ent], n_sal: usize, atr: Vec<AttributeProto>) -> Vec<u8> {
    let nombres: Vec<String> = ents.iter().enumerate().map(|(i, x)| if matches!(x, Ent::No) { String::new() } else { format!("e{i}") }).collect();
    let sal: Vec<String> = (0..n_sal).map(|i| format!("s{i}")).collect();
    let ins: Vec<&str> = nombres.iter().map(|s| s.as_str()).collect();
    let outs: Vec<&str> = sal.iter().map(|s| s.as_str()).collect();
    let mut g = GraphProto { name: Some("g".into()), node: vec![nodo(op, &ins, &outs, atr)], ..Default::default() };
    for (i, x) in ents.iter().enumerate() {
        match x {
            Ent::Run(t) => g.input.push(info(&nombres[i], Some(t))),
            Ent::Cte(t) => g.initializer.push(proto_de(&nombres[i], t)),
            Ent::No => {}
        }
    }
    g.output = sal.iter().map(|s| info(s, None)).collect();
    codificar(g, opset)
}

pub fn codificar(g: GraphProto, opset: i64) -> Vec<u8> {
    let m = ModelProto { ir_version: Some(8), opset_import: vec![OperatorSetIdProto { domain: Some(String::new()), version: Some(opset) }], graph: Some(g), ..Default::default() };
    m.encode_to_vec()
}

pub fn compilar(bytes: &[u8], rapida: bool, hilos: usize) -> Resultado<Plan> {
    let lim = onnx::Limites { max_bytes: 1 << 30, max_memoria: 4 << 30, ..Default::default() };
    let m = onnx::cargar_bytes(bytes, &lim)?;
    let reg = Registro::referencia();
    if rapida { Plan::desde_modelo_rapido(&m, &reg, hilos) } else { Plan::desde_modelo(&m, &reg) }
}

pub fn con_plazo(ms: u64) -> presupuesto::Limites {
    presupuesto::Limites { plazo: Some(Duration::from_millis(ms)), ..Default::default() }
}

/// Resultado de una corrida: segundos, error (si lo hubo), pico del montón durante la corrida (bytes sobre lo vivo al
/// empezar) y bytes de las salidas.
pub struct Corrida {
    pub seg: f64,
    pub error: Option<String>,
    pub pico: usize,
    pub salida: usize,
}

pub fn correr(plan: &Plan, entradas: &[(String, Tensor)], lim: &presupuesto::Limites) -> Corrida {
    let ents: Vec<(&str, Tensor)> = entradas.iter().map(|(n, t)| (n.as_str(), t.clone())).collect();
    let base = VIVOS.load(Relaxed);
    PICO.store(base, Relaxed);
    let t = Instant::now();
    let r = plan.correr_con(&ents, None, lim);
    let seg = t.elapsed().as_secs_f64();
    let pico = PICO.load(Relaxed).saturating_sub(base);
    match r {
        Ok((s, _)) => Corrida { seg, error: None, pico, salida: s.iter().map(|(_, t)| t.len() * t.dtype().bytes()).sum() },
        Err(e) => Corrida { seg, error: Some(e.to_string()), pico, salida: 0 },
    }
}

pub fn es_plazo(e: &Option<String>) -> bool {
    e.as_deref().is_some_and(|m| m.contains("plazo vencido") || m.contains("cancelada"))
}
