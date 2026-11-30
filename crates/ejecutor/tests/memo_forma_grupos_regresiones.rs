//! Regresiones de memo de forma por grupos: H1 rango de las anclas, H2 lo
//! pendiente por llamada, H3 CacheB a través de Reshape/Flatten, H4 dimensiones en el montón, H5 recorte al abrir la llamada.
//! Versión ligera de los PoC (decenas de MiB como mucho). Solo API pública; se mide con el asignador contador.
#[path = "plazo_todas_las_operaciones/comun.rs"]
#[allow(dead_code)]
mod comun;

use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, MutexGuard};

use comun::*;
use ejecutor::Plan;
use nucleo::presupuesto::Limites;
use nucleo::{DType, Tensor};
use onnx::proto::*;

#[global_allocator]
static ASIGNADOR: Contador = Contador;

static SERIE: Mutex<()> = Mutex::new(());
const MIB: usize = 1 << 20;

fn serie() -> MutexGuard<'static, ()> {
    SERIE.lock().unwrap_or_else(|e| e.into_inner())
}

fn compilar_memo(bytes: &[u8], memo: bool) -> Plan {
    unsafe {
        if memo {
            std::env::remove_var("TESELA_SIN_MEMO_FORMA");
        } else {
            std::env::set_var("TESELA_SIN_MEMO_FORMA", "1");
        }
    }
    let p = compilar(bytes, true, 1);
    unsafe { std::env::remove_var("TESELA_SIN_MEMO_FORMA") };
    p.unwrap()
}

fn din(nombre: &str, elem: i32, rango: usize) -> ValueInfoProto {
    use onnx::proto::tensor_shape_proto::{Dimension, dimension::Value};
    let dim = (0..rango).map(|k| Dimension { value: Some(Value::DimParam(format!("{nombre}_{k}"))), ..Default::default() }).collect();
    ValueInfoProto {
        name: Some(nombre.into()),
        r#type: Some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor { elem_type: Some(elem), shape: Some(TensorShapeProto { dim }) })),
            ..Default::default()
        }),
        ..Default::default()
    }
}
fn cte_i(nombre: &str, forma: &[usize], v: &[i64]) -> TensorProto {
    proto_de(nombre, &Tensor::desde_i64(forma, v).unwrap())
}
fn cte_f(nombre: &str, v: f32) -> TensorProto {
    proto_de(nombre, &Tensor::desde_f32(&[1], &[v]).unwrap())
}
fn valor_f(v: f32) -> AttributeProto {
    at("value", &Tensor::desde_f32(&[1], &[v]).unwrap())
}
fn valor_i(v: i64) -> AttributeProto {
    at("value", &Tensor::desde_i64(&[1], &[v]).unwrap())
}
fn grafo(nodos: Vec<NodeProto>, inits: Vec<TensorProto>, ents: Vec<ValueInfoProto>, sals: &[String]) -> Vec<u8> {
    codificar(
        GraphProto { name: Some("g".into()), node: nodos, initializer: inits, input: ents, output: sals.iter().map(|s| info(s, None)).collect(), ..Default::default() },
        14,
    )
}
fn vaciar() {
    nucleo::vaciar_reserva_tensores();
    rutinas::vaciar_reserva();
}
fn mib(b: usize) -> f64 {
    b as f64 / MIB as f64
}
/// Vivos tras `n` llamadas (sin las salidas) y pico de la peor llamada, sobre lo vivo al empezar.
fn retenido(plan: &Plan, ents: &[(&str, Tensor)], lim: &Limites, n: usize) -> (usize, usize) {
    vaciar();
    let base = VIVOS.load(Relaxed);
    let mut pico = 0;
    for _ in 0..n {
        PICO.store(VIVOS.load(Relaxed), Relaxed);
        let (s, _) = plan.correr_con(ents, None, lim).unwrap();
        pico = pico.max(PICO.load(Relaxed).saturating_sub(base));
        drop(s);
        vaciar();
    }
    (VIVOS.load(Relaxed).saturating_sub(base), pico)
}
fn igual(a: &Tensor, b: &Tensor) -> bool {
    if a.dtype() != b.dtype() || a.forma() != b.forma() {
        return false;
    }
    match a.dtype() {
        DType::F32 => a.f32s().iter().zip(b.f32s()).all(|(x, y)| x.to_bits() == y.to_bits()),
        _ => a.i64s() == b.i64s(),
    }
}
fn s(v: &str) -> String {
    v.to_string()
}

// ------------------------------------------------------------------------------------------------- P1: CacheB

/// G1 (ancla x): t = ConstantOfShape(Shape(x)) * 2, de 256x1024. G2 (anclas x, z): b = Reshape(t, Shape(z)); `n` MatMul
/// leen b como B. La regla ELEM_B solo mira al consumidor DIRECTO de t (un Reshape de otro grupo, no un MatMul): t se
/// memoriza, el Reshape comparte su Arc, y cada MatMul ve la misma B en cada llamada (CacheB la empaqueta por nodo).
fn cacheb_por_otro_grupo(n: usize, via_flatten: bool) -> Vec<u8> {
    let mut nodos = vec![
        nodo("Shape", &["x"], &["sx"], vec![]),
        nodo("ConstantOfShape", &["sx"], &["c"], vec![valor_f(1.0)]),
        nodo("Mul", &["c", "dos"], &["t"], vec![]),
    ];
    if via_flatten {
        nodos.push(nodo("Flatten", &["t"], &["b"], vec![ai("axis", 1)]));
    } else {
        nodos.push(nodo("Shape", &["z"], &["sz"], vec![]));
        nodos.push(nodo("Reshape", &["t", "sz"], &["b"], vec![]));
    }
    let mut sals = Vec::new();
    for i in 0..n {
        let y = format!("y{i}");
        nodos.push(nodo("MatMul", &["a", "b"], &[&y], vec![]));
        sals.push(y);
    }
    let mut ents = vec![din("x", 1, 2), din("a", 1, 2)];
    if !via_flatten {
        ents.push(din("z", 1, 2));
    }
    grafo(nodos, vec![cte_f("dos", 2.0)], ents, &sals)
}

fn p1(via_flatten: bool) {
    let _g = serie();
    for n in [8usize, 24] {
        let b = cacheb_por_otro_grupo(n, via_flatten);
        let mut ents = vec![("x", f(&[128, 128])), ("a", fv(&[4, 128], 0.5))];
        if !via_flatten {
            ents.push(("z", f(&[128, 128])));
        }
        let lim = Limites::default();
        let off = compilar_memo(&b, false);
        let (r_off, _) = retenido(&off, &ents, &lim, 4);
        drop(off);
        let on = compilar_memo(&b, true);
        let (r_on, _) = retenido(&on, &ents, &lim, 4);
        drop(on);
        println!("P1 flatten={via_flatten} n={n} MatMul, B 128x128: retenido sin memo {:.2} MiB, con memo {:.2} MiB", mib(r_off), mib(r_on));
        // Sin la marca hacia atrás cada MatMul empaqueta su copia de B (64 KiB c/u): n x 64 KiB de más.
        assert!(r_on <= r_off + 32 * 1024, "H3: el memo retiene {} B más que sin memo (n={n})", r_on.saturating_sub(r_off));
    }
}

#[test]
fn p1a_cacheb_por_reshape_de_otro_grupo() {
    p1(false);
}

#[test]
fn p1b_cacheb_por_flatten() {
    p1(true);
}

/// t (de 256x1024, G1) entra DIRECTO como B de `n` MatMul seguidos de Relu: la fusión los vuelve `MatMulEpilogo`, que no
/// está en CONSUME_B, y su MatMul interno usa CacheB.
#[test]
fn p1c_cacheb_por_matmul_epilogo() {
    let _g = serie();
    for n in [8usize, 24] {
        let mut nodos = vec![
            nodo("Shape", &["x"], &["sx"], vec![]),
            nodo("ConstantOfShape", &["sx"], &["c"], vec![valor_f(1.0)]),
            nodo("Mul", &["c", "dos"], &["t"], vec![]),
        ];
        let mut sals = Vec::new();
        for i in 0..n {
            nodos.push(nodo("MatMul", &["a", "t"], &[&format!("m{i}")], vec![]));
            nodos.push(nodo("Relu", &[&format!("m{i}")], &[&format!("y{i}")], vec![]));
            sals.push(format!("y{i}"));
        }
        let b = grafo(nodos, vec![cte_f("dos", 2.0)], vec![din("x", 1, 2), din("a", 1, 2)], &sals);
        let ents = [("x", f(&[128, 128])), ("a", fv(&[4, 128], 0.5))];
        let lim = Limites::default();
        let off = compilar_memo(&b, false);
        let (r_off, _) = retenido(&off, &ents, &lim, 4);
        drop(off);
        let on = compilar_memo(&b, true);
        let (r_on, _) = retenido(&on, &ents, &lim, 4);
        drop(on);
        println!("P1c n={n} MatMul+Relu, B 128x128 directa: retenido sin memo {:.2} MiB, con memo {:.2} MiB", mib(r_off), mib(r_on));
        assert!(r_on <= r_off + 32 * 1024, "H3: el memo retiene {} B más que sin memo (n={n})", r_on.saturating_sub(r_off));
    }
}

// ------------------------------------------------------------------------------- P2: lo pendiente de todos los grupos

/// `k` grupos (anclas a_i = Relu^i(x)), cada uno con una externa de `n` f32 que consume un ReduceSum. Cada grupo cabe en
/// TOPE_ENTRADA; lo pendiente se retiene hasta `cerrar`, al final de la llamada, sin un total por llamada.
fn pendientes(k: usize) -> Vec<u8> {
    let mut nodos = vec![nodo("Relu", &["x"], &["a0"], vec![])];
    let mut prev_acc: Option<String> = None;
    for i in 0..k {
        let (a, a1, sh, m, c, r) = (format!("a{i}"), format!("a{}", i + 1), format!("sh{i}"), format!("m{i}"), format!("c{i}"), format!("r{i}"));
        nodos.push(nodo("Relu", &[&a], &[&a1], vec![]));
        nodos.push(nodo("Shape", &[&a1], &[&sh], vec![]));
        nodos.push(nodo("Mul", &[&sh, "n"], &[&m], vec![]));
        nodos.push(nodo("ConstantOfShape", &[&m], &[&c], vec![valor_f(1.0)]));
        nodos.push(nodo("ReduceSum", &[&c], &[&r], vec![ai("keepdims", 0)]));
        let acc = format!("acc{i}");
        match &prev_acc {
            None => nodos.push(nodo("Identity", &[&r], &[&acc], vec![])),
            Some(p) => nodos.push(nodo("Add", &[p, &r], &[&acc], vec![])),
        }
        prev_acc = Some(acc);
    }
    grafo(nodos, vec![cte_i("n", &[1], &[300_000])], vec![din("x", 1, 1)], &[prev_acc.unwrap()])
}

#[test]
fn p2_pendiente_sin_total_por_llamada() {
    let _g = serie();
    let k: usize = std::env::var("TESELA_MEMO_K").ok().and_then(|v| v.parse().ok()).unwrap_or(48);
    let b = pendientes(k);
    let ents = [("x", fv(&[1], 1.0))];
    for m in [None, Some(64usize << 20)] {
        let lim = Limites { memoria: m.map(|v| v as u64), ..Default::default() };
        let off = compilar_memo(&b, false);
        let (_, p_off) = retenido(&off, &ents, &lim, 1);
        drop(off);
        let on = compilar_memo(&b, true);
        let (r_on, p_on) = retenido(&on, &ents, &lim, 2);
        drop(on);
        println!(
            "P2 k={k} grupos de 2 MB f32, M={:?} MiB: pico sin memo {:.1} MiB, con memo {:.1} MiB; retenido con memo {:.1} MiB",
            m.map(|v| v >> 20),
            mib(p_off),
            mib(p_on),
            mib(r_on)
        );
        // Cada grupo cabe en TOPE_ENTRADA pero la suma no: el pico de más debe quedar en el tope de la llamada, min(48, M/16).
        let tope = m.map_or(48 << 20, |v| (v >> 4).min(48 << 20));
        assert!(p_on <= p_off + tope + (4 << 20), "H2: pico con memo {:.1} MiB contra {:.1} sin memo (tope {:.1})", mib(p_on), mib(p_off), mib(tope));
    }
}

// --------------------------------------------------------------------------- P3: claves y formas de rango grande

/// 64 anclas u_j = Reshape(x, unos[R]) (rango R) y `gr` grupos: Concat de 63 escalares Gather(Shape(u_j), 0), uno por
/// subconjunto de 63 o 62 anclas. Cada `abrir` arma una clave de 63·(R+1) usize que se queda en `estados` hasta el final.
fn claves(r: usize, gr: usize) -> Vec<u8> {
    let mut nodos = Vec::new();
    let na = 64usize;
    for j in 0..na {
        nodos.push(nodo("Relu", &["x"], &[&format!("x{j}")], vec![]));
        nodos.push(nodo("Reshape", &[&format!("x{j}"), "unos"], &[&format!("u{j}")], vec![]));
        nodos.push(nodo("Shape", &[&format!("u{j}")], &[&format!("s{j}")], vec![]));
        nodos.push(nodo("Gather", &[&format!("s{j}"), "cero"], &[&format!("g{j}")], vec![]));
        nodos.push(nodo("Unsqueeze", &[&format!("g{j}"), "ejes"], &[&format!("e{j}")], vec![]));
    }
    let mut subs: Vec<Vec<usize>> = (0..na).map(|q| (0..na).filter(|&j| j != q).collect()).collect();
    'f: for p in 0..na {
        for q in p + 1..na {
            if subs.len() >= gr {
                break 'f;
            }
            subs.push((0..na).filter(|&j| j != p && j != q).collect());
        }
    }
    subs.truncate(gr);
    let mut prev: Option<String> = None;
    for (i, sub) in subs.iter().enumerate() {
        let ins: Vec<String> = sub.iter().map(|j| format!("e{j}")).collect();
        let ins: Vec<&str> = ins.iter().map(|v| v.as_str()).collect();
        nodos.push(nodo("Concat", &ins, &[&format!("k{i}")], vec![ai("axis", 0)]));
        nodos.push(nodo("ReduceSum", &[&format!("k{i}")], &[&format!("q{i}")], vec![ai("keepdims", 0)]));
        let acc = format!("acc{i}");
        match &prev {
            None => nodos.push(nodo("Identity", &[&format!("q{i}")], &[&acc], vec![])),
            Some(p) => nodos.push(nodo("Add", &[p, &format!("q{i}")], &[&acc], vec![])),
        }
        prev = Some(acc);
    }
    let mut unos = vec![1i64; r];
    unos[0] = -1;
    grafo(
        nodos,
        vec![cte_i("unos", &[r], &unos), cte_i("cero", &[], &[0]), cte_i("ejes", &[1], &[0])],
        vec![din("x", 1, 1)],
        &[prev.unwrap()],
    )
}

#[test]
fn p3_claves_de_rango_grande() {
    let _g = serie();
    let r: usize = std::env::var("TESELA_MEMO_R").ok().and_then(|v| v.parse().ok()).unwrap_or(1000);
    let gr: usize = std::env::var("TESELA_MEMO_G").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
    let b = claves(r, gr);
    println!("P3 modelo {:.2} MiB", mib(b.len()));
    let ents = [("x", fv(&[1], 1.0))];
    let lim = Limites { memoria: Some(64 << 20), ..Default::default() };
    let off = compilar_memo(&b, false);
    let (_, p_off) = retenido(&off, &ents, &lim, 1);
    drop(off);
    let on = compilar_memo(&b, true);
    let (_, p_on) = retenido(&on, &ents, &lim, 1);
    drop(on);
    println!("P3 R={r} grupos={gr}, M=64 MiB: pico sin memo {:.1} MiB, con memo {:.1} MiB", mib(p_off), mib(p_on));
    // Cada clave mide 63 x (R+1) enteros y vivía en `estados` hasta cerrar: sin tope de rango, R x 504 KiB por grupo.
    assert!(p_on <= p_off + (8 << 20), "H1: pico con memo {:.1} MiB contra {:.1} sin memo", mib(p_on), mib(p_off));
}

// ---------------------------------------------------------------------------------- P4: diferencial de exactitud

struct Rng(u64);
impl Rng {
    fn sig(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn hasta(&mut self, n: usize) -> usize {
        (self.sig() % n as u64) as usize
    }
}

/// Grafo aleatorio de forma sobre x, y y sus Relu (anclas, dos de ellas liberadas pronto). Escalares de Gather(Shape),
/// operaciones binarias recortadas a [-50, 50], salidas directas (i64 y booleanas), por ReduceSum(Range), por
/// ConstantOfShape (f32) y por ScatterND con índices repetidos.
fn aleatorio(semilla: u64) -> Vec<u8> {
    let mut r = Rng(semilla);
    let mut nodos = vec![
        nodo("Relu", &["x"], &["rx"], vec![]),
        nodo("Relu", &["y"], &["ry"], vec![]),
        nodo("Relu", &["rx"], &["rrx"], vec![]),
    ];
    let anclas = ["x", "y", "rx", "ry", "rrx"];
    let mut esc: Vec<String> = Vec::new();
    for (k, a) in anclas.iter().enumerate() {
        nodos.push(nodo("Shape", &[a], &[&format!("sh{k}")], vec![]));
        for d in 0..2 {
            let v = format!("g{k}_{d}");
            nodos.push(nodo("Gather", &[&format!("sh{k}"), &format!("i{d}")], &[&v], vec![]));
            esc.push(v);
        }
    }
    let ops = ["Add", "Sub", "Mul", "Max", "Min", "Where", "Div"];
    for i in 0..40 {
        let (a, b) = (esc[r.hasta(esc.len())].clone(), esc[r.hasta(esc.len())].clone());
        let op = ops[r.hasta(ops.len())];
        let o = format!("o{i}");
        match op {
            "Where" => {
                nodos.push(nodo("Greater", &[&a, &b], &[&format!("gt{i}")], vec![]));
                nodos.push(nodo("Where", &[&format!("gt{i}"), &a, &b], &[&format!("w{i}")], vec![]));
                nodos.push(nodo("Sub", &[&format!("w{i}"), "c1"], &[&format!("p{i}")], vec![]));
            }
            "Div" => {
                nodos.push(nodo("Abs", &[&b], &[&format!("ab{i}")], vec![]));
                nodos.push(nodo("Max", &[&format!("ab{i}"), "c1"], &[&format!("mb{i}")], vec![]));
                nodos.push(nodo("Div", &[&a, &format!("mb{i}")], &[&format!("p{i}")], vec![]));
            }
            _ => nodos.push(nodo(op, &[&a, &b], &[&format!("p{i}")], vec![])),
        }
        nodos.push(nodo("Max", &[&format!("p{i}"), "cm50"], &[&format!("q{i}")], vec![]));
        nodos.push(nodo("Min", &[&format!("q{i}"), "c50"], &[&o], vec![]));
        esc.push(o);
    }
    let mut sals = Vec::new();
    for j in 0..10 {
        let v = esc[r.hasta(esc.len())].clone();
        match r.hasta(5) {
            0 => sals.push(v),
            1 => {
                let w = esc[r.hasta(esc.len())].clone();
                nodos.push(nodo("Greater", &[&v, &w], &[&format!("bo{j}")], vec![]));
                sals.push(format!("bo{j}"));
            }
            2 => {
                nodos.push(nodo("Abs", &[&v], &[&format!("ra{j}")], vec![]));
                nodos.push(nodo("Range", &["c0", &format!("ra{j}"), "c1"], &[&format!("rg{j}")], vec![]));
                nodos.push(nodo("ReduceSum", &[&format!("rg{j}")], &[&format!("rs{j}")], vec![ai("keepdims", 0)]));
                sals.push(format!("rs{j}"));
            }
            3 => {
                nodos.push(nodo("Abs", &[&v], &[&format!("ca{j}")], vec![]));
                nodos.push(nodo("Add", &[&format!("ca{j}"), "c1"], &[&format!("cb{j}")], vec![]));
                nodos.push(nodo("Unsqueeze", &[&format!("cb{j}"), "ejes"], &[&format!("cu{j}")], vec![]));
                nodos.push(nodo("ConstantOfShape", &[&format!("cu{j}")], &[&format!("cf{j}")], vec![valor_f(1.5)]));
                nodos.push(nodo("Relu", &[&format!("cf{j}")], &[&format!("cr{j}")], vec![]));
                sals.push(format!("cr{j}"));
            }
            _ => {
                // ScatterND con índices repetidos ([0], [1], [0]) sobre un vector de largo |v|+3.
                let (u1, u2, u3) = (esc[r.hasta(esc.len())].clone(), esc[r.hasta(esc.len())].clone(), esc[r.hasta(esc.len())].clone());
                nodos.push(nodo("Abs", &[&v], &[&format!("sa{j}")], vec![]));
                nodos.push(nodo("Add", &[&format!("sa{j}"), "c3"], &[&format!("sb{j}")], vec![]));
                nodos.push(nodo("Unsqueeze", &[&format!("sb{j}"), "ejes"], &[&format!("su{j}")], vec![]));
                nodos.push(nodo("ConstantOfShape", &[&format!("su{j}")], &[&format!("sd{j}")], vec![valor_i(7)]));
                for (q, u) in [&u1, &u2, &u3].iter().enumerate() {
                    nodos.push(nodo("Unsqueeze", &[u, "ejes"], &[&format!("su{j}_{q}")], vec![]));
                }
                nodos.push(nodo("Concat", &[&format!("su{j}_0"), &format!("su{j}_1"), &format!("su{j}_2")], &[&format!("sv{j}")], vec![ai("axis", 0)]));
                nodos.push(nodo("ScatterND", &[&format!("sd{j}"), "idx", &format!("sv{j}")], &[&format!("so{j}")], vec![]));
                sals.push(format!("so{j}"));
            }
        }
    }
    sals.sort();
    sals.dedup();
    grafo(
        nodos,
        vec![
            cte_i("i0", &[], &[0]),
            cte_i("i1", &[], &[1]),
            cte_i("c0", &[], &[0]),
            cte_i("c1", &[], &[1]),
            cte_i("c3", &[], &[3]),
            cte_i("c50", &[], &[50]),
            cte_i("cm50", &[], &[-50]),
            cte_i("ejes", &[1], &[0]),
            cte_i("idx", &[3, 1], &[0, 1, 0]),
        ],
        vec![din("x", 1, 2), din("y", 1, 2)],
        &sals,
    )
}

const FORMAS: [[usize; 4]; 5] = [[2, 3, 2, 3], [2, 3, 3, 2], [3, 2, 2, 3], [1, 5, 1, 5], [4, 4, 2, 2]];

#[test]
fn p4_diferencial_aleatorio() {
    let _g = serie();
    let semillas: u64 = std::env::var("TESELA_MEMO_SEMILLAS").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
    let (mut llamadas, mut salidas) = (0usize, 0usize);
    for sem in 0..semillas {
        let b = aleatorio(sem * 7919 + 1);
        let on = compilar_memo(&b, true);
        let off = compilar_memo(&b, false);
        let mut r = Rng(sem + 99);
        for _ in 0..24 {
            let fm = FORMAS[r.hasta(FORMAS.len())];
            let ents = [("x", f(&[fm[0], fm[1]])), ("y", f(&[fm[2], fm[3]]))];
            let a = on.correr(&ents, None);
            let c = off.correr(&ents, None);
            match (a, c) {
                (Ok((a, _)), Ok((c, _))) => {
                    assert_eq!(a.len(), c.len());
                    for ((n1, t1), (_, t2)) in a.iter().zip(&c) {
                        assert!(igual(t1, t2), "semilla {sem} formas {fm:?} salida {n1} difiere");
                        salidas += 1;
                    }
                }
                (Err(e1), Err(_)) => println!("P4 semilla {sem}: ambos Err ({e1})"),
                (a, c) => panic!("semilla {sem} formas {fm:?}: memo {:?} sin memo {:?}", a.err(), c.err()),
            }
            llamadas += 1;
        }
    }
    println!("P4 {semillas} grafos, {llamadas} llamadas, {salidas} salidas idénticas");
}

/// Nodo del grupo que falla con ciertas formas (Reshape a [2, -1] con largo impar) y ScatterND fuera de rango: un Err
/// a mitad del grupo no deja nada guardado y la siguiente llamada sale exacta.
#[test]
fn p4b_fallo_a_mitad_del_grupo() {
    let _g = serie();
    let nodos = vec![
        nodo("Shape", &["x"], &["sx"], vec![]),
        nodo("ConstantOfShape", &["sx"], &["c"], vec![valor_i(3)]),
        nodo("Reshape", &["c", "dosm1"], &["rr"], vec![]),
        nodo("ScatterND", &["c", "idx", "upd"], &["sc"], vec![]),
        nodo("Cast", &["rr"], &["rf"], vec![ai("to", 1)]),
        nodo("Relu", &["rf"], &["out"], vec![]),
    ];
    let b = grafo(
        nodos,
        vec![cte_i("dosm1", &[2], &[2, -1]), cte_i("idx", &[1, 1], &[3]), cte_i("upd", &[1], &[9])],
        vec![din("x", 1, 1)],
        &[s("out"), s("sc")],
    );
    let on = compilar_memo(&b, true);
    let off = compilar_memo(&b, false);
    let mut n_err = 0;
    for n in [4usize, 3, 4, 6, 5, 2, 4, 6, 8, 3, 8] {
        // Reshape a [2, -1] exige n par; ScatterND en el índice 3 exige n > 3.
        let x = f(&[n]);
        let a = on.correr(&[("x", x.clone())], None);
        let c = off.correr(&[("x", x)], None);
        match (a, c) {
            (Ok((a, _)), Ok((c, _))) => assert!(a.iter().zip(&c).all(|(p, q)| igual(&p.1, &q.1)), "n={n}"),
            (Err(_), Err(_)) => n_err += 1,
            (a, c) => panic!("n={n}: memo {:?} sin memo {:?}", a.err(), c.err()),
        }
    }
    println!("P4b 11 llamadas, {n_err} Err en ambos, el resto idéntico");
}

// --------------------------------------------------------------------------------------------- P5: concurrencia

#[test]
fn p5_concurrente_igual_que_sin_memo() {
    let _g = serie();
    let hilos: usize = 4;
    let rondas: usize = std::env::var("TESELA_MEMO_RONDAS").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
    let mut total = 0usize;
    for sem in 0..3u64 {
        let b = aleatorio(sem * 104729 + 5);
        let on = compilar_memo(&b, true);
        let off = compilar_memo(&b, false);
        let esperado: Vec<Result<Vec<(String, Tensor)>, String>> = FORMAS
            .iter()
            .map(|fm| off.correr(&[("x", f(&[fm[0], fm[1]])), ("y", f(&[fm[2], fm[3]]))], None).map(|(s, _)| s).map_err(|e| e.to_string()))
            .collect();
        let cuenta = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for h in 0..hilos {
                let (on, esperado, cuenta) = (&on, &esperado, &cuenta);
                sc.spawn(move || {
                    let mut r = Rng(sem * 31 + h as u64);
                    for _ in 0..rondas {
                        let i = r.hasta(FORMAS.len());
                        let fm = FORMAS[i];
                        let a = on.correr(&[("x", f(&[fm[0], fm[1]])), ("y", f(&[fm[2], fm[3]]))], None);
                        match (&a, &esperado[i]) {
                            (Ok((a, _)), Ok(c)) => {
                                for ((n1, t1), (_, t2)) in a.iter().zip(c) {
                                    assert!(igual(t1, t2), "hilo {h} semilla {sem} formas {fm:?} salida {n1}");
                                }
                            }
                            (Err(_), Err(_)) => {}
                            _ => panic!("hilo {h} semilla {sem}: Ok/Err distinto"),
                        }
                        cuenta.fetch_add(1, Relaxed);
                    }
                });
            }
        });
        total += cuenta.load(Relaxed);
    }
    println!("P5 {hilos} hilos, {total} llamadas concurrentes, todas iguales a sin memo");
}

// ------------------------------------------------------------------------------- P6: M menor no suelta lo ajeno

/// `k` grupos i64 de `n` elementos (cada uno 8n B, contados igual). Llamada 1 sin M: guarda hasta 48 MiB. Llamada 2 con
/// M = 32 MiB (M/16 = 2 MiB) y otras formas: cada grupo pasa de 2 MiB, `valido = false` sin `perm`, `cerrar` vuelve antes
/// del candado y lo retenido por la llamada 1 se queda.
fn grupos_i64(k: usize) -> Vec<u8> {
    let mut nodos = vec![];
    let mut prev: Option<String> = None;
    for i in 0..k {
        let (a, sh, m, c, r) = (format!("a{i}"), format!("sh{i}"), format!("m{i}"), format!("c{i}"), format!("r{i}"));
        let src = if i == 0 { s("x") } else { format!("a{}", i - 1) };
        nodos.push(nodo("Relu", &[&src], &[&a], vec![]));
        nodos.push(nodo("Shape", &[&a], &[&sh], vec![]));
        nodos.push(nodo("Mul", &[&sh, "n"], &[&m], vec![]));
        nodos.push(nodo("ConstantOfShape", &[&m], &[&c], vec![valor_i(1)]));
        nodos.push(nodo("ReduceSum", &[&c], &[&r], vec![ai("keepdims", 0)]));
        let acc = format!("acc{i}");
        match &prev {
            None => nodos.push(nodo("Identity", &[&r], &[&acc], vec![])),
            Some(p) => nodos.push(nodo("Add", &[p, &r], &[&acc], vec![])),
        }
        prev = Some(acc);
    }
    grafo(nodos, vec![cte_i("n", &[1], &[40_000])], vec![din("x", 1, 1)], &[prev.unwrap()])
}

#[test]
fn p6_m_menor_no_suelta_lo_ajeno() {
    let _g = serie();
    let b = grupos_i64(40);
    let on = compilar_memo(&b, true);
    vaciar();
    let base = VIVOS.load(Relaxed);
    // x de largo 2: cada externa 80 000 i64 = 0.61 MiB contados; los 40 grupos caben en 48 MiB.
    let (s1, _) = on.correr_con(&[("x", fv(&[2], 1.0))], None, &Limites::default()).unwrap();
    drop(s1);
    vaciar();
    let r1 = VIVOS.load(Relaxed).saturating_sub(base);
    // x de largo 3 con M = 8 MiB: 120 000 i64 = 0.92 MiB por grupo, más que M/16 (0.5 MiB) y menos que TOPE_ENTRADA.
    let lim = Limites { memoria: Some(8 << 20), ..Default::default() };
    let s2 = on.correr_con(&[("x", fv(&[3], 1.0))], None, &lim);
    let ok2 = s2.is_ok();
    drop(s2);
    vaciar();
    let r2 = VIVOS.load(Relaxed).saturating_sub(base);
    println!("P6 retenido tras llamada sin M {:.1} MiB; tras llamada con M=8 MiB (M/16=0.5 MiB, otra forma, ok={ok2}) {:.1} MiB", mib(r1), mib(r2));
    assert!(ok2, "la llamada con M debe poder correr");
    assert!(r1 > (16 << 20), "la primera llamada debe haber guardado (retenido {:.1} MiB)", mib(r1));
    // H5: aunque esta llamada no guarde nada, no debe dejar retenido más que su tope M/16.
    assert!(r2 <= (1 << 20), "H5: quedan {:.1} MiB retenidos con M = 8 MiB", mib(r2));
}

// ------------------------------------------------------------------------- P8: externas diminutas de rango alto

/// Un grupo (ancla x): c = ConstantOfShape(Shape(x)) de 1 elemento y una cadena r_i = Reshape(r_{i-1}, unos_R) (dos
/// constantes alternas para que ningún pliegue las junte); cada r_i lo lee un Size (fuera del conjunto): externa de 1
/// elemento y rango R. `anotar` cuenta 8 + 64 B; sus dimensiones viven en el montón (forma y strides, 16 B por eje).
fn rango_alto(n: usize, r: usize) -> Vec<u8> {
    let mut nodos = vec![
        nodo("Shape", &["x"], &["sx"], vec![]),
        nodo("ConstantOfShape", &["sx"], &["r0"], vec![valor_i(1)]),
    ];
    let mut prev: Option<String> = None;
    for i in 1..=n {
        let k = if i % 2 == 0 { "unosa" } else { "unosb" };
        nodos.push(nodo("Reshape", &[&format!("r{}", i - 1), k], &[&format!("r{i}")], vec![]));
        nodos.push(nodo("Size", &[&format!("r{i}")], &[&format!("z{i}")], vec![]));
        let acc = format!("acc{i}");
        match &prev {
            None => nodos.push(nodo("Identity", &[&format!("z{i}")], &[&acc], vec![])),
            Some(p) => nodos.push(nodo("Add", &[p, &format!("z{i}")], &[&acc], vec![])),
        }
        prev = Some(acc);
    }
    let mut ua = vec![1i64; r];
    ua[0] = -1;
    let mut ub = vec![1i64; r + 1];
    ub[r] = -1;
    grafo(nodos, vec![cte_i("unosa", &[r], &ua), cte_i("unosb", &[r + 1], &ub)], vec![din("x", 1, 1)], &[prev.unwrap()])
}

#[test]
fn p8_externas_de_rango_alto() {
    let _g = serie();
    let n: usize = std::env::var("TESELA_MEMO_N8").ok().and_then(|v| v.parse().ok()).unwrap_or(1000);
    let r: usize = std::env::var("TESELA_MEMO_R8").ok().and_then(|v| v.parse().ok()).unwrap_or(2000);
    let b = rango_alto(n, r);
    let ents = [("x", fv(&[1], 1.0))];
    let lim = Limites { memoria: Some(64 << 20), ..Default::default() };
    let off = compilar_memo(&b, false);
    let (r_off, p_off) = retenido(&off, &ents, &lim, 2);
    drop(off);
    let on = compilar_memo(&b, true);
    let (r_on, p_on) = retenido(&on, &ents, &lim, 2);
    drop(on);
    println!(
        "P8 {n} externas de 1 elemento y rango {r}, M=64 MiB (M/16=4 MiB): sin memo retenido {:.1} pico {:.1} MiB; con memo retenido {:.1} pico {:.1} MiB",
        mib(r_off), mib(p_off), mib(r_on), mib(p_on)
    );
    // Cada externa pesa 16 B por eje en el montón (32 KiB con R = 2000): contarlo la saca del memo (M/16 = 4 MiB).
    assert!(r_on <= r_off + (4 << 20), "H4: retenido {:.1} MiB contra {:.1} sin memo", mib(r_on), mib(r_off));
}

/// Comprueba que el diferencial ejercita aciertos: lo retenido entre llamadas por el plan con memo (sin salidas).
#[test]
fn p4c_el_diferencial_guarda() {
    let _g = serie();
    let mut con = 0;
    for sem in 0..20u64 {
        let b = aleatorio(sem * 7919 + 1);
        let on = compilar_memo(&b, true);
        let fm = FORMAS[0];
        let ents = [("x", f(&[fm[0], fm[1]])), ("y", f(&[fm[2], fm[3]]))];
        let (r, _) = retenido(&on, &ents, &Limites::default(), 3);
        if r > 0 {
            con += 1;
        }
    }
    println!("P4c {con} de 20 grafos retienen algo entre llamadas");
    assert!(con >= 10, "el diferencial debe ejercitar aciertos: solo {con} de 20 grafos retienen");
}
