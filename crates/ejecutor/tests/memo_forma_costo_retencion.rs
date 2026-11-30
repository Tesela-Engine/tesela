//! Pruebas de robustez de memo_forma: costo de compilar, retención contra el tope de
//! memoria, `trivial` por clave e hipótesis del Err/Ok según el estado.
#[path = "plazo_todas_las_operaciones/comun.rs"]
#[allow(dead_code)]
mod comun;

use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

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

fn compilar_memo(bytes: &[u8], rapida: bool, hilos: usize, memo: bool) -> Plan {
    // SAFETY: las pruebas van en serie (SERIE) y nadie más lee el entorno a la vez.
    unsafe {
        if memo {
            std::env::remove_var("TESELA_SIN_MEMO_FORMA");
        } else {
            std::env::set_var("TESELA_SIN_MEMO_FORMA", "1");
        }
    }
    let p = compilar(bytes, rapida, hilos);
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

fn cte_i(nombre: &str, v: &[i64]) -> TensorProto {
    proto_de(nombre, &Tensor::desde_i64(&[v.len()], v).unwrap())
}

fn cte_f(nombre: &str, v: f32) -> TensorProto {
    proto_de(nombre, &Tensor::desde_f32(&[1], &[v]).unwrap())
}

fn valor(v: f32) -> AttributeProto {
    at("value", &Tensor::desde_f32(&[1], &[v]).unwrap())
}

fn salida(n: &str) -> ValueInfoProto {
    info(n, None)
}

fn grafo(nodos: Vec<NodeProto>, inits: Vec<TensorProto>, ents: Vec<ValueInfoProto>, sals: &[&str]) -> Vec<u8> {
    codificar(
        GraphProto { name: Some("g".into()), node: nodos, initializer: inits, input: ents, output: sals.iter().map(|s| salida(s)).collect(), ..Default::default() },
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

// ---------------------------------------------------------------------------------------------- recursos

/// Cadena i64 de `m` nodos que solo depende de Shape(x): UN componente, una salida externa.
fn cadena(m: usize) -> Vec<u8> {
    let mut nodos = vec![nodo("Shape", &["x"], &["v0"], vec![]), nodo("Add", &["v0", "uno"], &["v1"], vec![])];
    for i in 2..m {
        let (a, b, c) = (format!("v{}", i - 1), format!("v{}", i - 2), format!("v{i}"));
        nodos.push(nodo("Add", &[&a, &b], &[&c], vec![]));
    }
    let ult = format!("v{}", m - 1);
    grafo(nodos, vec![cte_i("uno", &[1])], vec![din("x", 1, 2)], &[&ult])
}

/// Costo de compilar un componente grande: `consumo_fuera` es O(miembros x nodos x miembros) y no mira plazo.
#[test]
fn a1_compilar_componente_grande_es_cubico() {
    let _g = serie();
    let mut ult = (0.0, 0.0);
    let sizes: Vec<usize> = std::env::var("TESELA_MEMO_TAMANOS").ok().map(|s| s.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![2000, 8000]);
    for m in sizes {
        let b = cadena(m);
        let t = Instant::now();
        let p0 = compilar_memo(&b, true, 1, false);
        let off = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let p1 = compilar_memo(&b, true, 1, true);
        let on = t.elapsed().as_secs_f64();
        println!("A1 m={m} nodos={} archivo={:.2} MiB compilar sin memo {off:.3} s, con memo {on:.3} s", p1.grafo.nodos.len(), mib(b.len()));
        drop((p0, p1));
        ult = (off, on);
    }
    assert!(ult.1 < 3.0 * ult.0 + 1.0 * f64::from(entorno::saneado::HOLGURA_RELOJ), "la memo domina la compilación: {:.3} s contra {:.3} s", ult.1, ult.0);
}

/// La `B` memorizada llega con el mismo Arc en cada llamada y activa CacheB en cada MatMul: copias empaquetadas por nodo,
/// fuera de TOPE_TOTAL y del presupuesto.
fn b_memorizada(n: usize) -> Vec<u8> {
    let mut nodos = vec![
        nodo("Shape", &["x"], &["s"], vec![]),
        nodo("ConstantOfShape", &["s"], &["c"], vec![valor(1.0)]),
        nodo("Mul", &["c", "dos"], &["b"], vec![]),
    ];
    let mut sals = Vec::new();
    for i in 0..n {
        let y = format!("y{i}");
        nodos.push(nodo("MatMul", &["a", "b"], &[&y], vec![]));
        sals.push(y);
    }
    let s: Vec<&str> = sals.iter().map(|x| x.as_str()).collect();
    grafo(nodos, vec![cte_f("dos", 2.0)], vec![din("x", 1, 2), din("a", 1, 2)], &s)
}

fn retenido_tras_llamadas(plan: &Plan, ents: &[(&str, Tensor)], lim: &Limites, n: usize) -> (usize, usize) {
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

#[test]
fn a2_cacheb_con_b_memorizada_retiene_por_nodo() {
    let _g = serie();
    let n = 32;
    let b = b_memorizada(n);
    let x = f(&[256, 2048]);
    let a = fv(&[4, 256], 0.5);
    let ents = [("x", x), ("a", a)];
    let lim = Limites { memoria: Some(16 << 20), ..Default::default() };
    let off = compilar_memo(&b, true, 1, false);
    let (ret_off, _) = retenido_tras_llamadas(&off, &ents, &lim, 4);
    drop(off);
    let on = compilar_memo(&b, true, 1, true);
    let (ret_on, _) = retenido_tras_llamadas(&on, &ents, &lim, 4);
    println!("A2 {n} MatMul, B 256x2048, M=16 MiB: retenido sin memo {:.2} MiB, con memo {:.2} MiB ", mib(ret_off), mib(ret_on));
    assert!(ret_on <= 16 * MIB, "se promete <= 16 MiB por plan y quedan {:.1} MiB", mib(ret_on));
}

/// K componentes de 1 MiB, en serie: nunca hay más de ~5 MiB contados vivos.
fn k_comps(k: usize) -> Vec<u8> {
    let mut nodos = Vec::new();
    let mut inits = vec![];
    let mut prev = "x".to_string();
    for i in 0..k {
        let (s, c, d, y, z, u) = (format!("s{i}"), format!("c{i}"), format!("d{i}"), format!("y{i}"), format!("z{i}"), format!("u{i}"));
        inits.push(cte_f(&u, i as f32 + 1.0));
        nodos.push(nodo("Shape", &["x"], &[&s], vec![]));
        nodos.push(nodo("ConstantOfShape", &[&s], &[&c], vec![valor(1.0)]));
        nodos.push(nodo("Add", &[&c, &u], &[&d], vec![]));
        nodos.push(nodo("Add", &[&prev, &d], &[&y], vec![]));
        nodos.push(nodo("Transpose", &[&y], &[&z], vec![ais("perm", &[1, 0])]));
        nodos.push(nodo("Transpose", &[&z], &[&format!("t{i}")], vec![ais("perm", &[1, 0])]));
        prev = format!("t{i}");
    }
    grafo(nodos, inits, vec![din("x", 1, 2)], &[&prev])
}

#[test]
fn a3_retenido_y_pico_contra_el_tope_de_memoria() {
    let _g = serie();
    let k = 8;
    let b = k_comps(k);
    let x = fv(&[512, 512], 1.0); // 1 MiB
    let ents = [("x", x)];
    let off = compilar_memo(&b, true, 1, false);
    let mut m = 6 * MIB;
    while off.correr_con(&ents, None, &Limites { memoria: Some(m as u64), ..Default::default() }).is_err() {
        m += MIB / 2;
    }
    let lim = Limites { memoria: Some(m as u64), ..Default::default() };
    let (ret_off, pico_off) = retenido_tras_llamadas(&off, &ents, &lim, 2);
    drop(off);
    let on = compilar_memo(&b, true, 1, true);
    let (ret_on, pico_on) = retenido_tras_llamadas(&on, &ents, &lim, 2);
    println!(
        "A3 {k} componentes de 1 MiB, M={:.1} MiB: sin memo retenido {:.2} pico {:.2}; con memo retenido {:.2} pico {:.2} MiB (M/16={:.2}, 1.25M={:.2})",
        mib(m),
        mib(ret_off),
        mib(pico_off),
        mib(ret_on),
        mib(pico_on),
        mib(m / 16),
        mib(m + m / 4)
    );
    assert!(ret_on <= m / 16, "retenido {:.2} MiB con M={:.1} MiB", mib(ret_on), mib(m));
}

/// Pico (sobre lo vivo antes) de UNA llamada: un acierto no recalcula el componente y no pasa de unos KiB; un fallo
/// materializa varias copias de 0.5 MiB.
fn pico_llamada(plan: &Plan, ents: &[(&str, Tensor)]) -> usize {
    vaciar();
    let base = VIVOS.load(Relaxed);
    PICO.store(base, Relaxed);
    let (s, _) = plan.correr(ents, None).unwrap();
    let pico = PICO.load(Relaxed).saturating_sub(base);
    drop(s);
    vaciar();
    pico
}

/// Una llamada chica no debe apagar la memoria de las formas grandes.
#[test]
fn a4_una_llamada_chica_apaga_el_componente_para_siempre() {
    let _g = serie();
    let b = grafo(
        vec![
            nodo("Shape", &["x"], &["s"], vec![]),
            nodo("ConstantOfShape", &["s"], &["c"], vec![valor(1.0)]),
            nodo("Add", &["c", "uno"], &["c2"], vec![]),
            nodo("Mul", &["c2", "dos"], &["c3"], vec![]),
        ],
        vec![cte_f("uno", 1.0), cte_f("dos", 2.0)],
        vec![din("x", 1, 2)],
        &["c3"],
    );
    let grande = [("x", f(&[512, 256]))];
    let chica = [("x", f(&[1, 1]))];
    let p = compilar_memo(&b, true, 1, true);
    for _ in 0..3 {
        p.correr(&grande, None).unwrap();
    }
    let acierto = pico_llamada(&p, &grande);
    p.correr(&chica, None).unwrap();
    // Hay una entrada por grupo y lo «trivial» se decide por tiempo (5 us): en una máquina cargada la chica puede desplazar a
    // la grande. Eso cuesta UN fallo; lo que no debe pasar es que el grupo quede apagado, así que la segunda grande acierta.
    p.correr(&grande, None).unwrap();
    let tras = pico_llamada(&p, &grande);
    println!("A4 pico de una llamada grande: acierto {acierto} B, tras la chica {tras} B");
    assert!(acierto < 128 << 10, "la llamada grande ya cebada debía ser un acierto: pico {acierto} B");
    assert!(tras < 128 << 10, "la memoria quedó apagada tras una llamada de 1x1: pico {tras} B");
}

/// Con un tope que el fallo no pasa, el acierto sí: el error depende del estado de la memoria (Info).
#[test]
fn a5_resultado_err_u_ok_segun_el_estado() {
    let _g = serie();
    let b = grafo(
        vec![
            nodo("Shape", &["x"], &["s"], vec![]),
            nodo("ConstantOfShape", &["s"], &["c"], vec![valor(1.0)]),
            nodo("Concat", &["c", "c"], &["d"], vec![ai("axis", 0)]),
            nodo("Slice", &["d", "ini", "fin", "eje"], &["r"], vec![]),
            nodo("Add", &["q", "r"], &["y"], vec![]),
        ],
        vec![cte_i("ini", &[0]), cte_i("fin", &[4]), cte_i("eje", &[0])],
        vec![din("x", 1, 1), din("q", 1, 1)],
        &["y"],
    );
    let x = f(&[1 << 20]); // el Shape solo lee la forma; la entrada cuenta igual
    let ents = [("x", x), ("q", f(&[4]))];
    let tight = Limites { memoria: Some(6 * MIB as u64), ..Default::default() };
    let p = compilar_memo(&b, true, 1, true);
    let fresco = p.correr_con(&ents, None, &tight).is_ok();
    p.correr_con(&ents, None, &Limites::default()).unwrap();
    let cebado = p.correr_con(&ents, None, &tight).is_ok();
    println!("A5 con M tope: plan fresco ok={fresco}, tras cebar ok={cebado}");
    // Con M justo un plan fresco puede dar Err y uno cebado Ok. Solo se fija que cebar no empeora.
    assert!(cebado || !fresco, "cebar el memo no debe volver fallida una llamada que antes pasaba");
}


/// El tope M/16 no apaga la memoria cuando M sobra, y una salida grande que NO es B de un MatMul sí se memoriza.
#[test]
fn a6_con_m_holgado_sigue_memorizando() {
    let _g = serie();
    let b = grafo(
        vec![
            nodo("Shape", &["x"], &["s"], vec![]),
            nodo("ConstantOfShape", &["s"], &["c"], vec![valor(1.0)]),
            nodo("Add", &["c", "uno"], &["c2"], vec![]),
            nodo("Mul", &["c2", "dos"], &["c3"], vec![]),
            nodo("Add", &["x", "c3"], &["y"], vec![]),
        ],
        vec![cte_f("uno", 1.0), cte_f("dos", 2.0)],
        vec![din("x", 1, 2)],
        &["y"],
    );
    let ents = [("x", f(&[512, 256]))];
    let lim = Limites { memoria: Some(256 << 20), ..Default::default() };
    let p = compilar_memo(&b, true, 1, true);
    for _ in 0..3 {
        p.correr_con(&ents, None, &lim).unwrap();
    }
    vaciar();
    let base = VIVOS.load(Relaxed);
    PICO.store(base, Relaxed);
    let (s, _) = p.correr_con(&ents, None, &lim).unwrap();
    let pico = PICO.load(Relaxed).saturating_sub(base);
    drop(s);
    // Sin acierto el pico pasaría de 1 MiB (c, c2, c3 de 0.5 MiB); con acierto solo está la salida y c3 compartido.
    assert!(pico < 1100 << 10, "no hubo acierto con M holgado: pico {pico} B");
}
