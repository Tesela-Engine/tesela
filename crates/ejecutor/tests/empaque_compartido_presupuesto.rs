//! Robustez: el temporal del empaque compartido y el panel del GEMM contra el presupuesto de
//! con un tope M, el pico no pasa de 1.25·M + 4 MiB.
#[path = "plazo_todas_las_operaciones/comun.rs"]
#[allow(dead_code)]
mod comun;

use std::sync::Mutex;
use std::sync::atomic::Ordering::Relaxed;

use comun::*;
use nucleo::Tensor;
use nucleo::presupuesto::Limites;
use onnx::proto::GraphProto;

#[global_allocator]
static ASIGNADOR: Contador = Contador;

static SERIE: Mutex<()> = Mutex::new(());
const MIB: f64 = (1u64 << 20) as f64;

fn grafo(q: &Tensor, k: &Tensor, v: &Tensor) -> Vec<u8> {
    let esc = Tensor::desde_f32(&[], &[0.125]).unwrap();
    let mut g = GraphProto { name: Some("g".into()), ..Default::default() };
    g.input = vec![info("Q", Some(q)), info("K", Some(k)), info("V", Some(v))];
    g.initializer.push(proto_de("esc", &esc));
    g.node = vec![
        nodo("Transpose", &["K"], &["Kt"], vec![ais("perm", &[1, 0])]),
        nodo("MatMul", &["Q", "Kt"], &["S0"], vec![]),
        nodo("Mul", &["S0", "esc"], &["S1"], vec![]),
        nodo("Softmax", &["S1"], &["P"], vec![ai("axis", -1)]),
        nodo("MatMul", &["P", "V"], &["Y"], vec![]),
    ];
    g.output = vec![info("Y", None)];
    codificar(g, 17)
}

/// Pico del montón sobre lo vivo al empezar, con entradas ya armadas.
fn pico(q: &Tensor, k: &Tensor, v: &Tensor, m: u64) -> (usize, Option<String>) {
    let plan = compilar(&grafo(q, k, v), true, 8).unwrap();
    nucleo::vaciar_reserva_tensores();
    rutinas::vaciar_reserva();
    let ents = vec![("Q", q.clone()), ("K", k.clone()), ("V", v.clone())];
    let base = VIVOS.load(Relaxed);
    PICO.store(base, Relaxed);
    let r = plan.correr_con(&ents, None, &Limites { memoria: Some(m), ..Default::default() });
    (PICO.load(Relaxed).saturating_sub(base), r.err().map(|e| e.to_string()))
}

/// Con tope M, el pico no pasa de 1.25·M + holgura fija (4 MiB en `hostiles_no_pasan_de_1_25_veces_el_tope`).
#[test]
fn k_y_v_compartidas_no_escapan_del_presupuesto() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    if std::env::var_os("TESELA_EMPAQUE_RAPIDO").is_some() {
        return;
    }
    // (lote, m, n, dh, dv, M): K y V son 2D (broadcast contra Q): el empaque las repite por cada elemento del lote
    let casos: [(usize, usize, usize, usize, usize, u64); 3] = [
        (1024, 9, 480, 2, 2, 2 << 20),
        (1024, 1024, 64, 12, 2, 64 << 20),
        (512, 18, 480, 2, 2, 8 << 20),
    ];
    let mut fallos = Vec::new();
    for (l, m, n, dh, dv, tope) in casos {
        let (q, k, v) = (f(&[l, m, dh]), f(&[n, dh]), f(&[n, dv]));
        let cota = (tope as f64 * 1.25) as usize + (4 << 20);
        let vivas_bytes = (q.f32s().len() + k.f32s().len() + v.f32s().len()) * 4;
        let (p1, e1) = pico(&q, &k, &v, tope);
        eprintln!(
            "L{l} m{m} n{n} dh{dh} dv{dv} M {:.1} MiB, cota {:.1}, entradas {:.2} MiB | pico {:.1} MiB ({e1:?})",
            tope as f64 / MIB, cota as f64 / MIB, vivas_bytes as f64 / MIB, p1 as f64 / MIB
        );
        if p1 > cota {
            fallos.push(format!("L{l} m{m} n{n}: {:.1} MiB > {:.1}", p1 as f64 / MIB, cota as f64 / MIB));
        }
    }
    assert!(fallos.is_empty(), "pasan de 1.25 × M + 4 MiB: {fallos:?}");
}

/// `gemm.rs:714` (`empaq.resize(k·nr)`), de antes: el búfer del panel crece con k, fuera del presupuesto y sin ser falible.
#[test]
fn empaq_del_panel_contra_el_presupuesto() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    if std::env::var_os("TESELA_EMPAQUE_RAPIDO").is_some() {
        return;
    }
    let k = 1usize << 22;
    let (a, b) = (fv(&[1, k], 0.5), fv(&[k, 2], 0.25));
    let tope: u64 = 128 << 20;
    let cota = (tope as f64 * 1.25) as usize + (4 << 20);
    let bytes = modelo("MatMul", 13, &[Ent::Run(a.clone()), Ent::Run(b.clone())], 1, vec![]);
    let plan = compilar(&bytes, true, 8).unwrap();
    let ents = vec![("e0", a), ("e1", b)];
    let base = VIVOS.load(Relaxed);
    PICO.store(base, Relaxed);
    let r = plan.correr_con(&ents, None, &Limites { memoria: Some(tope), ..Default::default() });
    let p = PICO.load(Relaxed).saturating_sub(base);
    eprintln!("MatMul 1 x 2^22 x 2: M {:.0} MiB, cota {:.0}, pico {:.1} MiB, {:?}", tope as f64 / MIB, cota as f64 / MIB, p as f64 / MIB, r.err().map(|e| e.to_string()));
    assert!(p <= cota, "pico {:.1} MiB", p as f64 / MIB);
}
