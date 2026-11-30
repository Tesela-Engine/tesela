//! Robustez: lo que la ruta por tesela reserva cuando el temporal del empaque no cabe en el presupuesto.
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

struct Medida {
    sobre_entradas: usize,
    entradas: usize,
    err: Option<String>,
}

fn medir(fq: &[usize], fk: &[usize], fv: &[usize], m: u64, hilos: usize) -> Medida {
    let (q, k, v) = (f(fq), f(fk), f(fv));
    let plan = compilar(&grafo(&q, &k, &v), true, hilos).unwrap();
    nucleo::vaciar_reserva_tensores();
    rutinas::vaciar_reserva();
    let entradas = (q.f32s().len() + k.f32s().len() + v.f32s().len()) * 4;
    let ents = vec![("Q", q), ("K", k), ("V", v)];
    let base = VIVOS.load(Relaxed);
    PICO.store(base, Relaxed);
    let r = plan.correr_con(&ents, None, &Limites { memoria: Some(m), ..Default::default() });
    Medida { sobre_entradas: PICO.load(Relaxed).saturating_sub(base), entradas, err: r.err().map(|e| e.to_string()) }
}

/// Pico <= 1.25·M + 4 MiB con las entradas dentro (M las cuenta). `empaque_compartido_presupuesto.rs` mide desde después de las entradas.
#[test]
fn la_ruta_por_tesela_contra_el_presupuesto() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    // (m, n, dh, dv, M extra sobre entradas, hilos)
    let casos: [(usize, usize, usize, usize, u64, usize, &str); 9] = [
        (1366, 3072, 2, 2, 192 << 10, 8, "dh chico, el empaque (418 KiB) no cabe"),
        (1366, 3072, 2, 2, 1 << 20, 8, "dh chico, el empaque cabe"),
        (1366, 3072, 1024, 2, 1 << 20, 8, "dh 1024, el empaque (12.7 MiB) no cabe"),
        (1366, 3072, 1024, 2, 16 << 20, 8, "dh 1024, el empaque cabe"),
        (1366, 3072, 8192, 2, 2 << 20, 8, "dh 8192, empaque > 64 MiB"),
        (1366, 3072, 8192, 2, 2 << 20, 24, "dh 8192, 24 hilos"),
        (128, 65536, 2, 2, 2 << 20, 8, "n 65536, el empaque (8.5 MiB) no cabe"),
        (128, 65536, 2, 2, 24 << 20, 8, "n 65536, el empaque cabe"),
        (1366, 3072, 2, 2, 192 << 10, 24, "dh chico, 24 hilos, el empaque no cabe"),
    ];
    let mut fallos = Vec::new();
    let mut picos = Vec::new();
    for (m, n, dh, dv, extra, hilos, que) in casos {
        let (fq, fk, fv) = (vec![m, dh], vec![n, dh], vec![n, dv]);
        let ent = ((m * dh + n * dh + n * dv) * 4) as u64;
        let tope = ent + extra;
        // base generosa: 4 MiB + el scratch fijo por hilo de la tesela (768 KiB de S y P, más t·dv)
        let cota = (tope as f64 * 1.25) as usize + (4 << 20) + hilos * (768 * 1024 + 128 * dv * 4);
        let d = medir(&fq, &fk, &fv, tope, hilos);
        let real = d.sobre_entradas + d.entradas;
        eprintln!(
            "{que}: M {:.2} MiB, cota {:.2}, entradas {:.2}, pico real {:.2}, sobre entradas {:.2} MiB ({:?})",
            tope as f64 / MIB,
            cota as f64 / MIB,
            d.entradas as f64 / MIB,
            real as f64 / MIB,
            d.sobre_entradas as f64 / MIB,
            d.err
        );
        picos.push(d.sobre_entradas);
        if let Some(e) = &d.err { assert!(e.contains("presupuesto"), "{que}: {e}"); }
        if real > cota {
            fallos.push(format!("{que}: {:.2} MiB > {:.2}", real as f64 / MIB, cota as f64 / MIB));
        }
    }
    for (a, b) in [(0, 1), (6, 7)] {
        if picos[a] > picos[b] {
            fallos.push(format!("caso {a}: con menos presupuesto el pico SUBE: {:.2} MiB > {:.2} MiB", picos[a] as f64 / MIB, picos[b] as f64 / MIB));
        }
    }
    assert!(fallos.is_empty(), "pasan de 1.25 × M + 4 MiB + scratch por hilo: {fallos:?}");
}

fn corrida(bytes: &[u8], ents: Vec<(&str, Tensor)>, tope: u64) -> (usize, usize, Option<String>) {
    let plan = compilar(bytes, true, 8).unwrap();
    nucleo::vaciar_reserva_tensores();
    rutinas::vaciar_reserva();
    let entradas: usize = ents.iter().map(|(_, t)| t.f32s().len() * 4).sum();
    let base = VIVOS.load(Relaxed);
    PICO.store(base, Relaxed);
    let r = plan.correr_con(&ents, None, &Limites { memoria: Some(tope), ..Default::default() });
    (PICO.load(Relaxed).saturating_sub(base), entradas, r.err().map(|e| e.to_string()))
}

/// Vecinos del panel recién contado en `ConvGemm`: `cols` (ow·k), `c` y `wt`, todos fuera del presupuesto.
#[test]
fn conv_gemm_contra_el_presupuesto() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let (x, w) = (f(&[1, 1, 1, 65536]), f(&[4, 1, 1, 1024]));
    let bytes = modelo("Conv", 17, &[Ent::Run(x.clone()), Ent::Cte(w)], 1, vec![ais("kernel_shape", &[1, 1024]), ais("strides", &[1, 1])]);
    let tope: u64 = 8 << 20;
    let cota = (tope as f64 * 1.25) as usize + (4 << 20);
    let (p, ent, e) = corrida(&bytes, vec![("e0", x)], tope);
    eprintln!("ConvGemm: M {:.1} MiB, cota {:.1}, entradas {:.2}, pico sobre entradas {:.1} MiB ({e:?})", tope as f64 / MIB, cota as f64 / MIB, ent as f64 / MIB, p as f64 / MIB);
    assert!(p + ent <= cota, "pico {:.1} MiB > {:.1}", (p + ent) as f64 / MIB, cota as f64 / MIB);
}

/// `GemmRapida` con transB y B sin empaquetar: `vec![0.0; k·n]` junto al panel contado, fuera del presupuesto.
#[test]
fn gemm_trans_b_contra_el_presupuesto() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let (k, n) = (8192usize, 4096usize);
    let (a, b) = (fv(&[1, k], 0.5), fv(&[n, k], 0.25));
    let bytes = modelo("Gemm", 13, &[Ent::Run(a.clone()), Ent::Run(b.clone())], 1, vec![ai("transB", 1)]);
    let tope: u64 = ((k * n + k) * 4) as u64 + (8 << 20);
    let cota = (tope as f64 * 1.25) as usize + (4 << 20);
    let (p, ent, e) = corrida(&bytes, vec![("e0", a), ("e1", b)], tope);
    eprintln!("Gemm transB: M {:.1} MiB, cota {:.1}, entradas {:.1}, pico real {:.1} MiB ({e:?})", tope as f64 / MIB, cota as f64 / MIB, ent as f64 / MIB, (p + ent) as f64 / MIB);
    assert!(p + ent <= cota, "pico {:.1} MiB > {:.1}", (p + ent) as f64 / MIB, cota as f64 / MIB);
}
