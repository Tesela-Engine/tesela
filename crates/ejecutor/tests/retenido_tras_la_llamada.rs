//! lo que SOBREVIVE a la llamada del ejecutor general. Otras pruebas miden lo que una llamada
//! reserva; aquí, lo que queda vivo después, fuera de las dos reservas de búferes (que ya tienen su tope).
//!
//! El asignador cuenta todo el montón del proceso: las pruebas de este binario van en serie (`SERIE`).
#[path = "plazo_todas_las_operaciones/comun.rs"]
#[allow(dead_code)]
mod comun;

use std::sync::Mutex;
use std::sync::atomic::Ordering::Relaxed;

use comun::*;
use ejecutor::Plan;
use nucleo::Tensor;
use nucleo::presupuesto::Limites;

#[global_allocator]
static ASIGNADOR: Contador = Contador;

static SERIE: Mutex<()> = Mutex::new(());

const MIB: usize = 1 << 20;

fn vivos() -> usize {
    VIVOS.load(Relaxed)
}

fn vaciar_reservas() {
    nucleo::vaciar_reserva_tensores();
    rutinas::vaciar_reserva();
}

/// Corre el plan con `ents`, suelta entradas y salidas y devuelve lo que quedó vivo sobre `base`, sin las reservas.
fn retenido_tras(plan: &Plan, ents: Vec<(&str, Tensor)>, lim: &Limites, base: usize) -> usize {
    let r = plan.correr_con(&ents, None, lim);
    drop(ents);
    let (sal, _) = r.unwrap();
    drop(sal);
    vaciar_reservas();
    vivos().saturating_sub(base)
}

fn mib(b: usize) -> f64 {
    b as f64 / MIB as f64
}

/// Secuencia [grande, 10 chicas, formas distintas] sobre un plan; devuelve (retenido tras la grande, máximo tras las
/// chicas, máximo tras las formas distintas). `armar(i)` da las entradas de la llamada `i` (0 = la grande).
fn secuencia(plan: &Plan, lim: &Limites, armar: &dyn Fn(usize) -> Vec<(&'static str, Tensor)>, distintas: usize) -> (usize, usize, usize) {
    // una llamada chica antes de la base: lo fijo por plan (empaquetados de la primera vez, scratch fijo) va a la base
    let _ = retenido_tras(plan, armar(1), lim, 0);
    let base = vivos();
    let grande = retenido_tras(plan, armar(0), lim, base);
    let chicas = (1..=10).map(|i| retenido_tras(plan, armar(i), lim, base)).max().unwrap_or(0);
    let formas = (11..11 + distintas).map(|i| retenido_tras(plan, armar(i), lim, base)).max().unwrap_or(0);
    (grande, chicas, formas)
}

/// el MatMul guarda un clon de la última `B` de 2D para empaquetarla la segunda vez que llegue la misma.
/// Con una `B` de activación (una entrada o un valor intermedio), ese clon mantiene vivo su búfer después de la llamada.
#[test]
fn matmul_con_b_de_activacion_no_retiene_la_b() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = modelo("MatMul", 13, &[Ent::Run(f(&[4, 64])), Ent::Run(f(&[64, 64]))], 1, vec![]);
    let plan = compilar(&bytes, true, 4).unwrap();
    let lim = Limites::default();
    // grande: B de 1024 x 8192 (32 MiB); chicas y distintas: B de 64 x (64 + 16 i)
    let armar = |i: usize| -> Vec<(&'static str, Tensor)> {
        let (k, n) = if i == 0 { (1024, 8192) } else { (64, 64 + 16 * i) };
        vec![("e0", f(&[4, k])), ("e1", f(&[k, n]))]
    };
    let (g, c, d) = secuencia(&plan, &lim, &armar, 50);
    eprintln!("matmul B activación: tras la grande {:.2} MiB, tras chicas {:.2}, tras distintas {:.2}", mib(g), mib(c), mib(d));
    assert!(g <= MIB, "tras la llamada grande quedaron {:.1} MiB vivos fuera de las reservas (la B de 32 MiB)", mib(g));
}

/// la fila de ceros de la depthwise 3x3 rápida es un búfer por hilo que crece con el ancho de la
/// entrada (w·16 f32) en cada hilo del pool que corre una banda, y no se suelta nunca.
#[test]
fn depthwise_ancha_no_deja_filas_de_ceros_en_los_hilos() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let c = 128usize;
    let bytes = modelo("Conv", 13, &[Ent::Run(f(&[1, c, 8, 64])), Ent::Cte(f(&[c, 1, 3, 3]))], 1, vec![ais("pads", &[1, 1, 1, 1]), ai("group", c as i64)]);
    let plan = compilar(&bytes, true, 8).unwrap();
    let lim = Limites::default();
    // grande: 1 x 128 x 8 x 65536 (256 MiB de entrada; fila de ceros de 4 MiB por hilo)
    let armar = move |i: usize| -> Vec<(&'static str, Tensor)> {
        let w = if i == 0 { 1 << 16 } else { 64 + 8 * i };
        vec![("e0", f(&[1, c, 8, w]))]
    };
    let (g, ch, d) = secuencia(&plan, &lim, &armar, 50);
    eprintln!("dw3: tras la grande {:.2} MiB, tras chicas {:.2}, tras distintas {:.2}", mib(g), mib(ch), mib(d));
    assert!(g <= MIB, "tras la depthwise ancha quedaron {:.1} MiB en filas de ceros de los hilos", mib(g));
}

fn plan_bf16(bytes: &[u8], hilos: usize) -> Plan {
    let lim = onnx::Limites { max_bytes: 1 << 30, max_memoria: 4 << 30, ..Default::default() };
    let m = onnx::cargar_bytes(bytes, &lim).unwrap();
    Plan::desde_modelo_rapido_prec(&m, &ops_ref::Registro::referencia(), hilos, rutinas::Precision::Bf16).unwrap()
}

/// la A convertida a bf16 de un MatMul de pesos constantes es un búfer del hilo que crece con
/// la entrada (2 B por elemento de A) y no se suelta.
#[test]
fn matmul_bf16_no_retiene_la_a_convertida() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    if !rutinas::hay_bf16() {
        eprintln!("sin AVX512_BF16: se salta");
        return;
    }
    let bytes = modelo("MatMul", 13, &[Ent::Run(f(&[4, 256])), Ent::Cte(f(&[256, 256]))], 1, vec![]);
    let plan = plan_bf16(&bytes, 4);
    // con un tope de memoria M, lo que un hilo retiene tras la llamada no pasa de M/16
    let lim = Limites { memoria: Some(256 << 20), ..Default::default() };
    // grande: A de 65536 x 256 (64 MiB; 32 MiB en bf16)
    let armar = |i: usize| -> Vec<(&'static str, Tensor)> {
        let m = if i == 0 { 1 << 16 } else { 4 + i };
        vec![("e0", f(&[m, 256]))]
    };
    let (g, c, d) = secuencia(&plan, &lim, &armar, 50);
    eprintln!("bf16 AESC: tras la grande {:.2} MiB, tras chicas {:.2}, tras distintas {:.2}", mib(g), mib(c), mib(d));
    assert!(g <= MIB, "tras el MatMul bf16 grande quedaron {:.1} MiB (la A convertida)", mib(g));
}

/// Hipótesis 1: 300 llamadas con formas distintas (Conv densa + depthwise + MatMul de pesos) no hacen crecer lo retenido
/// fuera de las reservas.
#[test]
fn formas_distintas_no_crecen_lo_retenido() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let c = 32usize;
    let g = {
        use onnx::proto::*;
        let mut g = GraphProto { name: Some("g".into()), ..Default::default() };
        g.node.push(nodo("Conv", &["x", "w1"], &["a"], vec![ais("pads", &[1, 1, 1, 1])]));
        g.node.push(nodo("Relu", &["a"], &["b"], vec![]));
        g.node.push(nodo("Conv", &["b", "w2"], &["c"], vec![ais("pads", &[1, 1, 1, 1]), ai("group", c as i64)]));
        g.node.push(nodo("Transpose", &["c"], &["d"], vec![ais("perm", &[0, 2, 3, 1])]));
        g.node.push(nodo("MatMul", &["d", "w3"], &["y"], vec![]));
        g.input.push(info("x", Some(&f(&[1, c, 8, 8]))));
        g.initializer.push(proto_de("w1", &f(&[c, c, 3, 3])));
        g.initializer.push(proto_de("w2", &f(&[c, 1, 3, 3])));
        g.initializer.push(proto_de("w3", &f(&[c, 64])));
        g.output.push(info("y", None));
        g
    };
    let bytes = codificar(g, 13);
    let plan = compilar(&bytes, true, 8).unwrap();
    let lim = Limites::default();
    let _ = retenido_tras(&plan, vec![("x", f(&[1, c, 8, 8]))], &lim, 0);
    let base = vivos();
    let mut maximo = 0usize;
    let mut ultimo = 0usize;
    for i in 0..300usize {
        let (h, w) = (8 + i % 17, 8 + (i * 7) % 61);
        ultimo = retenido_tras(&plan, vec![("x", f(&[1, c, h, w]))], &lim, base);
        maximo = maximo.max(ultimo);
    }
    eprintln!("300 formas: máximo {:.3} MiB, último {:.3} MiB", mib(maximo), mib(ultimo));
    assert!(maximo <= MIB, "300 formas distintas dejaron hasta {:.2} MiB retenidos", mib(maximo));
}
