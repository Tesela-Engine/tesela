//! los restos de plazo. TopK con k = n ordenaba una fila entera sin mirar
//! el plazo (unos 110 s sobre el tope por tensor), NonZero recorría la entrada sin mirarlo (unos 30 s) y la Conv fundida,
//! con cancelación sola, corría un lote entero. Cada caso, con 150 ms de plazo o la bandera levantada a los 100 ms, se
//! corta en menos de 0.6 s; y partir el orden no cambia el resultado.
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

#[path = "plazo_todas_las_operaciones/comun.rs"]
#[allow(dead_code)]
mod comun;

use comun::*;
use nucleo::presupuesto::Limites;

fn correr_con(plan: &ejecutor::Plan, ents: &[(String, nucleo::Tensor)], lim: &Limites) -> (f64, Result<Vec<nucleo::Tensor>, String>) {
    let ents: Vec<(&str, nucleo::Tensor)> = ents.iter().map(|(n, t)| (n.as_str(), t.clone())).collect();
    let t = Instant::now();
    let r = plan.correr_con(&ents, None, lim).map(|(s, _)| s.into_iter().map(|(_, t)| t).collect()).map_err(|e| e.to_string());
    (t.elapsed().as_secs_f64(), r)
}

/// Las pruebas miden tiempos: de a una (el arnés las corre en hilos paralelos).
static DE_A_UNA: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn turno() -> std::sync::MutexGuard<'static, ()> {
    DE_A_UNA.lock().unwrap_or_else(|e| e.into_inner())
}

fn cortado(r: &Result<Vec<nucleo::Tensor>, String>) -> bool {
    r.as_ref().err().is_some_and(|m| m.contains("plazo vencido") || m.contains("cancelada"))
}

/// TopK k = n sobre 2^25 elementos: en la base, 4 a 5.5 s sin mirar el plazo; con 150 ms, corta dentro del orden.
#[test]
fn topk_k_n_mira_el_plazo() {
    let _t = turno();
    let n = 1usize << 25;
    let bytes = modelo("TopK", 11, &[Ent::Run(f(&[n])), Ent::Cte(e(&[1], |_| n as i64))], 2, vec![]);
    plazo_corta("TopK k = n", &bytes, n, 150);
}

/// NonZero sobre 2^25 elementos: en la base ~1 s sin mirar el plazo (33 s sobre 2^30); en la rama ya no tarda
/// ni 0.1 s, así que el plazo es de 10 ms y corta dentro del recorrido.
#[test]
fn nonzero_mira_el_plazo() {
    let _t = turno();
    let n = 1usize << 25;
    plazo_corta("NonZero", &modelo("NonZero", 13, &[Ent::Run(f(&[n]))], 1, vec![]), n, 10);
}

fn plazo_corta(nombre: &str, bytes: &[u8], n: usize, ms: u64) {
    let plan = compilar(bytes, false, 8).unwrap();
    let ents = vec![("e0".to_string(), f(&[n]))];
    let (seg, r) = correr_con(&plan, &ents, &Limites { plazo: Some(Duration::from_millis(ms)), ..Default::default() });
    eprintln!("{nombre}: {seg:.3} s, {:?}", r.as_ref().err());
    assert!(cortado(&r) && seg < 0.6 * f64::from(entorno::saneado::HOLGURA_RELOJ), "{nombre}: {seg:.3} s sin cortar ({:?})", r.as_ref().err());
}

/// Partir el orden (con plazo largo) da lo mismo, bit a bit, que el `sort_by` de una pieza (sin plazo), también con
/// empates y NaN.
#[test]
fn topk_partido_da_lo_mismo() {
    let _t = turno();
    let n = (1usize << 23) + 12345;
    let v: Vec<f32> = (0..n).map(|i| if i % 9973 == 0 { f32::NAN } else { ((i as u64).wrapping_mul(2654435761) % 5000) as f32 }).collect();
    let x = nucleo::Tensor::desde_f32(&[n], &v).unwrap();
    for (k, mayor) in [(n, 1i64), (1000, 0)] {
        let bytes = modelo("TopK", 11, &[Ent::Run(x.clone()), Ent::Cte(e(&[1], |_| k as i64))], 2, vec![ai("largest", mayor)]);
        let plan = compilar(&bytes, false, 8).unwrap();
        let ents = vec![("e0".to_string(), x.clone())];
        let (_, a) = correr_con(&plan, &ents, &Limites::default());
        let (_, b) = correr_con(&plan, &ents, &Limites { plazo: Some(Duration::from_secs(600)), ..Default::default() });
        let (a, b) = (a.unwrap(), b.unwrap());
        assert_eq!(a[1].i64s(), b[1].i64s(), "índices, k = {k}");
        let bits = |t: &nucleo::Tensor| t.f32s().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a[0]), bits(&b[0]), "valores, k = {k}");
    }
}

/// Conv fundida de un solo lote de casi 2^40 MAC (más de un segundo en 8 hilos) con la bandera de cancelación levantada
/// desde otro hilo a los 100 ms y SIN plazo: antes corría el lote entero; ahora corta por dentro.
#[test]
fn la_conv_fundida_se_cancela_dentro_del_lote() {
    let _t = turno();
    let (c, lado, k) = (128usize, 512usize, 15usize);
    let p = (k / 2) as i64;
    let bytes = modelo("Conv", 13, &[Ent::Run(f(&[1, c, lado, lado])), Ent::Cte(fv(&[c, c, k, k], 0.01))], 1, vec![ais("pads", &[p, p, p, p])]);
    let plan = compilar(&bytes, true, 8).unwrap();
    let ents = vec![("e0".to_string(), f(&[1, c, lado, lado]))];
    let (seg_sin, r) = correr_con(&plan, &ents, &Limites::default());
    assert!(r.is_ok());
    let bandera = Arc::new(AtomicBool::new(false));
    let b2 = bandera.clone();
    let h = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(100));
        b2.store(true, Relaxed);
    });
    let (seg, r) = correr_con(&plan, &ents, &Limites { cancelar: Some(bandera), ..Default::default() });
    h.join().unwrap();
    eprintln!("Conv {c}x{c} {k}x{k} sobre {lado}^2: sin corte {seg_sin:.3} s; cancelada a los 0.1 s: {seg:.3} s, {:?}", r.as_ref().err());
    assert!(seg_sin > 0.8, "el caso debe durar bastante más que el corte ({seg_sin:.3} s)");
    assert!(cortado(&r) && seg < 0.6 * f64::from(entorno::saneado::HOLGURA_RELOJ), "{seg:.3} s sin cortar ({:?})", r.as_ref().err());
}

/// Revisión: el `MatMul` fundido que lee la traspuesta como vista no tenía puntos de control. Con plazo, lo grande
/// corre la secuencia original, que se corta por piezas.
#[test]
fn matmul_con_vistas_mira_el_plazo() {
    let _t = turno();
    let (n, d) = (8192usize, 8192usize);
    let grafo = onnx::proto::GraphProto {
        node: vec![
            nodo("Transpose", &["e0"], &["t"], vec![ais("perm", &[0, 2, 1])]),
            nodo("MatMul", &["e1", "t"], &["m"], vec![]),
            nodo("Mul", &["m", "esc"], &["s0"], vec![]),
        ],
        initializer: vec![proto_de("esc", &fv(&[], 0.5))],
        input: vec![info("e0", Some(&f(&[1, n, d]))), info("e1", Some(&f(&[1, n, d])))],
        output: vec![info("s0", None)],
        ..Default::default()
    };
    let bytes = codificar(grafo, 13);
    let plan = compilar(&bytes, true, 8).unwrap();
    let ents = vec![("e0".to_string(), f(&[1, n, d])), ("e1".to_string(), f(&[1, n, d]))];
    let (seg_sin, r) = correr_con(&plan, &ents, &Limites::default());
    assert!(r.is_ok(), "{:?}", r.err());
    let (seg, r) = correr_con(&plan, &ents, &con_plazo(150));
    eprintln!("MatMul con vista {n}x{n}x{d}: sin plazo {seg_sin:.3} s; con 150 ms: {seg:.3} s, {:?}", r.as_ref().err());
    assert!(seg_sin > 0.8, "el caso debe durar bastante más que el corte ({seg_sin:.3} s)");
    assert!(cortado(&r) && seg < 0.6 * f64::from(entorno::saneado::HOLGURA_RELOJ), "{seg:.3} s sin cortar ({:?})", r.as_ref().err());
}
