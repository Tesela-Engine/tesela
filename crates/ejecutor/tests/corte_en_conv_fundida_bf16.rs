//! cortes en el peor instante dentro de la Conv fundida bf16, que convierte su entrada en dos fases
//! separadas por una barrera de espera activa (`rutinas/src/densa.rs`). Cientos de cortes al azar (la bandera levantada
//! desde otro hilo en un instante cualquiera de la corrida, también antes de llamar): ninguno cuelga, cada corrida da
//! el resultado entero (bit a bit el de la corrida sin corte) o el error de corte, y vuelve poco después del corte.
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

#[path = "plazo_todas_las_operaciones/comun.rs"]
#[allow(dead_code)]
mod comun;

use comun::*;
use nucleo::presupuesto::Limites;

fn plan_bf16(c: usize, lado: usize) -> Option<(ejecutor::Plan, Vec<(String, nucleo::Tensor)>)> {
    if !rutinas::hay_bf16() {
        eprintln!("sin AVX512_BF16: se omite");
        return None;
    }
    let bytes = modelo("Conv", 13, &[Ent::Run(f(&[1, c, lado, lado])), Ent::Cte(fv(&[c, c, 3, 3], 0.01))], 1, vec![ais("pads", &[1, 1, 1, 1])]);
    let lim = onnx::Limites { max_bytes: 1 << 30, max_memoria: 4 << 30, ..Default::default() };
    let m = onnx::cargar_bytes(&bytes, &lim).ok()?;
    let plan = ejecutor::Plan::desde_modelo_rapido_prec(&m, &ops_ref::Registro::referencia(), 8, ejecutor::bf16::Precision::Bf16).ok()?;
    let x: Vec<f32> = (0..c * lado * lado).map(|i| ((i * 2654435761) % 1013) as f32 * 1e-3 - 0.5).collect();
    Some((plan, vec![("e0".to_string(), nucleo::Tensor::desde_f32(&[1, c, lado, lado], &x).ok()?)]))
}

fn correr(plan: &ejecutor::Plan, ents: &[(String, nucleo::Tensor)], lim: &Limites) -> Result<Vec<f32>, String> {
    let ents: Vec<(&str, nucleo::Tensor)> = ents.iter().map(|(n, t)| (n.as_str(), t.clone())).collect();
    plan.correr_con(&ents, None, lim).map(|(s, _)| s[0].1.f32s().to_vec()).map_err(|e| e.to_string())
}

#[test]
fn la_barrera_bf16_aguanta_cortes_al_azar() {
    // 64 canales sobre 512^2: 9.7·10^9 MAC (pasa los dos bloques: la corrida lleva corte) y una entrada de 16 M
    // flotantes que se convierte a bf16 repartida entre los hilos, con la barrera
    let Some((plan, ents)) = plan_bf16(64, 512) else { return };
    let plan = Arc::new(plan);
    let ents = Arc::new(ents);
    let base = correr(&plan, &ents, &Limites::default()).expect("sin corte");
    let t = Instant::now();
    correr(&plan, &ents, &Limites::default()).expect("sin corte");
    let total_us = (t.elapsed().as_secs_f64() * 1e6) as u64;
    // la reserva de búferes, tras dos corridas enteras: los cortes no deben dejar nada tomado
    let en_uso = rutinas::estado_reserva().0;
    let (mut enteras, mut cortadas, mut peor) = (0usize, 0usize, 0f64);
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for i in 0..300 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        // 1 de cada 10, levantada antes de llamar; el resto, en un instante cualquiera de la corrida (y algo después)
        let espera = if i % 10 == 0 { None } else { Some(Duration::from_micros(x % (total_us + total_us / 4 + 1))) };
        let bandera = Arc::new(AtomicBool::new(espera.is_none()));
        let (tx, rx) = mpsc::channel();
        let (p, e, b) = (plan.clone(), ents.clone(), bandera.clone());
        std::thread::spawn(move || {
            let r = correr(&p, &e, &Limites { cancelar: Some(b), ..Default::default() });
            let fin = Instant::now();
            // el presupuesto de memoria de la ejecución se cierra también al cortarse
            let _ = tx.send((r, fin, nucleo::presupuesto::usados()));
        });
        if let Some(d) = espera {
            std::thread::sleep(d);
        }
        let levantada = Instant::now();
        bandera.store(true, Relaxed);
        let (r, fin, usados) = rx.recv_timeout(Duration::from_secs(30)).unwrap_or_else(|_| panic!("corte {i}: colgada tras {espera:?}"));
        assert_eq!(usados, 0, "corte {i}: presupuesto de memoria abierto tras la corrida");
        match r {
            Ok(y) => {
                assert!(y.iter().zip(&base).all(|(a, b)| a.to_bits() == b.to_bits()), "corte {i}: salida entera distinta");
                enteras += 1;
            }
            Err(m) => {
                assert!(m.contains("cancelada") || m.contains("cortó") || m.contains("cancelación") || m.contains("plazo vencido"), "corte {i}: {m}");
                peor = peor.max(fin.saturating_duration_since(levantada).as_secs_f64());
                cortadas += 1;
            }
        }
    }
    eprintln!("bf16 64x64 3x3 sobre 512^2 ({:.1} ms sin corte): {enteras} enteras, {cortadas} cortadas, peor vuelta tras el corte {:.1} ms", total_us as f64 / 1e3, peor * 1e3);
    assert_eq!(rutinas::estado_reserva().0, en_uso, "la reserva quedó con búferes tomados tras los cortes");
    assert!(cortadas >= 30, "casi ninguna se cortó ({cortadas}): la prueba no prueba nada");
    assert!(peor < 0.2 * f64::from(entorno::saneado::HOLGURA_RELOJ), "una corrida tardó {peor:.3} s en volver tras el corte");
}
