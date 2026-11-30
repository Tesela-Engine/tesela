//! el det no miraba el plazo ni la bandera de la llamada. En el tope de la página (24 Mi px, 8192 de
//! lado) un det de un hilo corre segundos sin punto de control. Ahora se mira antes de cada franja del tramo, antes de
//! la cola y en cada marca de la cola; un det cortado sigue utilizable y la corrida siguiente da el mismo mapa, bit a bit.
use det::{CORTADO, ConfigDet, Det};
use nucleo::ErrorMotor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

fn modelo() -> Option<PathBuf> {
    let r = entorno::var("MODELO_DET").map(PathBuf::from).unwrap_or_else(|_| entorno::carpeta_modelos().join("PP-OCRv6_tiny_det.onnx"));
    if !r.exists() {
        eprintln!("omitida: no existe {}", r.display());
        return None;
    }
    Some(r)
}

/// BGR u8 con renglones oscuros sobre fondo claro (texto falso), determinista.
fn pagina(h: usize, w: usize) -> Vec<u8> {
    let mut v = vec![235u8; h * w * 3];
    for y in 0..h {
        if (y / 24) % 3 != 1 {
            continue;
        }
        for x in 0..w {
            if (x / 40) % 5 != 4 && ((x * 31 + y * 17) % 7) < 4 {
                v[(y * w + x) * 3..][..3].fill(30);
            }
        }
    }
    v
}

fn es_corte(r: &Result<(), ErrorMotor>) -> bool {
    matches!(r, Err(ErrorMotor::Ejecucion(m)) if m == CORTADO)
}

/// Cortes repartidos a lo largo de la corrida (tramo y cola) con la bandera, uno por plazo y uno con la bandera ya
/// levantada, con 1 y 4 hilos: cada corte vuelve con `CORTADO` poco después, ninguno cuelga la barrera de la cola, y
/// tras los cortes el det da el mismo mapa, bit a bit.
#[test]
fn el_det_se_corta_entre_franjas_y_sigue_utilizable() {
    let Some(ruta) = modelo() else { return };
    let (h, w) = (4096usize, 3072usize);
    let img = pagina(h, w);
    for hilos in [1usize, 4] {
        let mut d = Det::cargar(&ruta, h, w, ConfigDet::con_hilos(hilos)).expect("det");
        let mut base = vec![0f32; h * w];
        d.ejecutar_u8(&img, &mut base).expect("sin corte");
        let t = Instant::now();
        d.ejecutar_u8(&img, &mut base).expect("sin corte");
        let sin = t.elapsed();
        let [tramo, cola] = d.tiempos;
        let mut mapa = vec![f32::NAN; h * w];
        let n = 16u32;
        let (mut cortadas, mut tardias, mut peor) = (0, 0, Duration::ZERO);
        for i in 0..n {
            let espera = sin.mul_f64((f64::from(i) + 0.5) / f64::from(n));
            let bandera = AtomicBool::new(false);
            let corte = rutinas::Corte { bandera: Some(&bandera), plazo: None };
            let (r, vuelta, dura) = std::thread::scope(|sc| {
                let lev = sc.spawn(|| {
                    std::thread::sleep(espera);
                    bandera.store(true, Relaxed);
                    Instant::now()
                });
                let ini = Instant::now();
                let r = d.ejecutar_u8_con(&img, &mut mapa, Some(&corte));
                let fin = Instant::now();
                (r, fin.saturating_duration_since(lev.join().unwrap()), fin - ini)
            });
            // el último puede caer después de la última mirada: entonces el mapa es el entero
            if es_corte(&r) {
                cortadas += 1;
                peor = peor.max(vuelta);
            } else {
                r.expect("ni cortado ni entero");
                assert!(mapa.iter().zip(&base).all(|(a, b)| a.to_bits() == b.to_bits()));
                // `sin` se midió en otra corrida: con la máquina ocupada pudo durar más que esta, y entonces la bandera
                // subió cuando ya acababa. Solo cuenta como corte perdido si subió antes del 85 % de ESTA corrida.
                if espera.as_secs_f64() > 0.85 * dura.as_secs_f64() {
                    tardias += 1;
                }
            }
        }
        let corte = rutinas::Corte { bandera: None, plazo: Some(Instant::now() + sin / 3) };
        let t = Instant::now();
        let r = d.ejecutar_u8_con(&img, &mut mapa, Some(&corte));
        let plazo = t.elapsed();
        let levantada = AtomicBool::new(true);
        let t = Instant::now();
        let r3 = d.ejecutar_u8_con(&img, &mut mapa, Some(&rutinas::Corte { bandera: Some(&levantada), plazo: None }));
        let antes = t.elapsed();
        eprintln!(
            "det {h}x{w}, {hilos} hilos: sin corte {sin:?} (tramo {tramo:.3} s, cola {cola:.3} s); {cortadas}/{n} cortadas ({tardias} tardías), peor vuelta {peor:?}; plazo de {:?}: {plazo:?}; ya levantada {antes:?}",
            sin / 3
        );
        assert!(cortadas + tardias >= n - 2, "{hilos} hilos: solo {cortadas} de {n} cortadas y {tardias} tardías");
        assert!(peor < Duration::from_millis(60).max(sin / 8), "{hilos} hilos: peor vuelta tras el corte {peor:?}");
        assert!(es_corte(&r) && plazo < sin / 3 + Duration::from_millis(60).max(sin / 8), "plazo: {plazo:?} {r:?}");
        assert!(es_corte(&r3) && antes < Duration::from_millis(20), "ya levantada: {antes:?} {r3:?}");
        // un corte que nunca vence no cambia nada, y tras los cortes el det lee lo mismo, bit a bit
        let nunca = AtomicBool::new(false);
        let lejos = rutinas::Corte { bandera: Some(&nunca), plazo: Some(Instant::now() + Duration::from_secs(3600)) };
        for c in [Some(&lejos), None] {
            mapa.fill(f32::NAN);
            d.ejecutar_u8_con(&img, &mut mapa, c).expect("tras el corte");
            assert!(mapa.iter().zip(&base).all(|(a, b)| a.to_bits() == b.to_bits()), "{hilos} hilos: el mapa cambió tras el corte");
        }
    }
}

/// Medición: en el tope de la página (8192 x 3072 = 24 Mi px), cuánto corre el det sin mirar el corte.
/// Sin corte, la corrida entera es lo que corría antes; con cortes al azar, la peor vuelta tras levantar la bandera.
/// `TESELA_CORTES_HILOS` (por defecto 1) y `TESELA_CORTES_N` (por defecto 12).
///
///     cargo test --release -p det --test corte_por_plazo -- --ignored --nocapture
#[test]
#[ignore]
fn peor_vuelta_del_corte_en_el_tope() {
    let Some(ruta) = modelo() else { return };
    let (h, w) = (8192usize, 3072usize);
    let hilos: usize = std::env::var("TESELA_CORTES_HILOS").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let n: u64 = std::env::var("TESELA_CORTES_N").ok().and_then(|s| s.parse().ok()).unwrap_or(12);
    let img = pagina(h, w);
    let mut d = Det::cargar(&ruta, h, w, ConfigDet::con_hilos(hilos)).expect("det");
    let mut mapa = vec![0f32; h * w];
    d.ejecutar_u8(&img, &mut mapa).expect("sin corte");
    let t = Instant::now();
    d.ejecutar_u8(&img, &mut mapa).expect("sin corte");
    let sin = t.elapsed();
    let mut vueltas = Vec::new();
    for i in 0..n {
        let espera = sin.mul_f64((i as f64 + 0.5) / n as f64);
        let bandera = AtomicBool::new(false);
        let corte = rutinas::Corte { bandera: Some(&bandera), plazo: None };
        let (r, vuelta) = std::thread::scope(|sc| {
            let lev = sc.spawn(|| {
                std::thread::sleep(espera);
                bandera.store(true, Relaxed);
                Instant::now()
            });
            let r = d.ejecutar_u8_con(&img, &mut mapa, Some(&corte));
            let fin = Instant::now();
            (r, fin.saturating_duration_since(lev.join().unwrap()))
        });
        if es_corte(&r) {
            vueltas.push(vuelta.as_secs_f64() * 1e3);
        }
    }
    vueltas.sort_by(f64::total_cmp);
    eprintln!(
        "det {h}x{w}, {hilos} hilos: sin corte {:.2} s; {} cortadas de {n}; vuelta tras el corte p50 {:.1} ms, máx {:.1} ms",
        sin.as_secs_f64(),
        vueltas.len(),
        vueltas.get(vueltas.len() / 2).copied().unwrap_or(f64::NAN),
        vueltas.last().copied().unwrap_or(f64::NAN)
    );
}
