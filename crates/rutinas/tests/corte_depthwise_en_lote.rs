//! la depthwise rápida no se cortaba dentro de un lote. Con un solo hilo corría la
//! capa entera en el hilo que llama; con varios, las bandas no miraban la bandera ni el plazo. Ahora cada banda mira el
//! `Corte` antes de empezar, también con un hilo, y partir en bandas no cambia el resultado.
use rutinas::{Activacion, Corte, Depthwise, ErrorRutinas, Geom, Params, tam_c16};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// De a una: miden tiempos.
static DE_A_UNA: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn capa(c: usize, k: usize) -> Depthwise {
    let p = k / 2;
    let g = Geom { cin: c, cout: c, kh: k, kw: k, sh: 1, sw: 1, pt: p, pl: p, pb: p, pr: p };
    let pesos = (0..c * k * k).map(|i| ((i * 7919) % 97) as f32 * 1e-3 - 0.04).collect();
    Depthwise::nueva(g, Params { pesos, sesgo: Some(vec![0.1; c]), escala: None, desplazamiento: None, activacion: Activacion::Relu, residual_antes: false }).unwrap()
}

fn entrada(c: usize, h: usize, w: usize) -> Vec<f32> {
    (0..tam_c16(c, h, w)).map(|i| ((i * 2654435761) % 1009) as f32 * 1e-3 - 0.5).collect()
}

fn disponible() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// 16 canales 7x7 sobre 4096^2 (1.3·10^10 MAC, 1 GiB por búfer): en un hilo, unas décimas de segundo sin punto de
/// control. Cortada por plazo o por la bandera levantada desde otro hilo a un cuarto de esa duración, vuelve con
/// `Cortado` poco después (una banda de 2^30 MAC), con uno y con 4 hilos.
#[test]
fn la_depthwise_se_corta_dentro_del_lote() {
    if !disponible() {
        return;
    }
    let _t = DE_A_UNA.lock().unwrap_or_else(|e| e.into_inner());
    let (c, k, lado) = (16usize, 7usize, 4096usize);
    let d = capa(c, k);
    let x = entrada(c, lado, lado);
    let mut y = vec![0.0f32; tam_c16(c, lado, lado)];
    d.ejecutar_par(lado, lado, &x, &mut y, None, 1).unwrap();
    for hilos in [1usize, 4] {
        let t = Instant::now();
        d.ejecutar_par(lado, lado, &x, &mut y, None, hilos).unwrap();
        let sin = t.elapsed();
        let mac = (c * k * k * lado * lado) as f64;
        eprintln!("dw {c}c {k}x{k} {lado}^2 sin corte, {hilos} hilos: {sin:?} ({:.1} GMAC/s)", mac / sin.as_secs_f64() / 1e9);
        assert!(sin > Duration::from_millis(if hilos == 1 { 80 } else { 30 }), "el caso debe durar bastante más que el corte ({sin:?})");
        let cuarto = sin / 4;
        // vuelve antes de terminar y a lo sumo una banda (y algo de holgura por la máquina compartida) tras el corte
        let holgura = entorno::saneado::HOLGURA_RELOJ;
        let tope = (cuarto + Duration::from_millis(100) * holgura).min(sin.mul_f64(0.8) * holgura);
        let corte = Corte { bandera: None, plazo: Some(Instant::now() + cuarto) };
        let t = Instant::now();
        let r = d.ejecutar_par_con(lado, lado, &x, &mut y, None, hilos, Some(&corte));
        let seg = t.elapsed();
        eprintln!("  {hilos} hilos: plazo de {cuarto:?}: {seg:?} {r:?}");
        assert!(r == Err(ErrorRutinas::Cortado) && seg < tope, "plazo, {hilos} hilos: {seg:?} (tope {tope:?}) {r:?}");
        let bandera = AtomicBool::new(false);
        let corte = Corte { bandera: Some(&bandera), plazo: None };
        let t = Instant::now();
        let r = std::thread::scope(|sc| {
            sc.spawn(|| {
                std::thread::sleep(cuarto);
                bandera.store(true, Relaxed);
            });
            d.ejecutar_par_con(lado, lado, &x, &mut y, None, hilos, Some(&corte))
        });
        let seg = t.elapsed();
        eprintln!("  {hilos} hilos: bandera a {cuarto:?}: {seg:?} {r:?}");
        // el hilo que levanta la bandera se espera al cerrar el `scope`: lo que se mide es el núcleo, no el `sleep`
        assert!(r == Err(ErrorRutinas::Cortado) && seg < tope, "bandera, {hilos} hilos: {seg:?} (tope {tope:?}) {r:?}");
    }
}

/// Con un corte que no llega a vencer, el resultado partido es bit a bit el de la ruta sin corte (uno y varios hilos,
/// núcleos 3, 5 y 7, con y sin bandas limitadas a 2^30 MAC).
#[test]
fn partir_la_depthwise_no_cambia_el_resultado() {
    if !disponible() {
        return;
    }
    let lejos = Instant::now() + Duration::from_secs(3600);
    let nunca = AtomicBool::new(false);
    for (c, k, h, w) in [(16usize, 3usize, 67usize, 45usize), (40, 5, 33, 70), (48, 7, 128, 96), (16, 3, 2, 300)] {
        let d = capa(c, k);
        let x = entrada(c, h, w);
        let mut base = vec![0.0f32; tam_c16(c, h, w)];
        d.ejecutar(h, w, &x, &mut base, None).unwrap();
        for hilos in [1usize, 3, 8] {
            for corte in [Corte { bandera: Some(&nunca), plazo: None }, Corte { bandera: None, plazo: Some(lejos) }] {
                let mut y = vec![f32::NAN; tam_c16(c, h, w)];
                d.ejecutar_par_con(h, w, &x, &mut y, None, hilos, Some(&corte)).unwrap();
                assert!(y.iter().zip(&base).all(|(a, b)| a.to_bits() == b.to_bits()), "c{c} k{k} {h}x{w}, {hilos} hilos");
            }
        }
    }
}

/// Bandera levantada antes de llamar: no corre ninguna banda y vuelve `Cortado` enseguida.
#[test]
fn la_depthwise_con_la_bandera_ya_levantada_no_corre() {
    if !disponible() {
        return;
    }
    let d = capa(32, 5);
    let x = entrada(32, 256, 256);
    let mut y = vec![f32::NAN; tam_c16(32, 256, 256)];
    let b = AtomicBool::new(true);
    let r = d.ejecutar_par_con(256, 256, &x, &mut y, None, 4, Some(&Corte { bandera: Some(&b), plazo: None }));
    assert_eq!(r, Err(ErrorRutinas::Cortado));
    assert!(y.iter().all(|v| v.is_nan()), "corrió alguna banda con la bandera levantada");
}
