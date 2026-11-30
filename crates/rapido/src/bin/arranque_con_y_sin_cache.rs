//! Desglose del arranque del rec con y sin caché de planes, en un proceso nuevo por corrida.
//!
//!   arranque_con_y_sin_cache MODELO.onnx CARPETA [ancho]
//!
//! Imprime una línea `clave=ms` por etapa: leer el .onnx, sha256, compilar, leer el caché, SHA-256 del cuerpo (lo que
//! cuesta el HMAC), convertir el cuerpo a flotantes (lo que cuesta parsear), validar y reconstruir el plan (incluye el
//! empaquetado de los constructores), el acierto completo de `compilar_con_cache_y_clave` y la primera y segunda línea.
use std::time::Instant;

use rapido::cache::{contenido_cache, cuerpo_de, leer_plan};
use rapido::{Trabajador, compilar, compilar_con_cache_y_clave};
use sha2::{Digest, Sha256};

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("uso: arranque_con_y_sin_cache MODELO.onnx CARPETA [ancho]");
        std::process::exit(2);
    }
    let w: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(896);
    let dir = std::path::PathBuf::from(&a[2]);
    let _ = std::fs::create_dir_all(&dir);
    let clave = [7u8; 32];
    let ruta = dir.join("rec.mpc");
    let mut fila: Vec<(&str, f64)> = Vec::new();

    let t = Instant::now();
    let bytes = std::fs::read(&a[1]).expect("modelo");
    fila.push(("leer_onnx", ms(t)));
    let t = Instant::now();
    let _h: [u8; 32] = Sha256::digest(&bytes).into();
    fila.push(("sha_onnx", ms(t)));

    // deja el caché al día para esta compilación del motor (sin medir)
    std::fs::write(&ruta, contenido_cache(&bytes, &clave).expect("contenido")).expect("escribir");
    let t = Instant::now();
    let datos = std::fs::read(&ruta).expect("caché");
    fila.push(("leer_cache", ms(t)));
    let t = Instant::now();
    let _m: [u8; 32] = Sha256::digest(&datos).into();
    fila.push(("sha_cuerpo", ms(t)));
    let t = Instant::now();
    let fl: Vec<f32> = datos.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let finitos = fl.iter().filter(|x| x.is_finite()).count();
    fila.push(("a_flotantes", ms(t)));
    std::hint::black_box(finitos);

    // el cuerpo empieza tras la cabecera: se reconstruye desde un plan compilado para no depender del formato
    let t = Instant::now();
    let plan_c = compilar(&bytes).expect("compilar");
    fila.push(("compilar", ms(t)));
    let cuerpo = cuerpo_de(&plan_c).expect("cuerpo");
    drop(plan_c);
    let t = Instant::now();
    let plan_l = leer_plan(&cuerpo).expect("leer_plan");
    fila.push(("leer_plan", ms(t)));
    drop(plan_l);

    let t = Instant::now();
    let (plan, o) = compilar_con_cache_y_clave(&bytes, &ruta, &clave).expect("caché");
    fila.push(("acierto_total", ms(t)));
    assert_eq!(o, rapido::Origen::Acierto, "el caché debía acertar");

    let x = vec![0.1f32; 3 * 48 * w];
    let mut tr = Trabajador::nuevo(&plan);
    let t = Instant::now();
    plan.correr(&mut tr, &x, w).expect("correr");
    fila.push(("linea_1", ms(t)));
    let t = Instant::now();
    plan.correr(&mut tr, &x, w).expect("correr");
    fila.push(("linea_2", ms(t)));
    let t = Instant::now();
    let mut tr2 = Trabajador::nuevo(&plan);
    plan.correr(&mut tr2, &x, w).expect("correr");
    fila.push(("linea_trab_nuevo", ms(t)));
    plan.correr_perfil(&mut tr, &x, w).expect("perfil");
    fila.push(("gflop_linea", tr.flops.iter().sum::<f64>() / 1e9));
    println!("{}", fila.iter().map(|(k, v)| format!("{k}={v:.2}")).collect::<Vec<_>>().join(" "));
}
