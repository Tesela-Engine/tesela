//! el det nativo (la vía de `tesela.Det.correr`) con entradas NumPy de valores extremos (NaN, ±Inf,
//! subnormales, -0, enormes), en f32 y bf16, con uno y dos hilos. Debe terminar sin error ni pánico y su salida es un
//! sigmoide: cada valor en [0, 1] o NaN. Se omite si falta el modelo.
use std::path::PathBuf;

use det::{ConfigDet, Det};

#[test]
fn det_con_entradas_extremas_da_un_mapa_acotado() {
    let ruta = PathBuf::from(entorno::var("MODELO_DET").unwrap_or_else(|_| entorno::carpeta_modelos().join("PP-OCRv6_tiny_det.onnx").to_string_lossy().into_owned()));
    if !ruta.exists() {
        eprintln!("omitida: falta el det");
        return;
    }
    let (h, w) = (64usize, 96usize);
    let valores: [(&str, f32); 8] = [
        ("NaN", f32::NAN),
        ("-NaN", -f32::NAN),
        ("+Inf", f32::INFINITY),
        ("-Inf", f32::NEG_INFINITY),
        ("subnormal", 1e-40),
        ("-0", -0.0),
        ("enorme", 3e38),
        ("-enorme", -3e38),
    ];
    let fondo = |i: usize| ((i % 13) as f32) / 6.5 - 1.0;
    let mut fallas = Vec::new();
    let mut corridas = 0usize;
    for prec in [rutinas::Precision::F32, rutinas::Precision::Bf16] {
        for hilos in [1usize, 2] {
            let mut cfg = ConfigDet::con_hilos(hilos);
            cfg.precision = prec;
            let mut det = Det::cargar(&ruta, h, w, cfg).unwrap();
            for (nv, v) in valores {
                // todo el valor, un píxel de cada 7 y una sola fila
                for (patron, x) in [
                    ("todo", vec![v; 3 * h * w]),
                    ("1 de 7", (0..3 * h * w).map(|i| if i % 7 == 0 { v } else { fondo(i) }).collect()),
                    ("fila", (0..3 * h * w).map(|i| if (i / w) % h == h / 2 { v } else { fondo(i) }).collect::<Vec<f32>>()),
                ] {
                    corridas += 1;
                    let mut mapa = vec![0f32; h * w];
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| det.ejecutar(&x, &mut mapa)));
                    match r {
                        Err(_) => {
                            fallas.push(format!("{prec:?} {hilos} hilos {nv} {patron}: pánico"));
                            det = Det::cargar(&ruta, h, w, cfg).unwrap();
                            continue;
                        }
                        Ok(Err(e)) => {
                            fallas.push(format!("{prec:?} {hilos} hilos {nv} {patron}: error {e:?}"));
                            continue;
                        }
                        Ok(Ok(())) => {}
                    }
                    let malos = mapa.iter().filter(|p| !(p.is_nan() || (0.0..=1.0).contains(*p))).count();
                    let nan = mapa.iter().filter(|p| p.is_nan()).count();
                    if malos > 0 {
                        fallas.push(format!("{prec:?} {hilos} hilos {nv} {patron}: {malos} valores del mapa fuera de [0, 1]"));
                    }
                    if nan > 0 {
                        eprintln!("{prec:?} {hilos} hilos {nv} {patron}: {nan}/{} NaN en el mapa", mapa.len());
                    }
                }
            }
        }
    }
    eprintln!("{corridas} corridas");
    assert!(fallas.is_empty(), "{} fallas:\n{}", fallas.len(), fallas.join("\n"));
}
