//! El det con las 1x1 anchas de la cola en INT8: sin archivo lateral corre en f32 con los mismos bits; con uno
//! (aquí generado al vuelo con pesos al más cercano) sigue el mapa f32 de cerca y da los mismos bits con 1 y 3 hilos.
//! Necesita el ONNX de Legere; si falta, se omite con aviso.
use det::{ConfigDet, Det};
use rapido::lateral::{Capa8, Lateral, ruta_lateral, sha256_de};
use std::path::PathBuf;

const CAPAS: &[&str] = &[
    "Conv.19", "Conv.20", "Conv.22", "Conv.23", "Conv.25", "Conv.26", "Conv.30", "Conv.31", "Conv.33", "Conv.34", "Conv.38", "Conv.39", "Conv.41", "Conv.42",
    "Conv.44", "Conv.45", "Conv.49", "Conv.50", "Conv.52", "Conv.53",
];

fn modelo() -> Option<PathBuf> {
    let r = entorno::var("MODELO_DET").map(PathBuf::from).unwrap_or_else(|_| entorno::carpeta_modelos().join("PP-OCRv6_tiny_det.onnx"));
    if !r.exists() {
        eprintln!("omitida: no existe {}", r.display());
        return None;
    }
    Some(r)
}

fn imagen(h: usize, w: usize) -> Vec<f32> {
    let mut s = 4242u64;
    (0..3 * h * w)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let ruido = ((s >> 40) as f32 / (1u64 << 24) as f32) * 0.3;
            let (y, x) = ((i % (h * w)) / w, i % w);
            if (y / 12) % 3 != 2 && (x / 7) % 5 < 3 { -1.6 + ruido } else { 2.0 + ruido * 0.2 }
        })
        .collect()
}

fn corre(ruta: &PathBuf, h: usize, w: usize, hilos: usize, prec: rutinas::Precision, x: &[f32]) -> (Vec<f32>, bool) {
    let mut c = ConfigDet::con_hilos(hilos);
    c.precision = prec;
    let mut d = Det::cargar(ruta, h, w, c).expect("det");
    let mut m = vec![0.0f32; h * w];
    d.ejecutar(x, &mut m).expect("ejecutar");
    (m, d.int8_activo())
}

/// Copia el modelo a una carpeta propia y le escribe un lateral RTN (pesos al más cercano, escala max/127 por canal).
fn con_lateral(ruta: &PathBuf, tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tesela_det_int8_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let copia = dir.join("det.onnx");
    std::fs::copy(ruta, &copia).unwrap();
    let m = onnx::cargar_archivo(&copia, &onnx::Limites::default()).unwrap();
    let pesos = franjas::Pesos::de_modelo(&m).unwrap();
    let mut lat = Lateral::default();
    for nom in CAPAS {
        let w = pesos.conv(nom).unwrap();
        let (cout, cin) = (w.forma[0], w.forma[1]);
        let (mut q, mut esc) = (vec![0i8; cout * cin], vec![1e-8f32; cout]);
        for oc in 0..cout {
            let fila = &w.pesos[oc * cin..(oc + 1) * cin];
            let mx = fila.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            if mx > 0.0 {
                esc[oc] = mx / 127.0;
            }
            for (i, v) in fila.iter().enumerate() {
                q[oc * cin + i] = (v / esc[oc]).round_ties_even().clamp(-127.0, 127.0) as i8;
            }
        }
        lat.capas.insert(nom.to_string(), Capa8 { cout, cin, esc, q });
    }
    let sha = sha256_de(&std::fs::read(&copia).unwrap());
    std::fs::write(ruta_lateral(&copia), lat.a_bytes(&sha)).unwrap();
    copia
}

#[test]
fn sin_lateral_int8_cae_a_f32_con_los_mismos_bits() {
    let Some(r) = modelo() else { return };
    let (h, w) = (192, 256);
    let x = imagen(h, w);
    let (a, _) = corre(&r, h, w, 1, rutinas::Precision::F32, &x);
    let (b, act) = corre(&r, h, w, 1, rutinas::Precision::Int8, &x);
    assert!(!act, "sin archivo lateral no debe haber INT8");
    assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()));
}

#[test]
fn con_lateral_sigue_a_f32_y_es_determinista_entre_hilos() {
    let Some(r) = modelo() else { return };
    if !rutinas::hay_vnni() {
        eprintln!("omitida: sin VNNI");
        return;
    }
    let copia = con_lateral(&r, "a");
    let (h, w) = (192, 256);
    let x = imagen(h, w);
    let (f, _) = corre(&copia, h, w, 1, rutinas::Precision::F32, &x);
    let (q1, act) = corre(&copia, h, w, 1, rutinas::Precision::Int8, &x);
    assert!(act, "con lateral válido debe haber INT8");
    let (q3, _) = corre(&copia, h, w, 3, rutinas::Precision::Int8, &x);
    assert!(q1.iter().zip(&q3).all(|(p, q)| p.to_bits() == q.to_bits()), "INT8 debe dar los mismos bits con 1 y 3 hilos");
    let mad = f.iter().zip(&q1).map(|(a, b)| (a - b).abs() as f64).sum::<f64>() / f.len() as f64;
    let cambia = f.iter().zip(&q1).filter(|(a, b)| (**a > 0.3) != (**b > 0.3)).count() as f64 / f.len() as f64;
    assert!(mad < 0.01, "mad {mad}");
    assert!(cambia < 0.002, "píxeles binarios cambiados {cambia}");
    let _ = std::fs::remove_dir_all(copia.parent().unwrap());
}

#[test]
fn lateral_de_otro_modelo_se_ignora() {
    let Some(r) = modelo() else { return };
    let copia = con_lateral(&r, "b");
    // cambia un byte del ONNX: el sha ya no coincide y el det vuelve a f32 sin error
    let mut b = std::fs::read(&copia).unwrap();
    let n = b.len();
    b[n - 1] ^= 1;
    let otro = copia.parent().unwrap().join("otro.onnx");
    std::fs::write(&otro, &b).unwrap();
    std::fs::copy(ruta_lateral(&copia), ruta_lateral(&otro)).unwrap();
    let x = imagen(64, 64);
    let r2 = Det::cargar(&otro, 64, 64, {
        let mut c = ConfigDet::con_hilos(1);
        c.precision = rutinas::Precision::Int8;
        c
    });
    if let Ok(d) = r2 {
        assert!(!d.int8_activo());
    }
    let _ = x;
    let _ = std::fs::remove_dir_all(copia.parent().unwrap());
}
