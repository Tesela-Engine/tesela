//! Las franjas dan los MISMOS bits que ejecutar capa por capa con las mismas rutinas, sea cual sea el alto de franja,
//! el número de hilos y la forma (incluidas formas que no son múltiplo de 32). La exactitud contra ORT 1.31 está en
//! el binario `banco_franjas` con volcados de ORT.
//!
//! Necesitan el ONNX tras la cirugía de Legere (`evidencia/franjas/PP-OCRv6_tiny_det.cirugia.onnx`, gitignorado, lo crea
//! un script de preparación que no va en este repositorio); si falta, las pruebas se omiten con un aviso.
use franjas::{Config, Pesos, Tramo};
use std::path::PathBuf;

fn pesos() -> Option<Pesos> {
    let ruta = entorno::var("CIRUGIA_DET")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../evidencia/franjas/PP-OCRv6_tiny_det.cirugia.onnx"));
    if !ruta.exists() {
        eprintln!("omitida: no existe {}", ruta.display());
        return None;
    }
    Some(Pesos::cargar(&ruta).expect("pesos"))
}

fn imagen(h: usize, w: usize, semilla: u64) -> Vec<f32> {
    let mut s = semilla;
    (0..3 * h * w)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let ruido = ((s >> 40) as f32 / (1u64 << 24) as f32) * 0.4 - 0.2;
            let (y, x) = ((i % (h * w)) / w, i % w);
            (((y / 7 + x / 11) % 2) as f32 * 1.6 - 0.8) + ruido
        })
        .collect()
}

fn corre(p: &Pesos, h: usize, w: usize, cfg: Config, x: &[f32]) -> Vec<Vec<f32>> {
    let mut t = Tramo::nuevo(p, h, w, cfg).expect("tramo");
    t.ejecutar(x).expect("ejecutar");
    // segunda corrida: reutiliza búferes y cachés y debe dar lo mismo
    let primera = t.add33().to_vec();
    t.ejecutar(x).expect("ejecutar 2");
    assert_eq!(primera, t.add33(), "dos corridas seguidas difieren");
    vec![t.dw0().to_vec(), t.medias1().to_vec(), t.add33().to_vec(), t.dw3().to_vec(), t.medias3().to_vec()]
}

fn iguales(a: &[Vec<f32>], b: &[Vec<f32>], que: &str) {
    for (k, (u, v)) in a.iter().zip(b).enumerate() {
        assert_eq!(u.len(), v.len());
        let dif = u.iter().zip(v).position(|(p, q)| p.to_bits() != q.to_bits());
        assert!(dif.is_none(), "{que}: salida {k} difiere en el elemento {:?}", dif);
    }
}

#[test]
fn franjas_igual_que_capa_por_capa_en_bits() {
    let Some(p) = pesos() else { return };
    for (h, w) in [(96usize, 80usize), (130, 98), (64, 64), (205, 71)] {
        let x = imagen(h, w, 99 + h as u64);
        let base = corre(&p, h, w, Config::capa_por_capa(1), &x);
        for (fa, fb, hilos) in [(1, 1, 1), (2, 1, 1), (3, 2, 1), (1, 1, 3), (4, 2, 5), (0, 0, 4), (7, 3, 2)] {
            let r = corre(&p, h, w, Config { hilos, franja_a: fa, franja_b: fb }, &x);
            iguales(&base, &r, &format!("{h}x{w} fa={fa} fb={fb} hilos={hilos}"));
        }
    }
}

#[test]
fn sumas_y_medias_coherentes() {
    // La media de la compuerta sale de las sumas por fila: debe coincidir con la media directa de dw0 en f64.
    let Some(p) = pesos() else { return };
    let (h, w) = (96, 80);
    let x = imagen(h, w, 5);
    let mut t = Tramo::nuevo(&p, h, w, Config { hilos: 2, franja_a: 2, franja_b: 1 }).unwrap();
    t.ejecutar(&x).unwrap();
    let n = t.niv;
    let mut nchw = vec![0.0f32; 32 * n.h4 * n.w4];
    rutinas::c16_a_nchw(t.dw0(), 32, n.h4, n.w4, &mut nchw).unwrap();
    for c in 0..32 {
        let m: f64 = nchw[c * n.h4 * n.w4..(c + 1) * n.h4 * n.w4].iter().map(|v| *v as f64).sum::<f64>() / (n.h4 * n.w4) as f64;
        assert!((m - t.medias1()[c] as f64).abs() < 1e-5 * (1.0 + m.abs()), "canal {c}: {m} contra {}", t.medias1()[c]);
    }
}

#[test]
fn rechaza_imagen_de_tamano_equivocado() {
    let Some(p) = pesos() else { return };
    let mut t = Tramo::nuevo(&p, 64, 64, Config::capa_por_capa(1)).unwrap();
    assert!(t.ejecutar(&[0.0; 10]).is_err());
    assert!(Tramo::nuevo(&p, 4, 64, Config::capa_por_capa(1)).is_err());
}
