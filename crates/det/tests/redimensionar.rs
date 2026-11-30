//! `Det::redimensionar` da los mismos bits que un `Det` nuevo por cada tamaño, en cualquier orden de tamaños y con
//! distinto número de hilos (incluidas bandas que cambian de cantidad), y no vuelve a leer el modelo.
//! Necesita el ONNX de Legere; si falta, se omite con aviso.
use det::{ConfigDet, Det};
use std::path::PathBuf;

fn modelo() -> Option<PathBuf> {
    let r = entorno::var("MODELO_DET").map(PathBuf::from).unwrap_or_else(|_| entorno::carpeta_modelos().join("PP-OCRv6_tiny_det.onnx"));
    if !r.exists() {
        eprintln!("omitida: no existe {}", r.display());
        return None;
    }
    Some(r)
}

fn imagen(h: usize, w: usize, semilla: u64) -> Vec<f32> {
    let mut s = 777u64 + semilla;
    (0..3 * h * w)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let ruido = ((s >> 40) as f32 / (1u64 << 24) as f32) * 0.3;
            let (y, x) = ((i % (h * w)) / w, i % w);
            if (y / (9 + semilla as usize % 5)) % 3 != 2 && (x / 7) % 5 < 3 { -1.6 + ruido } else { 2.0 + ruido * 0.2 }
        })
        .collect()
}

fn nuevo(ruta: &PathBuf, h: usize, w: usize, hilos: usize, x: &[f32]) -> Vec<f32> {
    let mut d = Det::cargar(ruta, h, w, ConfigDet::con_hilos(hilos)).expect("det");
    let mut m = vec![0.0f32; h * w];
    d.ejecutar(x, &mut m).expect("ejecutar");
    m
}

fn recorrido(hilos: usize, tamanos: &[(usize, usize)]) {
    let Some(ruta) = modelo() else { return };
    let (h0, w0) = tamanos[0];
    let mut d = Det::cargar(&ruta, h0, w0, ConfigDet::con_hilos(hilos)).expect("det");
    for (i, &(h, w)) in tamanos.iter().enumerate() {
        let x = imagen(h, w, i as u64);
        d.redimensionar(h, w).expect("redimensionar");
        assert_eq!((d.alto, d.ancho), (h, w));
        let mut m = vec![0.0f32; h * w];
        d.ejecutar(&x, &mut m).expect("ejecutar");
        let esperado = nuevo(&ruta, h, w, hilos, &x);
        assert!(m == esperado, "{h}x{w} (paso {i}, {hilos} hilos): difiere de un Det nuevo");
        let mut m2 = vec![0.0f32; h * w];
        d.ejecutar(&x, &mut m2).expect("ejecutar 2");
        assert!(m == m2, "{h}x{w}: dos corridas seguidas difieren");
    }
}

#[test]
fn mismos_bits_que_un_det_nuevo_8_hilos() {
    recorrido(8, &[(224, 224), (800, 608), (96, 640), (1056, 896), (64, 64), (800, 608), (352, 1024), (224, 224), (32, 512)]);
}

#[test]
fn mismos_bits_con_pocos_hilos_y_bandas_que_cambian() {
    recorrido(3, &[(64, 160), (480, 320), (32, 320), (640, 96), (64, 160)]);
    recorrido(1, &[(128, 128), (256, 96), (128, 128)]);
}

#[test]
fn tamano_invalido_es_error_y_no_rompe() {
    let Some(ruta) = modelo() else { return };
    let mut d = Det::cargar(&ruta, 128, 128, ConfigDet::con_hilos(2)).expect("det");
    assert!(d.redimensionar(100, 128).is_err());
    let x = imagen(128, 128, 0);
    let mut m = vec![0.0f32; 128 * 128];
    d.ejecutar(&x, &mut m).expect("sigue sirviendo en su tamaño");
}
