//! los búferes de activación del det se piden sin poner a cero (`Buf64::sin_iniciar`). Esta prueba lo ampara:
//! con la reserva envenenada (NaN en todo lo reciclado) y cambiando de tamaño, el mapa es idéntico bit a bit al de un
//! `Det` normal. Va en su propio binario porque el veneno es global del proceso.
use det::{ConfigDet, Det};
use std::path::PathBuf;

fn imagen(h: usize, w: usize, semilla: u64) -> Vec<f32> {
    let mut s = 4242u64 + semilla;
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

#[test]
fn con_la_reserva_envenenada_los_mapas_no_cambian() {
    let ruta = PathBuf::from(entorno::var("MODELO_DET").unwrap_or_else(|_| entorno::carpeta_modelos().join("PP-OCRv6_tiny_det.onnx").to_string_lossy().into_owned()));
    if !ruta.exists() {
        eprintln!("omitida: no existe {}", ruta.display());
        return;
    }
    let tam = [(800usize, 608usize), (1056, 896), (224, 224), (800, 608), (352, 1024), (1056, 896), (64, 64)];
    for hilos in [8usize, 3] {
        rutinas::envenenar_reserva(false);
        let mut esperados = Vec::new();
        for (i, &(h, w)) in tam.iter().enumerate() {
            let mut d = Det::cargar(&ruta, h, w, ConfigDet::con_hilos(hilos)).unwrap();
            let mut m = vec![0.0f32; h * w];
            d.ejecutar(&imagen(h, w, i as u64), &mut m).unwrap();
            esperados.push(m);
        }
        rutinas::vaciar_reserva();
        rutinas::envenenar_reserva(true);
        let mut d = Det::cargar(&ruta, tam[0].0, tam[0].1, ConfigDet::con_hilos(hilos)).unwrap();
        for (i, &(h, w)) in tam.iter().enumerate() {
            d.redimensionar(h, w).unwrap();
            let mut m = vec![0.0f32; h * w];
            d.ejecutar(&imagen(h, w, i as u64), &mut m).unwrap();
            assert!(m == esperados[i], "{h}x{w} ({hilos} hilos): cambió con la reserva envenenada");
            let mut m2 = vec![0.0f32; h * w];
            d.ejecutar(&imagen(h, w, i as u64), &mut m2).unwrap();
            assert!(m == m2, "{h}x{w}: segunda corrida distinta con veneno");
        }
        // un Det nuevo (no redimensionado) con veneno también
        let (h, w) = tam[1];
        let mut d2 = Det::cargar(&ruta, h, w, ConfigDet::con_hilos(hilos)).unwrap();
        let mut m = vec![0.0f32; h * w];
        d2.ejecutar(&imagen(h, w, 1), &mut m).unwrap();
        assert!(m == esperados[1], "Det nuevo con veneno difiere");
        rutinas::envenenar_reserva(false);
    }
}
