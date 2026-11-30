//! El det completo: mismos bits con cualquier número de hilos, dos corridas iguales, y el frente vectorizado coincide con
//! el camino capa por capa (`TESELA_SIN_FRENTE`) dentro de la tolerancia de f32. La exactitud contra ORT y f64 está en
//! Pruebas de `det_banco` y `det_cajas`. Necesita el ONNX de Legere; si falta, se omite con aviso.
use det::{ConfigDet, Det};
use std::path::PathBuf;

/// La prueba del camino de referencia pone `TESELA_SIN_FRENTE` en el entorno del proceso; las demás no deben construir mientras tanto.
static CIERRE_ENTORNO: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn modelo() -> Option<PathBuf> {
    let r = entorno::var("MODELO_DET").map(PathBuf::from).unwrap_or_else(|_| entorno::carpeta_modelos().join("PP-OCRv6_tiny_det.onnx"));
    if !r.exists() {
        eprintln!("omitida: no existe {}", r.display());
        return None;
    }
    Some(r)
}

fn imagen(h: usize, w: usize) -> Vec<f32> {
    let mut s = 777u64;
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

fn corre(ruta: &PathBuf, h: usize, w: usize, hilos: usize, x: &[f32]) -> Vec<f32> {
    let mut d = Det::cargar(ruta, h, w, ConfigDet::con_hilos(hilos)).expect("det");
    let mut m = vec![0.0f32; h * w];
    d.ejecutar(x, &mut m).expect("ejecutar");
    let mut m2 = vec![0.0f32; h * w];
    d.ejecutar(x, &mut m2).expect("ejecutar 2");
    assert_eq!(m, m2, "dos corridas seguidas difieren");
    m
}

#[test]
fn mismos_bits_con_cualquier_numero_de_hilos() {
    let _cierre = CIERRE_ENTORNO.lock().unwrap_or_else(|e| e.into_inner());
    let Some(r) = modelo() else { return };
    for (h, w) in [(160usize, 224usize), (288, 192)] {
        let x = imagen(h, w);
        let base = corre(&r, h, w, 1, &x);
        assert!(base.iter().all(|v| (0.0..=1.0).contains(v)), "mapa fuera de [0,1]");
        for hilos in [2usize, 3, 8] {
            assert_eq!(base, corre(&r, h, w, hilos, &x), "{h}x{w} con {hilos} hilos difiere de 1 hilo");
        }
        // la normalización plegada en el frente (imagen u8 HWC) da los mismos bits que normalizar antes
        let mut s = 99u64;
        let img: Vec<u8> = (0..3 * h * w)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 33) as u8
            })
            .collect();
        let plano = h * w;
        let mut xn = vec![0f32; 3 * plano];
        for c in 0..3 {
            for i in 0..plano {
                xn[c * plano + i] = ((img[i * 3 + c] as f32 / 255.0f32) - det::MEDIA[c]) / det::DESV[c];
            }
        }
        for hilos in [1usize, 3] {
            let mut d = Det::cargar(&r, h, w, ConfigDet::con_hilos(hilos)).expect("det");
            let (mut a, mut b) = (vec![0.0f32; plano], vec![0.0f32; plano]);
            d.ejecutar(&xn, &mut a).unwrap();
            d.ejecutar_u8(&img, &mut b).unwrap();
            assert_eq!(a, b, "{h}x{w} con {hilos} hilos: u8 plegado difiere de normalizar antes");
        }
    }
}

#[test]
fn frente_vectorizado_igual_al_camino_capa_por_capa() {
    let _cierre = CIERRE_ENTORNO.lock().unwrap_or_else(|e| e.into_inner());
    let Some(r) = modelo() else { return };
    let (h, w) = (160usize, 224usize);
    let x = imagen(h, w);
    let con = corre(&r, h, w, 2, &x);
    // Solo esta prueba toca la variable y las demás no construyen mientras tanto con ella puesta.
    unsafe { std::env::set_var("TESELA_SIN_FRENTE", "1") };
    let sin = corre(&r, h, w, 2, &x);
    unsafe { std::env::remove_var("TESELA_SIN_FRENTE") };
    let max = con.iter().zip(&sin).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max < 2e-5, "frente y camino de referencia difieren {max:e}");
}

/// la entrada en gris (1 byte por píxel) da los mismos bits que la BGR u8 con los tres canales iguales, también
/// con el frente capa por capa (tamaño sin frente vectorizado) y con tamaños nuevos tras `redimensionar`.
#[test]
fn entrada_gris_mismos_bits_que_bgr_con_canales_iguales() {
    let _cierre = CIERRE_ENTORNO.lock().unwrap_or_else(|e| e.into_inner());
    let Some(r) = modelo() else { return };
    for (h, w) in [(160usize, 224usize), (96, 160), (288, 192)] {
        let mut s = 4242u64;
        let gris: Vec<u8> = (0..h * w)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                // mitad ruido, mitad zonas planas (blanco y negro) como una página
                if (i / w) % 40 < 20 { (s >> 33) as u8 } else if (i % w) < w / 2 { 255 } else { 0 }
            })
            .collect();
        let bgr: Vec<u8> = gris.iter().flat_map(|&g| [g, g, g]).collect();
        for hilos in [1usize, 3] {
            let mut d = Det::cargar(&r, h, w, ConfigDet::con_hilos(hilos)).expect("det");
            let (mut a, mut b) = (vec![0.0f32; h * w], vec![0.0f32; h * w]);
            d.ejecutar_u8(&bgr, &mut a).unwrap();
            d.ejecutar_gris(&gris, &mut b).unwrap();
            assert_eq!(a, b, "{h}x{w} con {hilos} hilos: gris difiere de BGR con canales iguales");
            assert!(d.ejecutar_gris(&gris[1..], &mut b).is_err(), "tamaño malo debe fallar");
        }
    }
}
