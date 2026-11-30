//! Detección de «foto» (`foto.detectar_foto` de Legere), versión del motor.
//!
//! La compuerta barata (`_borde_es_papel`) es la de Legere tal cual: un escaneo con margen claro o con marco negro de escáner
//! no pasa de ahí. LO QUE NO ES IGUAL: Legere segmenta la página con GrabCut (semilla fija) y luego descarta cuadriláteros
//! dudosos con el detector de texto (`cuadrilatero_dudoso`, `_es_vineta`). Aquí la decisión sale de la compuerta más un criterio sobre el gris
//! suavizado a 320 px y no hay descartes por texto: es una aproximación validada contra las 172 páginas del GT (misma decisión
//! en las 9 que pasan la compuerta), no una réplica bit a bit..
use crate::cv::gris;
use ocr::Imagen;

pub const LADO_DETECCION: usize = 320;
/// Mediana de gris del anillo por encima de la cual el fondo no se trata como mesa oscura (GT: fotos 53-88; no fotos 120-162).
pub const ANILLO_MAX: f64 = 100.0;
/// Diferencia mínima centro - anillo (GT: fotos 72-116; no fotos con anillo oscuro: -13 y 2).
pub const CONTRASTE_MIN: f64 = 60.0;
const LADO_MIN_IMAGEN: usize = 32;

#[derive(Clone, Debug)]
pub struct Foto {
    pub contraste: f64,
}

fn mediana_f64(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// Píxeles del anillo exterior (`frac` del lado menor) de un plano.
fn anillo(g: &Imagen, frac: f64) -> Vec<u8> {
    let (h, w) = (g.alto, g.ancho);
    let e = ((frac * h.min(w) as f64).round_ties_even() as usize).max(2).min(h.min(w) / 2).max(1);
    let mut v = rutinas::memoria::con_capacidad_o_panico(e * w + e * w + (h.saturating_sub(2 * e)) * 2 * e);
    for y in 0..h {
        let fila = &g.datos[y * w..(y + 1) * w];
        if y < e || y >= h - e {
            v.extend_from_slice(fila);
        } else {
            v.extend_from_slice(&fila[..e]);
            v.extend_from_slice(&fila[w - e..]);
        }
    }
    v
}

/// `_borde_es_papel` sobre el gris submuestreado: `true` = el anillo parece papel o marco de escáner (no hay foto).
pub fn borde_es_papel(g: &Imagen) -> bool {
    let a = anillo(g, 0.04);
    if a.is_empty() {
        return true;
    }
    let claros = a.iter().filter(|&&v| v >= 170).count() as f64 / a.len() as f64;
    if claros >= 0.35 {
        return true;
    }
    let med = mediana_f64(rutinas::memoria::recoger_o_panico(a.len(), a.iter().map(|&v| v as f64)));
    !(45.0..=175.0).contains(&med)
}

/// ¿La imagen (1 o 3 canales, ya ingerida) es una foto con la página rodeada de fondo? `None` = trátese como escaneo.
pub fn detectar(img: &Imagen) -> Option<Foto> {
    if img.alto.min(img.ancho) < LADO_MIN_IMAGEN {
        return None;
    }
    let paso = (img.alto.max(img.ancho) / LADO_DETECCION).max(1);
    let (rh, rw) = (img.alto.div_ceil(paso), img.ancho.div_ceil(paso));
    let c = img.canales;
    let mut rapida = rutinas::memoria::con_capacidad_o_panico(rh * rw);
    for y in (0..img.alto).step_by(paso) {
        for x in (0..img.ancho).step_by(paso) {
            let i = (y * img.ancho + x) * c;
            rapida.push(if c == 1 { img.datos[i] } else { ((img.datos[i] as u32 * 3735 + img.datos[i + 1] as u32 * 19235 + img.datos[i + 2] as u32 * 9798 + (1 << 14)) >> 15) as u8 });
        }
    }
    let rapida_datos = rapida;
    if borde_es_papel(&gris::plano(rh, rw, rutinas::memoria::copia_o_panico(&rapida_datos))) {
        return None;
    }
    // Sustituto de la segmentación: fondo oscuro de brillo medio (anillo) y página claramente más clara en el centro.
    let g = gris::plano(rh, rw, rapida_datos);
    let borde = anillo(&g, 0.04);
    let med_anillo = mediana_f64(rutinas::memoria::recoger_o_panico(borde.len(), borde.iter().map(|&v| v as f64)));
    let mut centro = Vec::new();
    for y in (rh as f64 * 0.3) as usize..(rh as f64 * 0.7) as usize {
        centro.extend(g.datos[y * rw + (rw as f64 * 0.3) as usize..y * rw + (rw as f64 * 0.7) as usize].iter().map(|&v| v as f64));
    }
    if centro.is_empty() {
        return None;
    }
    let contraste = mediana_f64(centro) - med_anillo;
    if med_anillo > ANILLO_MAX || contraste < CONTRASTE_MIN {
        return None;
    }
    Some(Foto { contraste })
}
