//! `diagnostico.diagnosticar`: métricas baratas y banderas que deciden qué receta corre.
//!
//! No se porta la detección de foto (`foto.detectar_foto`, con UVDoc opcional) ni el contraste de color (`_contraste_color`,
//! solo para páginas a color con bajo contraste): la página se trata como escaneo plano.
use crate::cv::{area, filtros, gris, morf};
use crate::skew::estimar_skew;
use ocr::Imagen;

pub const UMBRAL_OSCURA: f64 = 90.0;
pub const UMBRAL_LAVADA: f64 = 180.0;
pub const UMBRAL_BAJO_CONTRASTE: f64 = 100.0;
pub const UMBRAL_SIN_TINTA: f64 = 15.0;
pub const UMBRAL_TINTA_TENUE: f64 = 6.0;
pub const UMBRAL_BORROSA: f64 = 1.5;
pub const UMBRAL_RUIDOSA: f64 = 4.0;
pub const UMBRAL_SOMBRA: f64 = 30.0;
const LADO_TRABAJO: usize = 1600;
const LADO_FONDO: usize = 128;

#[derive(Clone, Debug, Default)]
pub struct Diagnostico {
    pub brillo: f64,
    pub contraste: f64,
    pub contraste_tinta: f64,
    pub nitidez: f64,
    pub ruido: f64,
    pub sombra: f64,
    pub skew: f64,
    pub oscura: bool,
    pub lavada: bool,
    pub bajo_contraste: bool,
    pub tinta_tenue: bool,
    pub borrosa: bool,
    pub ruidosa: bool,
    pub iluminacion_desigual: bool,
}

fn contraste_tinta(g: &Imagen) -> f64 {
    let tinta = morf::erosionar(g, 3, 3);
    (filtros::percentil_u8(&g.datos, 80.0) - filtros::percentil_u8(&tinta.datos, 0.5)).max(0.0)
}

fn contraste_tinta_suave(g: &Imagen) -> f64 {
    let suave = filtros::gauss_u8(g, 1.5);
    let minimo = morf::erosionar(&suave, 3, 3);
    (filtros::percentil_u8(&suave.datos, 80.0) - filtros::percentil_u8(&minimo.datos, 0.5)).max(0.0)
}

/// Rango p95-p5 del fondo de iluminación (gris reducido, tinta suprimida y gaussiano grande).
fn sombra(g: &Imagen) -> f64 {
    let chico = morf::dilatar(&area::reducir_lado(g, LADO_FONDO), 3, 3);
    let sigma = chico.alto.max(chico.ancho) as f64 / 12.0;
    let fondo = filtros::gauss_u8(&chico, sigma);
    let p = filtros::percentiles_u8(&fondo.datos, &[5.0, 95.0]);
    p[1] - p[0]
}

/// Diagnóstico de una imagen BGR (o gris) ya ingerida.
pub fn diagnosticar(img: &Imagen) -> Diagnostico {
    let propio;
    let gr: &Imagen = if img.canales == 1 {
        img
    } else {
        propio = gris::bgr_a_gris(img);
        &propio
    };
    let g = area::reducir_lado(gr, LADO_TRABAJO);
    let (brillo, contraste) = filtros::media_desv(&g.datos);
    let ct = contraste_tinta(&g);
    let bajo_contraste = UMBRAL_SIN_TINTA <= ct && ct < UMBRAL_BAJO_CONTRASTE;
    let tinta_tenue = ct < UMBRAL_SIN_TINTA && contraste_tinta_suave(&g) >= UMBRAL_TINTA_TENUE;
    let lap = filtros::laplaciano3_desv(&g);
    let nitidez = lap * lap / (contraste.max(5.0) * contraste.max(5.0));
    let mediana = filtros::mediana3(&g);
    let ruido = filtros::media_absdiff(&g.datos, &mediana.datos);
    let sombra = sombra(&g);
    let skew = estimar_skew(&g);
    Diagnostico {
        brillo,
        contraste,
        contraste_tinta: ct,
        nitidez,
        ruido,
        sombra,
        skew,
        oscura: brillo < UMBRAL_OSCURA,
        lavada: brillo > UMBRAL_LAVADA && bajo_contraste,
        bajo_contraste,
        tinta_tenue,
        borrosa: nitidez < UMBRAL_BORROSA,
        ruidosa: ruido > UMBRAL_RUIDOSA,
        iluminacion_desigual: sombra > UMBRAL_SOMBRA,
    }
}
