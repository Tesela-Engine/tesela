//! Entrada del reconocedor (recorte en perspectiva, alto 48, normalización) y agrupado en lotes, como
//! `reconocimiento.py` de Legere; más el agrupado SIN relleno que propone Tesela.
use crate::cv::resize::redimensionar_lineal;
use crate::cv::warp::{transformada_perspectiva, warp_perspectiva_cubica};
use crate::{Error, Imagen};

pub const ALTO_REC: usize = 48;
pub const ANCHO_BASE: usize = 320;
pub const ANCHO_TOPE: usize = 1600;
pub const PASO_ANCHO_LOTE: usize = 64;
pub const LOTE_DEFECTO: usize = 8;
pub const FACTOR_LIENZO_MAX: usize = 2;
pub const PX_LOTE_MAX: usize = 3200;

/// `recortar_caja` (get_rotate_crop_image): warp cúbico de la caja a un rectángulo; una línea vertical se tumba.
pub fn recortar_caja(img: &Imagen, caja: &[[f32; 2]; 4]) -> Result<Imagen, Error> {
    let norma = |a: [f32; 2], b: [f32; 2]| {
        let (dx, dy) = (a[0] - b[0], a[1] - b[1]);
        (dx * dx + dy * dy).sqrt()
    };
    let lado = |v: f32| -> Result<usize, Error> {
        if !v.is_finite() || v > 1.0e6 {
            return Err(Error::Limite("caja con lado no finito o enorme".into()));
        }
        Ok((v as usize).max(1))
    };
    let ancho = lado(norma(caja[0], caja[1]).max(norma(caja[2], caja[3])))?;
    let alto = lado(norma(caja[0], caja[3]).max(norma(caja[1], caja[2])))?;
    let destino = [[0.0, 0.0], [ancho as f32, 0.0], [ancho as f32, alto as f32], [0.0, alto as f32]];
    let m = transformada_perspectiva(caja, &destino)?;
    let recorte = warp_perspectiva_cubica(img, &m, ancho, alto)?;
    if recorte.alto as f64 / recorte.ancho.max(1) as f64 >= 1.5 {
        return Ok(recorte.rot90());
    }
    Ok(recorte)
}

/// Ancho que ocupa el recorte al llevarlo a alto 48: `ceil(48 * w / h)`, al menos 1.
pub fn ancho_a_alto_48(alto: usize, ancho: usize) -> usize {
    ((ALTO_REC as f64 * ancho as f64 / alto.max(1) as f64).ceil() as usize).max(1)
}

/// `normalizar_recorte`: resize a alto 48 (ancho acotado por el lienzo), `(x/255 - 0.5)/0.5`, CHW con relleno de
/// ceros a la derecha hasta `ancho_lote`. Devuelve `(tensor [3, 48, ancho_lote], ancho_contenido)`.
pub fn normalizar_recorte(recorte: &Imagen, ancho_lote: usize) -> Result<(Vec<f32>, usize), Error> {
    if recorte.canales != 3 {
        return Err(Error::Formato("el rec espera BGR de 3 canales".into()));
    }
    let ancho_r = ancho_a_alto_48(recorte.alto, recorte.ancho).min(ancho_lote).max(1);
    let redim = redimensionar_lineal(recorte, ancho_r, ALTO_REC)?;
    let mut t = vec![0f32; 3 * ALTO_REC * ancho_lote];
    let tabla: Vec<f32> = (0..256).map(|v| ((v as f32 / 255.0f32) - 0.5f32) / 0.5f32).collect();
    for c in 0..3 {
        for y in 0..ALTO_REC {
            let fila = &mut t[(c * ALTO_REC + y) * ancho_lote..(c * ALTO_REC + y) * ancho_lote + ancho_r];
            for (x, d) in fila.iter_mut().enumerate() {
                *d = tabla[redim.datos[(y * ancho_r + x) * 3 + c] as usize];
            }
        }
    }
    Ok((t, ancho_r))
}

/// Ancho del lienzo del lote en la rejilla [320, 384, ..., 1600].
pub fn ancho_lote_bucket(ratio_max: f64) -> usize {
    let bruto = (ALTO_REC as f64 * ratio_max.max(1.0)).ceil() as usize;
    let rejilla = PASO_ANCHO_LOTE * bruto.div_ceil(PASO_ANCHO_LOTE);
    ANCHO_TOPE.min(ANCHO_BASE.max(rejilla))
}

/// Un lote: índices de línea y ancho del lienzo.
pub type Lote = (Vec<usize>, usize);

/// `_lotes` + `_partir_por_pixeles` de Legere (el agrupado ACTUAL, con relleno hasta el lienzo del lote).
pub fn agrupar_con_relleno(ratios: &[f64], lote_max: usize, px_max: usize) -> Vec<Lote> {
    let mut orden: Vec<usize> = (0..ratios.len()).collect();
    orden.sort_by(|&a, &b| ratios[a].total_cmp(&ratios[b]));
    let mut lotes: Vec<Lote> = Vec::new();
    let mut actual: Vec<usize> = Vec::new();
    for &i in &orden {
        if !actual.is_empty()
            && (actual.len() >= lote_max || ancho_lote_bucket(ratios[i]) > FACTOR_LIENZO_MAX * ancho_lote_bucket(ratios[actual[0]]))
        {
            let ancho = ancho_lote_bucket(ratios[*actual.last().unwrap_or(&0)]);
            lotes.push((std::mem::take(&mut actual), ancho));
        }
        actual.push(i);
    }
    if !actual.is_empty() {
        let ancho = ancho_lote_bucket(ratios[*actual.last().unwrap_or(&0)]);
        lotes.push((actual, ancho));
    }
    if px_max == 0 {
        return lotes;
    }
    let mut salida = Vec::new();
    for (idx, ancho) in lotes {
        let n = (px_max / ancho).max(1);
        for trozo in idx.chunks(n) {
            salida.push((trozo.to_vec(), ancho));
        }
    }
    salida
}

/// Agrupado SIN relleno: solo líneas con EXACTAMENTE el mismo ancho (a alto 48) comparten lote, hasta `lote_max`.
/// Los grupos salen por ancho creciente. Ninguna línea calcula una sola columna de más.
pub fn agrupar_sin_relleno(anchos: &[usize], lote_max: usize) -> Vec<Lote> {
    let mut orden: Vec<usize> = (0..anchos.len()).collect();
    orden.sort_by_key(|&i| anchos[i]);
    let mut lotes: Vec<Lote> = Vec::new();
    for i in orden {
        match lotes.last_mut() {
            Some((idx, a)) if *a == anchos[i] && idx.len() < lote_max.max(1) => idx.push(i),
            _ => lotes.push((vec![i], anchos[i])),
        }
    }
    lotes
}

/// Columnas de lienzo que calcula el reconocedor: con relleno (suma de B x ancho_lote) y las útiles (suma de anchos).
pub fn columnas_con_relleno(lotes: &[Lote]) -> usize {
    lotes.iter().map(|(idx, ancho)| idx.len() * ancho).sum()
}
