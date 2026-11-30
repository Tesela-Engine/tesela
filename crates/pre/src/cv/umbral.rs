//! `cv2.adaptiveThreshold(MEAN_C, THRESH_BINARY_INV)` con `boxFilter` u8 normalizado y borde replicado.
use ocr::Imagen;

/// Media local k x k (k impar), borde replicado, redondeada como `saturate_cast<uchar>(suma * (1/k²))`.
pub fn caja_media(g: &Imagen, k: usize) -> Vec<u8> {
    let (h, w) = (g.alto, g.ancho);
    let r = k / 2;
    let mut horiz = rutinas::memoria::ceros_o_panico::<u32>(h * w);
    let mut pref = vec![0u32; w + 2 * r + 1];
    for y in 0..h {
        let fila = &g.datos[y * w..(y + 1) * w];
        for i in 0..w + 2 * r {
            let x = (i as isize - r as isize).clamp(0, w as isize - 1) as usize;
            pref[i + 1] = pref[i] + fila[x] as u32;
        }
        for x in 0..w {
            horiz[y * w + x] = pref[x + k] - pref[x];
        }
    }
    let escala = 1.0 / (k * k) as f64;
    let mut sal = rutinas::memoria::ceros_o_panico::<u8>(h * w);
    // ventana vertical deslizante por columna (con el borde replicado)
    let mut col = vec![0u32; w];
    for y in 0..h {
        if y == 0 {
            for dy in -(r as isize)..=(r as isize) {
                let yy = dy.clamp(0, h as isize - 1) as usize;
                for x in 0..w {
                    col[x] += horiz[yy * w + x];
                }
            }
        } else {
            let entra = (y + r).min(h - 1);
            let sale = (y as isize - r as isize - 1).clamp(0, h as isize - 1) as usize;
            for x in 0..w {
                col[x] = col[x] + horiz[entra * w + x] - horiz[sale * w + x];
            }
        }
        for x in 0..w {
            sal[y * w + x] = { const M: f64 = 6755399441055744.0; (((col[x] as f64 * escala) + M) - M).clamp(0.0, 255.0) as u8 };
        }
    }
    sal
}

/// Tinta (255) donde `gris - media <= -delta`.
pub fn adaptativo_media_inv(g: &Imagen, k: usize, delta: i32) -> Imagen {
    let media = caja_media(g, k);
    let datos = rutinas::memoria::recoger_o_panico(g.datos.len(), g.datos.iter().zip(&media).map(|(&s, &m)| if (s as i32 - m as i32) <= -delta { 255 } else { 0 }));
    Imagen { alto: g.alto, ancho: g.ancho, canales: 1, datos }
}
