//! `cv2.getPerspectiveTransform` + `cv2.warpPerspective(..., INTER_CUBIC, BORDER_REPLICATE)` sobre uint8.
//!
//! Misma ruta que OpenCV: matriz inversa por cofactores en f64, coordenadas en 1/32 de píxel (INTER_BITS = 5) y
//! tabla bicúbica de punto fijo de 15 bits (A = -0.75) con la corrección de suma.
use crate::{Error, Imagen};
use std::sync::OnceLock;

const INTER_BITS: i32 = 5;
const TAB: i32 = 1 << INTER_BITS;
const COEF_BITS: i32 = 15;
const COEF_ESCALA: i32 = 1 << COEF_BITS;

/// Resuelve el sistema 8x8 de `getPerspectiveTransform` (eliminación gaussiana con pivote parcial).
pub fn transformada_perspectiva(src: &[[f32; 2]; 4], dst: &[[f32; 2]; 4]) -> Result<[f64; 9], Error> {
    let mut a = [[0f64; 9]; 8];
    for i in 0..4 {
        // OpenCV multiplica los Point2f en f32 antes de guardar en la matriz de f64
        let (sx, sy, dx, dy) = (src[i][0], src[i][1], dst[i][0], dst[i][1]);
        a[i] = [sx as f64, sy as f64, 1.0, 0.0, 0.0, 0.0, (-sx * dx) as f64, (-sy * dx) as f64, dx as f64];
        a[i + 4] = [0.0, 0.0, 0.0, sx as f64, sy as f64, 1.0, (-sx * dy) as f64, (-sy * dy) as f64, dy as f64];
    }
    // LUImpl de OpenCV (cv::solve con DECOMP_LU, el valor por defecto de getPerspectiveTransform)
    for i in 0..8 {
        let mut k = i;
        for j in i + 1..8 {
            if a[j][i].abs() > a[k][i].abs() {
                k = j;
            }
        }
        if a[k][i].abs() < f64::EPSILON * 1000.0 {
            return Err(Error::Formato("caja degenerada: la transformada de perspectiva es singular".into()));
        }
        if k != i {
            for j in i..9 {
                let t = a[i][j];
                a[i][j] = a[k][j];
                a[k][j] = t;
            }
        }
        let d = -1.0 / a[i][i];
        for j in i + 1..8 {
            let alfa = a[j][i] * d;
            for k in i + 1..8 {
                a[j][k] += alfa * a[i][k];
            }
            a[j][8] += alfa * a[i][8];
        }
    }
    let mut m = [0f64; 9];
    for i in (0..8).rev() {
        let mut s = a[i][8];
        for k in i + 1..8 {
            s -= a[i][k] * m[k];
        }
        m[i] = s / a[i][i];
    }
    m[8] = 1.0;
    Ok(m)
}

/// Inversa 3x3 con la fórmula de cofactores de `cv::invert` (DECOMP_LU, 3x3).
pub fn invertir_3x3(s: &[f64; 9]) -> Option<[f64; 9]> {
    let g = |i: usize, j: usize| s[i * 3 + j];
    let det = g(0, 0) * (g(1, 1) * g(2, 2) - g(1, 2) * g(2, 1)) - g(0, 1) * (g(1, 0) * g(2, 2) - g(1, 2) * g(2, 0))
        + g(0, 2) * (g(1, 0) * g(2, 1) - g(1, 1) * g(2, 0));
    if det == 0.0 {
        return None;
    }
    let d = 1.0 / det;
    Some([
        (g(1, 1) * g(2, 2) - g(1, 2) * g(2, 1)) * d,
        (g(0, 2) * g(2, 1) - g(0, 1) * g(2, 2)) * d,
        (g(0, 1) * g(1, 2) - g(0, 2) * g(1, 1)) * d,
        (g(1, 2) * g(2, 0) - g(1, 0) * g(2, 2)) * d,
        (g(0, 0) * g(2, 2) - g(0, 2) * g(2, 0)) * d,
        (g(0, 2) * g(1, 0) - g(0, 0) * g(1, 2)) * d,
        (g(1, 0) * g(2, 1) - g(1, 1) * g(2, 0)) * d,
        (g(0, 1) * g(2, 0) - g(0, 0) * g(2, 1)) * d,
        (g(0, 0) * g(1, 1) - g(0, 1) * g(1, 0)) * d,
    ])
}

fn coef_cubicos(x: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let c0 = ((A * (x + 1.0) - 5.0 * A) * (x + 1.0) + 8.0 * A) * (x + 1.0) - 4.0 * A;
    let c1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let c2 = ((A + 2.0) * (1.0 - x) - (A + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
    [c0, c1, c2, 1.0 - c0 - c1 - c2]
}

fn redondear_i16(v: f32) -> i16 {
    (v.round_ties_even() as i32).clamp(-32768, 32767) as i16
}

/// Tabla pública de 32x32 celdas x 16 pesos (índice `fracY * 32 + fracX`), para otras primitivas bicúbicas (`warpAffine`).
pub fn tabla_cubica() -> &'static Vec<[i16; 16]> {
    tabla()
}

/// Tabla de 32x32 celdas x 16 pesos (índice `fracY * 32 + fracX`).
fn tabla() -> &'static Vec<[i16; 16]> {
    static T: OnceLock<Vec<[i16; 16]>> = OnceLock::new();
    T.get_or_init(|| {
        let esc = 1.0f32 / TAB as f32;
        let uno: Vec<[f32; 4]> = (0..TAB).map(|i| coef_cubicos(i as f32 * esc)).collect();
        let mut tab = Vec::with_capacity((TAB * TAB) as usize);
        for i in 0..TAB as usize {
            for j in 0..TAB as usize {
                let mut it = [0i16; 16];
                let mut suma = 0i32;
                for k1 in 0..4 {
                    let vy = uno[i][k1];
                    for k2 in 0..4 {
                        let v = vy * uno[j][k2];
                        let q = redondear_i16(v * COEF_ESCALA as f32);
                        it[k1 * 4 + k2] = q;
                        suma += q as i32;
                    }
                }
                if suma != COEF_ESCALA {
                    let dif = suma - COEF_ESCALA;
                    let (mut max_i, mut min_i) = (2 * 4 + 2, 2 * 4 + 2);
                    for k1 in 2..4 {
                        for k2 in 2..4 {
                            let ix = k1 * 4 + k2;
                            if it[ix] < it[min_i] {
                                min_i = ix;
                            } else if it[ix] > it[max_i] {
                                max_i = ix;
                            }
                        }
                    }
                    if dif < 0 {
                        it[max_i] = (it[max_i] as i32 - dif) as i16;
                    } else {
                        it[min_i] = (it[min_i] as i32 - dif) as i16;
                    }
                }
                tab.push(it);
            }
        }
        tab
    })
}

#[inline]
fn pix(v: f64) -> i32 {
    // cvRound(double) acotado a i32
    // mitad al par con el truco del número mágico (|v| < 2^51 tras el recorte): sin llamada a libm
    const MAGICO: f64 = 6755399441055744.0;
    let v = v.clamp(i32::MIN as f64, i32::MAX as f64);
    ((v + MAGICO) - MAGICO) as i32
}

/// `warpPerspective` con `m` = transformada directa (origen -> destino), tamaño de salida `ancho` x `alto`.
pub fn warp_perspectiva_cubica(src: &Imagen, m: &[f64; 9], ancho: usize, alto: usize) -> Result<Imagen, Error> {
    if src.alto == 0 || src.ancho == 0 || ancho == 0 || alto == 0 {
        return Err(Error::Formato("warp con dimensión cero".into()));
    }
    let im = invertir_3x3(m).ok_or_else(|| Error::Formato("matriz singular".into()))?;
    let mut dst = Imagen::nueva(alto, ancho, src.canales)?;
    let tab = tabla();
    let c = src.canales;
    let (sw, sh) = (src.ancho as i64, src.alto as i64);
    // bloques de OpenCV: la suma X0 + M0*x1 se hace relativa al inicio del bloque
    let bh0 = (32 / 2).min(alto);
    let bw0 = (32 * 32 / bh0).min(ancho);
    let mut xb = 0;
    while xb < ancho {
        let bw = bw0.min(ancho - xb);
        for y in 0..alto {
            let x0 = im[0] * xb as f64 + im[1] * y as f64 + im[2];
            let y0 = im[3] * xb as f64 + im[4] * y as f64 + im[5];
            let w0 = im[6] * xb as f64 + im[7] * y as f64 + im[8];
            for x1 in 0..bw {
                let mut w = w0 + im[6] * x1 as f64;
                w = if w != 0.0 { TAB as f64 / w } else { 0.0 };
                let fx = ((x0 + im[0] * x1 as f64) * w).clamp(i32::MIN as f64, i32::MAX as f64);
                let fy = ((y0 + im[3] * x1 as f64) * w).clamp(i32::MIN as f64, i32::MAX as f64);
                let (xi, yi) = (pix(fx), pix(fy));
                let sx = ((xi >> INTER_BITS) as i64).clamp(-32768, 32767) - 1;
                let sy = ((yi >> INTER_BITS) as i64).clamp(-32768, 32767) - 1;
                let pesos = &tab[(((yi & (TAB - 1)) * TAB) + (xi & (TAB - 1))) as usize];
                let salida = (y * ancho + xb + x1) * c;
                let dentro = sx >= 0 && sy >= 0 && sx + 4 <= sw && sy + 4 <= sh;
                if dentro && c == 3 {
                    let paso = src.ancho * 3;
                    let base0 = sy as usize * paso + sx as usize * 3;
                    let (mut s0, mut s1, mut s2) = (0i32, 0i32, 0i32);
                    for j in 0..4 {
                        let r = &src.datos[base0 + j * paso..base0 + j * paso + 12];
                        for i in 0..4 {
                            let w = pesos[j * 4 + i] as i32;
                            s0 += r[i * 3] as i32 * w;
                            s1 += r[i * 3 + 1] as i32 * w;
                            s2 += r[i * 3 + 2] as i32 * w;
                        }
                    }
                    let redondeo = 1 << (COEF_BITS - 1);
                    dst.datos[salida] = ((s0 + redondeo) >> COEF_BITS).clamp(0, 255) as u8;
                    dst.datos[salida + 1] = ((s1 + redondeo) >> COEF_BITS).clamp(0, 255) as u8;
                    dst.datos[salida + 2] = ((s2 + redondeo) >> COEF_BITS).clamp(0, 255) as u8;
                    continue;
                }
                for k in 0..c {
                    let mut suma = 0i32;
                    for j in 0..4i64 {
                        let fila = if dentro { sy + j } else { (sy + j).clamp(0, sh - 1) } as usize;
                        let base = fila * src.ancho * c;
                        for i in 0..4i64 {
                            let col = if dentro { sx + i } else { (sx + i).clamp(0, sw - 1) } as usize;
                            suma += src.datos[base + col * c + k] as i32 * pesos[(j * 4 + i) as usize] as i32;
                        }
                    }
                    dst.datos[salida + k] = ((suma + (1 << (COEF_BITS - 1))) >> COEF_BITS).clamp(0, 255) as u8;
                }
            }
        }
        xb += bw0;
    }
    Ok(dst)
}
