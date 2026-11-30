//! `geometria.rotar_sin_recorte`: `getRotationMatrix2D` + `warpAffine(INTER_CUBIC, BORDER_CONSTANT blanco)` sobre u8.
//!
//! Misma ruta que OpenCV: inversa de la matriz (`invertAffineTransform`), coordenadas en 1/32 de píxel con
//! `AB_SCALE = 1024` y la tabla bicúbica de 15 bits que ya usa `ocr::cv::warp`.
#![allow(unsafe_code)] // SSE2 de `ventana`: una sola carga con su condición de seguridad
use ocr::Imagen;
use ocr::cv::warp::tabla_cubica;

const INTER_BITS: i32 = 5;
const TAB: i32 = 1 << INTER_BITS;
const AB_BITS: i32 = 10;
const AB_SCALE: f64 = (1 << AB_BITS) as f64;
const COEF_BITS: i32 = 15;

fn cvround(v: f64) -> i32 {
    v.clamp(i32::MIN as f64, i32::MAX as f64).round_ties_even() as i32
}

/// `cv2.getRotationMatrix2D(centro, grados, 1.0)` (2x3, fila mayor).
pub fn matriz_rotacion(cx: f64, cy: f64, grados: f64) -> [f64; 6] {
    let ang = grados * std::f64::consts::PI / 180.0;
    let (alfa, beta) = (ang.cos(), ang.sin());
    [alfa, beta, (1.0 - alfa) * cx - beta * cy, -beta, alfa, beta * cx + (1.0 - alfa) * cy]
}

fn invertir_afin(m: &[f64; 6]) -> [f64; 6] {
    let d = m[0] * m[4] - m[1] * m[3];
    let d = if d != 0.0 { 1.0 / d } else { 0.0 };
    let (a11, a22, a12, a21) = (m[4] * d, m[0] * d, -m[1] * d, -m[3] * d);
    let b1 = -a11 * m[2] - a12 * m[5];
    let b2 = -a21 * m[2] - a22 * m[5];
    [a11, a12, b1, a21, a22, b2]
}

/// Producto punto 4x4 de la ventana bicúbica (4 filas de 4 bytes desde `base`, salto `paso`) con los 16 pesos.
/// SSE2 (línea base de x86_64): `pmaddwd` sobre las 16 muestras; fuera de x86_64, el mismo cálculo escalar.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn ventana(src: &[u8], base: usize, paso: usize, pesos: &[i16; 16]) -> i32 {
    use std::arch::x86_64::*;
    let f = |j: usize| -> [u8; 4] { src[base + j * paso..base + j * paso + 4].try_into().unwrap() };
    let (r0, r1, r2, r3) = (f(0), f(1), f(2), f(3));
    // SAFETY: SSE2 es parte de la línea base de x86_64 (siempre disponible). Las dos cargas de 16 bytes sin alinear
    // leen del arreglo `pesos` de 16 i16 = 32 bytes, completamente dentro de él; el resto opera sobre registros.
    unsafe {
        let g = |r: [u8; 4]| _mm_cvtsi32_si128(i32::from_le_bytes(r));
        let cero = _mm_setzero_si128();
        let (p01, p23) = (_mm_unpacklo_epi32(g(r0), g(r1)), _mm_unpacklo_epi32(g(r2), g(r3)));
        let (a, b) = (_mm_unpacklo_epi8(p01, cero), _mm_unpacklo_epi8(p23, cero));
        let p = pesos.as_ptr() as *const __m128i;
        let (w0, w1) = (_mm_loadu_si128(p), _mm_loadu_si128(p.add(1)));
        let s = _mm_add_epi32(_mm_madd_epi16(a, w0), _mm_madd_epi16(b, w1));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
        _mm_cvtsi128_si32(s)
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn ventana(src: &[u8], base: usize, paso: usize, pesos: &[i16; 16]) -> i32 {
    let mut s = 0i32;
    for j in 0..4 {
        for i in 0..4 {
            s += src[base + j * paso + i] as i32 * pesos[j * 4 + i] as i32;
        }
    }
    s
}

/// `warpAffine` con `m` directa (origen -> destino), bicúbica, borde constante `relleno`.
pub fn warp_afin_cubico(src: &Imagen, m: &[f64; 6], ancho: usize, alto: usize, relleno: u8) -> Imagen {
    let im = invertir_afin(m);
    let c = src.canales;
    let n = alto.checked_mul(ancho).and_then(|p| p.checked_mul(c)).expect("warp_afin_cubico: lienzo demasiado grande");
    if n == 0 {
        // ancho, alto o canales 0: nada que muestrear (y `chunks_exact_mut(0)` entraría en pánico)
        return Imagen { alto, ancho, canales: c, datos: Vec::new() };
    }
    let tab = tabla_cubica();
    let adelta: Vec<i32> = (0..ancho).map(|x| cvround(im[0] * x as f64 * AB_SCALE)).collect();
    let bdelta: Vec<i32> = (0..ancho).map(|x| cvround(im[3] * x as f64 * AB_SCALE)).collect();
    let mut dst = Imagen { alto, ancho, canales: c, datos: rutinas::memoria::llenos_o_panico(n, relleno) };
    if c == 1 {
        crate::par::franjas_mut(&mut dst.datos, ancho, 64, |y0, trozo| filas_plano(src, &im, &adelta, &bdelta, tab, relleno, y0, trozo, ancho));
    } else {
        crate::par::franjas_mut(&mut dst.datos, ancho * c, 64, |y0, trozo| filas_general(src, &im, &adelta, &bdelta, tab, relleno, y0, trozo, ancho));
    }
    dst
}

fn origen_fila(im: &[f64; 6], y: usize) -> (i32, i32) {
    let round_delta = (AB_SCALE as i32) / TAB / 2;
    (
        cvround((im[1] * y as f64 + im[2]) * AB_SCALE).wrapping_add(round_delta),
        cvround((im[4] * y as f64 + im[5]) * AB_SCALE).wrapping_add(round_delta),
    )
}

/// Filas `y0..y0 + salida.len() / ancho` de un plano (1 canal).
#[allow(clippy::too_many_arguments)]
fn filas_plano(src: &Imagen, im: &[f64; 6], adelta: &[i32], bdelta: &[i32], tab: &[[i16; 16]], relleno: u8, y0: usize, salida: &mut [u8], ancho: usize) {
    let (sw, sh) = (src.ancho as i64, src.alto as i64);
    let redondeo = 1i32 << (COEF_BITS - 1);
    // Límites exclusivos del atajo (la ventana 4x4 entera dentro): con un lado < 4 valen 0 y ningún píxel lo toma. Antes
    // eran `(lado - 4).max(-1) as u32`, que con un lado < 4 daba `u32::MAX` y mandaba todo al atajo (pánico al indexar).
    let (lim_x, lim_y) = ((sw - 3).max(0) as u32, (sh - 3).max(0) as u32);
    for (n, fila) in salida.chunks_exact_mut(ancho).enumerate() {
        let (x0, yy0) = origen_fila(im, y0 + n);
        for (x, d) in fila.iter_mut().enumerate() {
            let xi = x0.wrapping_add(adelta[x]) >> (AB_BITS - INTER_BITS);
            let yi = yy0.wrapping_add(bdelta[x]) >> (AB_BITS - INTER_BITS);
            let sx = (xi >> INTER_BITS).clamp(-32768, 32767) - 1;
            let sy = (yi >> INTER_BITS).clamp(-32768, 32767) - 1;
            let pesos = &tab[(((yi & (TAB - 1)) * TAB) + (xi & (TAB - 1))) as usize];
            if (sx as u32) < lim_x && (sy as u32) < lim_y {
                let s = ventana(&src.datos, sy as usize * src.ancho + sx as usize, src.ancho, pesos);
                *d = ((s + redondeo) >> COEF_BITS).clamp(0, 255) as u8;
                continue;
            }
            let (sx, sy) = (sx as i64, sy as i64);
            if sx >= sw || sx + 4 <= 0 || sy >= sh || sy + 4 <= 0 {
                *d = relleno; // todo el soporte cae fuera: valor del borde
                continue;
            }
            let mut s = 0i32;
            for j in 0..4i64 {
                for i in 0..4i64 {
                    let (xx, yy) = (sx + i, sy + j);
                    let v = if xx >= 0 && xx < sw && yy >= 0 && yy < sh { src.datos[(yy * sw + xx) as usize] } else { relleno };
                    s += v as i32 * pesos[(j * 4 + i) as usize] as i32;
                }
            }
            *d = ((s + redondeo) >> COEF_BITS).clamp(0, 255) as u8;
        }
    }
}

/// Camino general (varios canales), idéntico al plano pero muestra a muestra.
#[allow(clippy::too_many_arguments)]
fn filas_general(src: &Imagen, im: &[f64; 6], adelta: &[i32], bdelta: &[i32], tab: &[[i16; 16]], relleno: u8, y0: usize, salida: &mut [u8], ancho: usize) {
    let c = src.canales;
    let (sw, sh) = (src.ancho as i64, src.alto as i64);
    let redondeo = 1i32 << (COEF_BITS - 1);
    for (n, fila) in salida.chunks_exact_mut(ancho * c).enumerate() {
        let (x0, yy0) = origen_fila(im, y0 + n);
        for x in 0..ancho {
            let xi = x0.wrapping_add(adelta[x]) >> (AB_BITS - INTER_BITS);
            let yi = yy0.wrapping_add(bdelta[x]) >> (AB_BITS - INTER_BITS);
            let sx = ((xi >> INTER_BITS) as i64).clamp(-32768, 32767) - 1;
            let sy = ((yi >> INTER_BITS) as i64).clamp(-32768, 32767) - 1;
            if sx >= sw || sx + 4 <= 0 || sy >= sh || sy + 4 <= 0 {
                continue; // todo el soporte cae fuera: valor del borde
            }
            let pesos = &tab[(((yi & (TAB - 1)) * TAB) + (xi & (TAB - 1))) as usize];
            let dentro = sx >= 0 && sy >= 0 && sx + 4 <= sw && sy + 4 <= sh;
            for k in 0..c {
                let mut s = 0i32;
                for j in 0..4i64 {
                    let yy = sy + j;
                    for i in 0..4i64 {
                        let xx = sx + i;
                        let v = if dentro || (xx >= 0 && xx < sw && yy >= 0 && yy < sh) {
                            src.datos[(yy as usize * src.ancho + xx as usize) * c + k]
                        } else {
                            relleno
                        };
                        s += v as i32 * pesos[(j * 4 + i) as usize] as i32;
                    }
                }
                fila[x * c + k] = ((s + redondeo) >> COEF_BITS).clamp(0, 255) as u8;
            }
        }
    }
}

/// `geometria.rotar_sin_recorte(img, grados)`: positivo = antihorario, el lienzo crece, borde blanco.
pub fn rotar_sin_recorte(img: &Imagen, grados: f64) -> Imagen {
    // Un ángulo no finito no define giro (y daría un lienzo de 0x0): la imagen sale igual.
    if !grados.is_finite() || grados.abs() < 1e-7 {
        return img.clone();
    }
    let (alto, ancho) = (img.alto as f64, img.ancho as f64);
    let (cx, cy) = (ancho / 2.0, alto / 2.0);
    let mut m = matriz_rotacion(cx, cy, grados);
    let (coseno, seno) = (m[0].abs(), m[1].abs());
    let nuevo_ancho = (alto * seno + ancho * coseno).ceil() as usize;
    let nuevo_alto = (alto * coseno + ancho * seno).ceil() as usize;
    m[2] += nuevo_ancho as f64 / 2.0 - cx;
    m[5] += nuevo_alto as f64 / 2.0 - cy;
    if crate::cv::gris::es_gris_bgr(img) {
        // página gris guardada como BGR: se gira UN canal y se replica (idéntico bit a bit)
        let g = warp_afin_cubico(&crate::cv::gris::canal(img, 0), &m, nuevo_ancho, nuevo_alto, 255);
        return crate::cv::gris::replicar(&g);
    }
    warp_afin_cubico(img, &m, nuevo_ancho, nuevo_alto, 255)
}
