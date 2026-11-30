//! Operaciones por canal y de vecindad sobre ventanas de filas NCHWc16 (las que las rutinas de convolución no cubren):
//! MaxPool 2x2 de paso 1 (SAME_UPPER), producto por canal (compuerta SE) y suma por canal (ReduceMean).
//! Todas reciben `nb` bloques de 16 canales con paso `*_cbs` entre bloques, como `ejecutar_ventana`.
#![allow(unsafe_op_in_unsafe_fn)]
use crate::densa::chequea_ventana;
use crate::{BLOQUE, ErrorRutinas, chequea, hay_avx2, hay_avx512};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// MaxPool 2x2, paso 1, relleno SAME_UPPER (el relleno es -inf: se ignora) sobre una ventana de `h` filas.
/// La salida tiene `h - 1` filas, o `h` si `con_pie` (la ventana termina en la última fila de la imagen y la última
/// fila de salida usa solo la fila de entrada). En el ancho, la última columna usa solo la suya.
pub fn maxpool2x2(
    nb: usize,
    h: usize,
    w: usize,
    entrada: &[f32],
    ent_cbs: usize,
    salida: &mut [f32],
    sal_cbs: usize,
    con_pie: bool,
) -> Result<(), ErrorRutinas> {
    if h == 0 || w == 0 || nb == 0 || (!con_pie && h < 2) {
        return Err(ErrorRutinas::Forma("ventana vacía para maxpool".into()));
    }
    let oh = if con_pie { h } else { h - 1 };
    chequea_ventana("entrada", nb, ent_cbs, crate::prod(&[h, w, BLOQUE]), entrada.len())?;
    chequea_ventana("salida", nb, sal_cbs, crate::prod(&[oh, w, BLOQUE]), salida.len())?;
    #[cfg(target_arch = "x86_64")]
    if hay_avx512() {
        // SAFETY: AVX-512F confirmado; `chequea_ventana` comprobó que los bloques caben con el paso dado.
        unsafe { maxpool_avx(nb, h, w, oh, entrada.as_ptr(), ent_cbs, salida.as_mut_ptr(), sal_cbs) };
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    if hay_avx2() {
        // SAFETY: AVX2+FMA confirmados; los tamaños se comprobaron arriba.
        unsafe { a2::maxpool_avx2(nb, h, w, oh, entrada.as_ptr(), ent_cbs, salida.as_mut_ptr(), sal_cbs) };
        return Ok(());
    }
    maxpool_escalar(nb, h, w, oh, entrada, ent_cbs, salida, sal_cbs);
    Ok(())
}

pub fn maxpool_escalar(nb: usize, h: usize, w: usize, oh: usize, e: &[f32], ec: usize, s: &mut [f32], sc: usize) {
    for b in 0..nb {
        for y in 0..oh {
            for x in 0..w {
                for j in 0..BLOQUE {
                    let mut m = f32::NEG_INFINITY;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let (iy, ix) = (y + dy, x + dx);
                            if iy < h && ix < w {
                                m = m.max(e[b * ec + (iy * w + ix) * BLOQUE + j]);
                            }
                        }
                    }
                    s[b * sc + (y * w + x) * BLOQUE + j] = m;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn maxpool_avx(nb: usize, h: usize, w: usize, oh: usize, e: *const f32, ec: usize, s: *mut f32, sc: usize) {
    for b in 0..nb {
        for y in 0..oh {
            let r0 = e.add(b * ec + y * w * BLOQUE);
            let r1 = if y + 1 < h { r0.add(w * BLOQUE) } else { r0 };
            let o = s.add(b * sc + y * w * BLOQUE);
            for x in 0..w - 1 {
                let a = _mm512_max_ps(_mm512_loadu_ps(r0.add(x * BLOQUE)), _mm512_loadu_ps(r0.add((x + 1) * BLOQUE)));
                let c = _mm512_max_ps(_mm512_loadu_ps(r1.add(x * BLOQUE)), _mm512_loadu_ps(r1.add((x + 1) * BLOQUE)));
                _mm512_storeu_ps(o.add(x * BLOQUE), _mm512_max_ps(a, c));
            }
            let x = w - 1;
            let a = _mm512_loadu_ps(r0.add(x * BLOQUE));
            let c = _mm512_loadu_ps(r1.add(x * BLOQUE));
            _mm512_storeu_ps(o.add(x * BLOQUE), _mm512_max_ps(a, c));
        }
    }
}

/// `salida = entrada * compuerta[canal]` sobre `filas` filas (compuerta de `nb·16` valores).
pub fn mul_canal(
    nb: usize,
    filas: usize,
    w: usize,
    entrada: &[f32],
    ent_cbs: usize,
    salida: &mut [f32],
    sal_cbs: usize,
    compuerta: &[f32],
) -> Result<(), ErrorRutinas> {
    chequea("compuerta", crate::prod(&[nb, BLOQUE]), compuerta.len())?;
    chequea_ventana("entrada", nb, ent_cbs, crate::prod(&[filas, w, BLOQUE]), entrada.len())?;
    chequea_ventana("salida", nb, sal_cbs, crate::prod(&[filas, w, BLOQUE]), salida.len())?;
    let n = filas * w;
    #[cfg(target_arch = "x86_64")]
    if hay_avx512() {
        // SAFETY: AVX-512F confirmado; los tamaños se comprobaron arriba.
        unsafe { mul_avx(nb, n, entrada.as_ptr(), ent_cbs, salida.as_mut_ptr(), sal_cbs, compuerta.as_ptr()) };
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    if hay_avx2() {
        // SAFETY: AVX2+FMA confirmados; los tamaños se comprobaron arriba.
        unsafe { a2::mul_avx2(nb, n, entrada.as_ptr(), ent_cbs, salida.as_mut_ptr(), sal_cbs, compuerta.as_ptr()) };
        return Ok(());
    }
    for b in 0..nb {
        for p in 0..n {
            for j in 0..BLOQUE {
                salida[b * sal_cbs + p * BLOQUE + j] = entrada[b * ent_cbs + p * BLOQUE + j] * compuerta[b * BLOQUE + j];
            }
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn mul_avx(nb: usize, n: usize, e: *const f32, ec: usize, s: *mut f32, sc: usize, g: *const f32) {
    for b in 0..nb {
        let gv = _mm512_loadu_ps(g.add(b * BLOQUE));
        let (eb, sb) = (e.add(b * ec), s.add(b * sc));
        for p in 0..n {
            _mm512_storeu_ps(sb.add(p * BLOQUE), _mm512_mul_ps(_mm512_loadu_ps(eb.add(p * BLOQUE)), gv));
        }
    }
}

/// Suma por canal de `filas` filas, en orden fijo: cada fila se acumula en 16 carriles f32 de izquierda a derecha y
/// el resultado de la fila se suma a `acc` (f64). `acc` tiene `nb·16` valores y se ACUMULA (no se pone a cero).
pub fn sumar_canal(nb: usize, filas: usize, w: usize, datos: &[f32], cbs: usize, acc: &mut [f64]) -> Result<(), ErrorRutinas> {
    chequea("acumulador", crate::prod(&[nb, BLOQUE]), acc.len())?;
    chequea_ventana("datos", nb, cbs, crate::prod(&[filas, w, BLOQUE]), datos.len())?;
    #[cfg(target_arch = "x86_64")]
    if hay_avx512() {
        // SAFETY: AVX-512F confirmado; los tamaños se comprobaron arriba.
        unsafe { sumar_avx(nb, filas, w, datos.as_ptr(), cbs, acc) };
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    if hay_avx2() {
        // SAFETY: AVX2+FMA confirmados; los tamaños se comprobaron arriba.
        unsafe { a2::sumar_avx2(nb, filas, w, datos.as_ptr(), cbs, acc) };
        return Ok(());
    }
    for b in 0..nb {
        for y in 0..filas {
            let mut lane = [0.0f32; BLOQUE];
            for x in 0..w {
                for (j, l) in lane.iter_mut().enumerate() {
                    *l += datos[b * cbs + (y * w + x) * BLOQUE + j];
                }
            }
            for (j, l) in lane.iter().enumerate() {
                acc[b * BLOQUE + j] += *l as f64;
            }
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sumar_avx(nb: usize, filas: usize, w: usize, d: *const f32, cbs: usize, acc: &mut [f64]) {
    for b in 0..nb {
        for y in 0..filas {
            let fila = d.add(b * cbs + y * w * BLOQUE);
            let mut s = _mm512_setzero_ps();
            for x in 0..w {
                s = _mm512_add_ps(s, _mm512_loadu_ps(fila.add(x * BLOQUE)));
            }
            let mut v = [0.0f32; BLOQUE];
            _mm512_storeu_ps(v.as_mut_ptr(), s);
            for (j, l) in v.iter().enumerate() {
                acc[b * BLOQUE + j] += *l as f64;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod a2 {
    use super::*;
    use crate::avx2::*;

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn maxpool_avx2(nb: usize, h: usize, w: usize, oh: usize, e: *const f32, ec: usize, s: *mut f32, sc: usize) {
        for b in 0..nb {
            for y in 0..oh {
                let r0 = e.add(b * ec + y * w * BLOQUE);
                let r1 = if y + 1 < h { r0.add(w * BLOQUE) } else { r0 };
                let o = s.add(b * sc + y * w * BLOQUE);
                for x in 0..w - 1 {
                    let a = v_max_ps(v_loadu_ps(r0.add(x * BLOQUE)), v_loadu_ps(r0.add((x + 1) * BLOQUE)));
                    let c = v_max_ps(v_loadu_ps(r1.add(x * BLOQUE)), v_loadu_ps(r1.add((x + 1) * BLOQUE)));
                    v_storeu_ps(o.add(x * BLOQUE), v_max_ps(a, c));
                }
                let x = w - 1;
                let a = v_loadu_ps(r0.add(x * BLOQUE));
                let c = v_loadu_ps(r1.add(x * BLOQUE));
                v_storeu_ps(o.add(x * BLOQUE), v_max_ps(a, c));
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn mul_avx2(nb: usize, n: usize, e: *const f32, ec: usize, s: *mut f32, sc: usize, g: *const f32) {
        for b in 0..nb {
            let gv = v_loadu_ps(g.add(b * BLOQUE));
            let (eb, sb) = (e.add(b * ec), s.add(b * sc));
            for p in 0..n {
                v_storeu_ps(sb.add(p * BLOQUE), v_mul_ps(v_loadu_ps(eb.add(p * BLOQUE)), gv));
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn sumar_avx2(nb: usize, filas: usize, w: usize, d: *const f32, cbs: usize, acc: &mut [f64]) {
        for b in 0..nb {
            for y in 0..filas {
                let fila = d.add(b * cbs + y * w * BLOQUE);
                let mut s = v_setzero_ps();
                for x in 0..w {
                    s = v_add_ps(s, v_loadu_ps(fila.add(x * BLOQUE)));
                }
                let mut v = [0.0f32; BLOQUE];
                v_storeu_ps(v.as_mut_ptr(), s);
                for (j, l) in v.iter().enumerate() {
                    acc[b * BLOQUE + j] += *l as f64;
                }
            }
        }
    }

}
