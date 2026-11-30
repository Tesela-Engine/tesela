//! Sigmoide final de la cabeza del det: vectorial, de orden fijo, con el reparto del ConvTranspose 2x2 + 2x2.
#![allow(unsafe_op_in_unsafe_fn)]
use crate::{BLOQUE, ErrorRutinas};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// `t2[ij]` (ij = 2·i + j) es la salida del último ConvTranspose para `nf` filas de `w4` píxeles de s4 (vectores de 16,
/// con los 4 primeros útiles: carril 2·aa + bb). Escribe `sigmoide(carril + b2)` en `mapa` (`nf·4` filas de `4·w4`):
/// fila 4y + 2i + aa, columna 4x + 2j + bb.
pub fn sigmoide_reparto(t2: [&[f32]; 4], b2: f32, nf: usize, w4: usize, mapa: &mut [f32]) -> Result<(), ErrorRutinas> {
    let wmap = 4 * w4;
    let plano = crate::prod(&[nf, w4, BLOQUE]);
    for t in t2 {
        if t.len() < plano {
            return Err(ErrorRutinas::Longitud { que: "t2", esperada: plano, recibida: t.len() });
        }
    }
    let n_mapa = crate::prod(&[nf, 16, w4]);
    if mapa.len() < n_mapa {
        return Err(ErrorRutinas::Longitud { que: "mapa", esperada: n_mapa, recibida: mapa.len() });
    }
    #[cfg(target_arch = "x86_64")]
    if crate::hay_avx512() {
        // SAFETY: AVX-512F confirmado; arriba se comprobó que cada t2[ij] tiene nf·w4 vectores y el mapa nf·4 filas de
        // 4·w4, que es todo lo que se lee y escribe.
        unsafe { reparto_avx(t2, b2, nf, w4, mapa.as_mut_ptr()) };
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    if crate::hay_avx2() {
        // SAFETY: AVX2+FMA confirmados; mismas comprobaciones de tamaño que arriba.
        unsafe { a2::reparto_avx2(t2, b2, nf, w4, mapa.as_mut_ptr()) };
        return Ok(());
    }
    for y in 0..nf {
        for x in 0..w4 {
            for ij in 0..4 {
                let (i, j) = (ij / 2, ij % 2);
                let l = &t2[ij][(y * w4 + x) * BLOQUE..];
                for aa in 0..2 {
                    for bb in 0..2 {
                        let z = l[aa * 2 + bb] + b2;
                        mapa[(4 * y + 2 * i + aa) * wmap + 4 * x + 2 * j + bb] = 1.0 / (1.0 + (-z).exp());
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn reparto_avx(t2: [&[f32]; 4], b2: f32, nf: usize, w4: usize, mapa: *mut f32) {
    let wmap = 4 * w4;
    let bias = _mm512_set1_ps(b2);
    let uno = _mm512_set1_ps(1.0);
    for y in 0..nf {
        for x in 0..w4 {
            let o = (y * w4 + x) * BLOQUE;
            let ld = |ij: usize| _mm_loadu_ps(t2[ij].as_ptr().add(o));
            // fila r = 2i + aa: [v_i0[2aa], v_i0[2aa+1], v_i1[2aa], v_i1[2aa+1]]
            let r0 = _mm_shuffle_ps::<0x44>(ld(0), ld(1));
            let r1 = _mm_shuffle_ps::<0xEE>(ld(0), ld(1));
            let r2 = _mm_shuffle_ps::<0x44>(ld(2), ld(3));
            let r3 = _mm_shuffle_ps::<0xEE>(ld(2), ld(3));
            let mut z = _mm512_castps128_ps512(r0);
            z = _mm512_insertf32x4::<1>(z, r1);
            z = _mm512_insertf32x4::<2>(z, r2);
            z = _mm512_insertf32x4::<3>(z, r3);
            z = _mm512_add_ps(z, bias);
            let e = crate::epilogo::exp_v(_mm512_sub_ps(_mm512_setzero_ps(), z));
            let s = _mm512_div_ps(uno, _mm512_add_ps(uno, e));
            let base = mapa.add(4 * y * wmap + 4 * x);
            _mm_storeu_ps(base, _mm512_castps512_ps128(s));
            _mm_storeu_ps(base.add(wmap), _mm512_extractf32x4_ps::<1>(s));
            _mm_storeu_ps(base.add(2 * wmap), _mm512_extractf32x4_ps::<2>(s));
            _mm_storeu_ps(base.add(3 * wmap), _mm512_extractf32x4_ps::<3>(s));
        }
    }
}

/// ConvTranspose 2x2 final (16 -> 1 canal, `w2[ab·16 + co]`) + sigmoide + reparto, desde la salida del primero (`t1`: cuatro
/// bloques `ij` de `nf·w4` vectores de 16, separados `cbs1` floats). Equivale a una 1x1 de 16 -> 4 por `ij` seguida de
/// `sigmoide_reparto`, pero sin pasar por memoria y sin el 75 % de carriles vacíos: la suma sobre los 16 canales se hace en
/// cuatro pasos de 4 canales (`shuffle_ps` difunde el canal `4g + sel` a su grupo de 4 carriles) y se reduce entre los cuatro
/// grupos de 128 bits al final.
pub fn t2_sigmoide(t1: &[f32], cbs1: usize, w2: &[f32], b2: f32, nf: usize, w4: usize, mapa: &mut [f32]) -> Result<(), ErrorRutinas> {
    let wmap = 4 * w4;
    if w2.len() != 64 {
        return Err(ErrorRutinas::Longitud { que: "w2", esperada: 64, recibida: w2.len() });
    }
    let plano = crate::prod(&[nf, w4, BLOQUE]);
    let necesita = crate::prod(&[3, cbs1]).saturating_add(plano);
    if cbs1 < plano || t1.len() < necesita {
        return Err(ErrorRutinas::Longitud { que: "t1", esperada: necesita, recibida: t1.len() });
    }
    let n_mapa = crate::prod(&[nf, 16, w4]);
    if mapa.len() < n_mapa {
        return Err(ErrorRutinas::Longitud { que: "mapa", esperada: n_mapa, recibida: mapa.len() });
    }
    #[cfg(target_arch = "x86_64")]
    if crate::hay_avx512() {
        // SAFETY: AVX-512F confirmado; arriba se comprobó que cada bloque ij de t1 tiene nf·w4 vectores y el mapa nf·4
        // filas de 4·w4, que es todo lo que se lee y escribe.
        unsafe { t2_avx(t1.as_ptr(), cbs1, w2, b2, nf, w4, mapa.as_mut_ptr()) };
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    if crate::hay_avx2() {
        // SAFETY: AVX2+FMA confirmados; mismas comprobaciones de tamaño que arriba.
        unsafe { a2::t2_avx2(t1.as_ptr(), cbs1, w2, b2, nf, w4, mapa.as_mut_ptr()) };
        return Ok(());
    }
    for y in 0..nf {
        for x in 0..w4 {
            for ij in 0..4 {
                let (i, j) = (ij / 2, ij % 2);
                let v = &t1[ij * cbs1 + (y * w4 + x) * BLOQUE..][..BLOQUE];
                for aa in 0..2 {
                    for bb in 0..2 {
                        let ab = aa * 2 + bb;
                        let z: f64 = (0..16).map(|co| w2[ab * 16 + co] as f64 * v[co] as f64).sum::<f64>() + b2 as f64;
                        mapa[(4 * y + 2 * i + aa) * wmap + 4 * x + 2 * j + bb] = (1.0 / (1.0 + (-z).exp())) as f32;
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn t2_avx(t1: *const f32, cbs1: usize, w2: &[f32], b2: f32, nf: usize, w4: usize, mapa: *mut f32) {
    let wmap = 4 * w4;
    let bias = _mm512_set1_ps(b2);
    let uno = _mm512_set1_ps(1.0);
    // wp[sel] carril (g, q) = w2[q][4g + sel]
    let mk = |sel: usize| {
        let mut v = [0.0f32; 16];
        for g in 0..4 {
            for q in 0..4 {
                v[4 * g + q] = w2[q * 16 + 4 * g + sel];
            }
        }
        _mm512_loadu_ps(v.as_ptr())
    };
    let (w0, w1, w2v, w3) = (mk(0), mk(1), mk(2), mk(3));
    for y in 0..nf {
        for x in 0..w4 {
            let o = (y * w4 + x) * BLOQUE;
            let t2 = |ij: usize| {
                let v = _mm512_loadu_ps(t1.add(ij * cbs1 + o));
                let a = _mm512_fmadd_ps(_mm512_shuffle_ps::<0x00>(v, v), w0, _mm512_mul_ps(_mm512_shuffle_ps::<0x55>(v, v), w1));
                let b = _mm512_fmadd_ps(_mm512_shuffle_ps::<0xAA>(v, v), w2v, _mm512_mul_ps(_mm512_shuffle_ps::<0xFF>(v, v), w3));
                let s = _mm512_add_ps(a, b);
                let s = _mm512_add_ps(s, _mm512_shuffle_f32x4::<0x4E>(s, s));
                let s = _mm512_add_ps(s, _mm512_shuffle_f32x4::<0xB1>(s, s));
                _mm512_castps512_ps128(s)
            };
            let (t0, t1v, t2v, t3) = (t2(0), t2(1), t2(2), t2(3));
            let r0 = _mm_shuffle_ps::<0x44>(t0, t1v);
            let r1 = _mm_shuffle_ps::<0xEE>(t0, t1v);
            let r2 = _mm_shuffle_ps::<0x44>(t2v, t3);
            let r3 = _mm_shuffle_ps::<0xEE>(t2v, t3);
            let mut z = _mm512_castps128_ps512(r0);
            z = _mm512_insertf32x4::<1>(z, r1);
            z = _mm512_insertf32x4::<2>(z, r2);
            z = _mm512_insertf32x4::<3>(z, r3);
            z = _mm512_add_ps(z, bias);
            let e = crate::epilogo::exp_v(_mm512_sub_ps(_mm512_setzero_ps(), z));
            let s = _mm512_div_ps(uno, _mm512_add_ps(uno, e));
            let base = mapa.add(4 * y * wmap + 4 * x);
            _mm_storeu_ps(base, _mm512_castps512_ps128(s));
            _mm_storeu_ps(base.add(wmap), _mm512_extractf32x4_ps::<1>(s));
            _mm_storeu_ps(base.add(2 * wmap), _mm512_extractf32x4_ps::<2>(s));
            _mm_storeu_ps(base.add(3 * wmap), _mm512_extractf32x4_ps::<3>(s));
        }
    }
}

/// Camino AVX2+FMA (V = 2 ymm): mismo orden de sumas que el de AVX-512.
#[cfg(target_arch = "x86_64")]
mod a2 {
    use super::*;
    use crate::avx2::*;

    #[inline(always)]
    unsafe fn junta(a: __m128, b: __m128) -> __m256 {
        _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(a), b)
    }

    /// Escribe las 4 filas de 4 valores de `s` (carriles 0-3, 4-7, 8-11, 12-15).
    #[inline(always)]
    unsafe fn reparte(s: V, base: *mut f32, wmap: usize) {
        _mm_storeu_ps(base, _mm256_castps256_ps128(s.0));
        _mm_storeu_ps(base.add(wmap), _mm256_extractf128_ps::<1>(s.0));
        _mm_storeu_ps(base.add(2 * wmap), _mm256_castps256_ps128(s.1));
        _mm_storeu_ps(base.add(3 * wmap), _mm256_extractf128_ps::<1>(s.1));
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn reparto_avx2(t2: [&[f32]; 4], b2: f32, nf: usize, w4: usize, mapa: *mut f32) {
        let wmap = 4 * w4;
        let bias = v_set1_ps(b2);
        let uno = v_set1_ps(1.0);
        for y in 0..nf {
            for x in 0..w4 {
                let o = (y * w4 + x) * BLOQUE;
                let ld = |ij: usize| _mm_loadu_ps(t2[ij].as_ptr().add(o));
                let r0 = _mm_shuffle_ps::<0x44>(ld(0), ld(1));
                let r1 = _mm_shuffle_ps::<0xEE>(ld(0), ld(1));
                let r2 = _mm_shuffle_ps::<0x44>(ld(2), ld(3));
                let r3 = _mm_shuffle_ps::<0xEE>(ld(2), ld(3));
                let z = v_add_ps(V(junta(r0, r1), junta(r2, r3)), bias);
                let e = exp_v2(v_sub_ps(v_setzero_ps(), z));
                let s = v_div_ps(uno, v_add_ps(uno, e));
                reparte(s, mapa.add(4 * y * wmap + 4 * x), wmap);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn t2_avx2(t1: *const f32, cbs1: usize, w2: &[f32], b2: f32, nf: usize, w4: usize, mapa: *mut f32) {
        let wmap = 4 * w4;
        let bias = v_set1_ps(b2);
        let uno = v_set1_ps(1.0);
        let mk = |sel: usize| {
            let mut v = [0.0f32; 16];
            for g in 0..4 {
                for q in 0..4 {
                    v[4 * g + q] = w2[q * 16 + 4 * g + sel];
                }
            }
            v_loadu_ps(v.as_ptr())
        };
        let (w0, w1, w2v, w3) = (mk(0), mk(1), mk(2), mk(3));
        let sh = |v: V, imm: i32| -> V {
            match imm {
                0x00 => V(_mm256_shuffle_ps::<0x00>(v.0, v.0), _mm256_shuffle_ps::<0x00>(v.1, v.1)),
                0x55 => V(_mm256_shuffle_ps::<0x55>(v.0, v.0), _mm256_shuffle_ps::<0x55>(v.1, v.1)),
                0xAA => V(_mm256_shuffle_ps::<0xAA>(v.0, v.0), _mm256_shuffle_ps::<0xAA>(v.1, v.1)),
                _ => V(_mm256_shuffle_ps::<0xFF>(v.0, v.0), _mm256_shuffle_ps::<0xFF>(v.1, v.1)),
            }
        };
        for y in 0..nf {
            for x in 0..w4 {
                let o = (y * w4 + x) * BLOQUE;
                let t2 = |ij: usize| {
                    let v = v_loadu_ps(t1.add(ij * cbs1 + o));
                    let a = v_fmadd_ps(sh(v, 0x00), w0, v_mul_ps(sh(v, 0x55), w1));
                    let b = v_fmadd_ps(sh(v, 0xAA), w2v, v_mul_ps(sh(v, 0xFF), w3));
                    let s = v_add_ps(a, b);
                    // grupos g0..g3 = lo.low, lo.high, hi.low, hi.high: (g0+g2) + (g1+g3), como en AVX-512
                    let s = _mm256_add_ps(s.0, s.1);
                    _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s))
                };
                let (t0, t1v, t2v, t3) = (t2(0), t2(1), t2(2), t2(3));
                let r0 = _mm_shuffle_ps::<0x44>(t0, t1v);
                let r1 = _mm_shuffle_ps::<0xEE>(t0, t1v);
                let r2 = _mm_shuffle_ps::<0x44>(t2v, t3);
                let r3 = _mm_shuffle_ps::<0xEE>(t2v, t3);
                let z = v_add_ps(V(junta(r0, r1), junta(r2, r3)), bias);
                let e = exp_v2(v_sub_ps(v_setzero_ps(), z));
                let s = v_div_ps(uno, v_add_ps(uno, e));
                reparte(s, mapa.add(4 * y * wmap + 4 * x), wmap);
            }
        }
    }
}
