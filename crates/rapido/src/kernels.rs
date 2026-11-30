//! Núcleos SIMD del rec rápido sobre NCHWc16 (`[C/16][H][W][16]`) y sus respaldos escalares.
//!
//! Todos tienen orden de reducción fijo (las sumas horizontales son una mariposa de 4 permutaciones, nunca
//! `_mm512_reduce_*`), así que el resultado no depende de nada externo. Los carriles de relleno de canales
//! (los que pasan de `c`) pueden traer cualquier valor finito: ningún núcleo depende de ellos.
//! Cada `unsafe` va con la condición que lo hace válido: AVX-512F confirmado y longitudes comprobadas por la
//! función pública que lo llama.
#![allow(unsafe_op_in_unsafe_fn, clippy::too_many_arguments)]

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(target_arch = "x86_64")]
mod avx2;

pub const B: usize = 16;

pub fn hay_avx512() -> bool {
    rutinas::hay_avx512()
}

pub fn hay_avx2() -> bool {
    rutinas::hay_avx2()
}

// ---------------------------------------------------------------------------------------------------------
// Primitivas SIMD
// ---------------------------------------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn exp_ps(x: __m512) -> __m512 {
    rutinas::exp_v(x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn rot(v: __m512, k: i32) -> __m512 {
    let idx = match k {
        8 => _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7),
        4 => _mm512_setr_epi32(4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3),
        2 => _mm512_setr_epi32(2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1),
        _ => _mm512_setr_epi32(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0),
    };
    _mm512_permutexvar_ps(idx, v)
}

/// Suma de los 16 carriles en orden fijo (mariposa); el resultado queda en todos los carriles.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn suma_h(v: __m512) -> __m512 {
    let v = _mm512_add_ps(v, rot(v, 8));
    let v = _mm512_add_ps(v, rot(v, 4));
    let v = _mm512_add_ps(v, rot(v, 2));
    _mm512_add_ps(v, rot(v, 1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn max_h(v: __m512) -> __m512 {
    let v = _mm512_max_ps(v, rot(v, 8));
    let v = _mm512_max_ps(v, rot(v, 4));
    let v = _mm512_max_ps(v, rot(v, 2));
    _mm512_max_ps(v, rot(v, 1))
}

fn mascara(validos: usize) -> u16 {
    if validos >= 16 { 0xFFFF } else { ((1u32 << validos) - 1) as u16 }
}

// ---------------------------------------------------------------------------------------------------------
// Afín por canal en sitio: y = x * a + b
// ---------------------------------------------------------------------------------------------------------

/// `buf[b][p][j] = buf * a[b*16+j] + bb[b*16+j]` para `nb` bloques de `hw` píxeles.
/// Producto para los chequeos de tamaño: `usize::MAX` si desborda (nunca coincide con el largo de un slice de f32).
fn prod(f: &[usize]) -> usize {
    f.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).unwrap_or(usize::MAX)
}

pub fn afin(buf: &mut [f32], nb: usize, hw: usize, a: &[f32], bb: &[f32]) {
    assert!(buf.len() == prod(&[nb, hw, B]) && a.len() >= prod(&[nb, B]) && bb.len() >= prod(&[nb, B]));
    #[cfg(target_arch = "x86_64")]
    if hay_avx512() {
        // SAFETY: AVX-512F confirmado; los tamaños se comprobaron arriba.
        unsafe { afin_avx(buf.as_mut_ptr(), nb, hw, a.as_ptr(), bb.as_ptr()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if hay_avx2() {
        // SAFETY: AVX2+FMA confirmados; mismos tamaños comprobados arriba.
        unsafe { avx2::afin_avx2(buf.as_mut_ptr(), nb, hw, a.as_ptr(), bb.as_ptr()) };
        return;
    }
    afin_esc(buf, nb, hw, a, bb);
}

pub fn afin_esc(buf: &mut [f32], nb: usize, hw: usize, a: &[f32], bb: &[f32]) {
    for b in 0..nb {
        for p in 0..hw {
            for j in 0..B {
                let x = &mut buf[(b * hw + p) * B + j];
                *x = *x * a[b * B + j] + bb[b * B + j];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn afin_avx(buf: *mut f32, nb: usize, hw: usize, a: *const f32, bb: *const f32) {
    for b in 0..nb {
        let (av, bv) = (_mm512_loadu_ps(a.add(b * B)), _mm512_loadu_ps(bb.add(b * B)));
        let p0 = buf.add(b * hw * B);
        let mut p = 0;
        while p + 4 <= hw {
            let x0 = _mm512_loadu_ps(p0.add(p * B));
            let x1 = _mm512_loadu_ps(p0.add((p + 1) * B));
            let x2 = _mm512_loadu_ps(p0.add((p + 2) * B));
            let x3 = _mm512_loadu_ps(p0.add((p + 3) * B));
            _mm512_storeu_ps(p0.add(p * B), _mm512_fmadd_ps(x0, av, bv));
            _mm512_storeu_ps(p0.add((p + 1) * B), _mm512_fmadd_ps(x1, av, bv));
            _mm512_storeu_ps(p0.add((p + 2) * B), _mm512_fmadd_ps(x2, av, bv));
            _mm512_storeu_ps(p0.add((p + 3) * B), _mm512_fmadd_ps(x3, av, bv));
            p += 4;
        }
        while p < hw {
            _mm512_storeu_ps(p0.add(p * B), _mm512_fmadd_ps(_mm512_loadu_ps(p0.add(p * B)), av, bv));
            p += 1;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Swish en sitio: x * sigmoid(x)
// ---------------------------------------------------------------------------------------------------------

pub fn swish(buf: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if hay_avx512() {
        // SAFETY: AVX-512F confirmado; se recorre exactamente `buf`.
        unsafe { swish_avx(buf.as_mut_ptr(), buf.len()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if hay_avx2() {
        // SAFETY: AVX2+FMA confirmados; mismos tamaños comprobados arriba.
        unsafe { avx2::swish_avx2(buf.as_mut_ptr(), buf.len()) };
        return;
    }
    swish_esc(buf);
}

pub fn swish_esc(buf: &mut [f32]) {
    for x in buf.iter_mut() {
        let v = *x as f64;
        *x = (v / (1.0 + (-v).exp())) as f32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn swish_avx(p: *mut f32, n: usize) {
    let uno = _mm512_set1_ps(1.0);
    let cero = _mm512_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let x = _mm512_loadu_ps(p.add(i));
        let e = exp_ps(_mm512_sub_ps(cero, x));
        _mm512_storeu_ps(p.add(i), _mm512_div_ps(x, _mm512_add_ps(uno, e)));
        i += 16;
    }
    while i < n {
        let v = *p.add(i) as f64;
        *p.add(i) = (v / (1.0 + (-v).exp())) as f32;
        i += 1;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Promedio global (GlobalAveragePool) y AveragePool
// ---------------------------------------------------------------------------------------------------------

/// Promedio por canal sobre `hw` píxeles: `sal[b*16+j]`.
pub fn gap(ent: &[f32], nb: usize, hw: usize, sal: &mut [f32]) {
    assert!(ent.len() == prod(&[nb, hw, B]) && sal.len() == prod(&[nb, B]) && hw > 0);
    #[cfg(target_arch = "x86_64")]
    if hay_avx512() {
        // SAFETY: AVX-512F confirmado; tamaños comprobados.
        unsafe { gap_avx(ent.as_ptr(), nb, hw, sal.as_mut_ptr()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if hay_avx2() {
        // SAFETY: AVX2+FMA confirmados; mismos tamaños comprobados arriba.
        unsafe { avx2::gap_avx2(ent.as_ptr(), nb, hw, sal.as_mut_ptr()) };
        return;
    }
    for b in 0..nb {
        for j in 0..B {
            let mut s = 0.0f32;
            for p in 0..hw {
                s += ent[(b * hw + p) * B + j];
            }
            sal[b * B + j] = s / hw as f32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn gap_avx(e: *const f32, nb: usize, hw: usize, s: *mut f32) {
    let n = _mm512_set1_ps(hw as f32);
    for b in 0..nb {
        let p0 = e.add(b * hw * B);
        let (mut a0, mut a1, mut a2, mut a3) = (_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps());
        let mut p = 0;
        while p + 4 <= hw {
            a0 = _mm512_add_ps(a0, _mm512_loadu_ps(p0.add(p * B)));
            a1 = _mm512_add_ps(a1, _mm512_loadu_ps(p0.add((p + 1) * B)));
            a2 = _mm512_add_ps(a2, _mm512_loadu_ps(p0.add((p + 2) * B)));
            a3 = _mm512_add_ps(a3, _mm512_loadu_ps(p0.add((p + 3) * B)));
            p += 4;
        }
        while p < hw {
            a0 = _mm512_add_ps(a0, _mm512_loadu_ps(p0.add(p * B)));
            p += 1;
        }
        let t = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
        _mm512_storeu_ps(s.add(b * B), _mm512_div_ps(t, n));
    }
}

/// AveragePool sin relleno de núcleo `kh×kw` y paso `(sh, sw)` sobre `h×w` (suelo): `sal` es `oh×ow`.
pub fn avgpool(ent: &[f32], nb: usize, h: usize, w: usize, kh: usize, kw: usize, sh: usize, sw: usize, sal: &mut [f32]) {
    assert!(kh >= 1 && kw >= 1 && kh <= h && kw <= w && sh >= 1 && sw >= 1);
    let (oh, ow) = ((h - kh) / sh + 1, (w - kw) / sw + 1);
    assert!(ent.len() == prod(&[nb, h, w, B]) && sal.len() == prod(&[nb, oh, ow, B]));
    #[cfg(target_arch = "x86_64")]
    if hay_avx512() {
        // SAFETY: AVX-512F confirmado; los índices máximos caben por la fórmula de `oh`/`ow`.
        unsafe { avgpool_avx(ent.as_ptr(), nb, h, w, kh, kw, sh, sw, oh, ow, sal.as_mut_ptr()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if hay_avx2() {
        // SAFETY: AVX2+FMA confirmados; mismos tamaños comprobados arriba.
        unsafe { avx2::avgpool_avx2(ent.as_ptr(), nb, h, w, kh, kw, sh, sw, oh, ow, sal.as_mut_ptr()) };
        return;
    }
    for b in 0..nb {
        for oy in 0..oh {
            for ox in 0..ow {
                for j in 0..B {
                    let mut s = 0.0f32;
                    for dy in 0..kh {
                        for dx in 0..kw {
                            s += ent[((b * h + oy * sh + dy) * w + ox * sw + dx) * B + j];
                        }
                    }
                    sal[((b * oh + oy) * ow + ox) * B + j] = s / (kh * kw) as f32;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avgpool_avx(e: *const f32, nb: usize, h: usize, w: usize, kh: usize, kw: usize, sh: usize, sw: usize, oh: usize, ow: usize, s: *mut f32) {
    let n = _mm512_set1_ps((kh * kw) as f32);
    for b in 0..nb {
        for oy in 0..oh {
            for ox in 0..ow {
                let mut acc = _mm512_setzero_ps();
                for dy in 0..kh {
                    for dx in 0..kw {
                        acc = _mm512_add_ps(acc, _mm512_loadu_ps(e.add(((b * h + oy * sh + dy) * w + ox * sw + dx) * B)));
                    }
                }
                _mm512_storeu_ps(s.add(((b * oh + oy) * ow + ox) * B), _mm512_div_ps(acc, n));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// LayerNorm por token sobre canales (`c` válidos), formato `[nb][t][16]`
// ---------------------------------------------------------------------------------------------------------

pub fn layernorm(ent: &[f32], sal: &mut [f32], nb: usize, t: usize, c: usize, gamma: &[f32], beta: &[f32], eps: f32) {
    assert!(ent.len() == prod(&[nb, t, B]) && sal.len() == prod(&[nb, t, B]) && gamma.len() >= prod(&[nb, B]) && beta.len() >= prod(&[nb, B]));
    assert!(nb >= 1 && c <= nb * B && c > nb * B - B);
    #[cfg(target_arch = "x86_64")]
    if hay_avx512() {
        // SAFETY: AVX-512F confirmado; tamaños comprobados.
        unsafe { layernorm_avx(ent.as_ptr(), sal.as_mut_ptr(), nb, t, c, gamma.as_ptr(), beta.as_ptr(), eps) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if hay_avx2() {
        // SAFETY: AVX2+FMA confirmados; mismos tamaños comprobados arriba.
        unsafe { avx2::layernorm_avx2(ent.as_ptr(), sal.as_mut_ptr(), nb, t, c, gamma.as_ptr(), beta.as_ptr(), eps) };
        return;
    }
    layernorm_esc(ent, sal, nb, t, c, gamma, beta, eps);
}

pub fn layernorm_esc(ent: &[f32], sal: &mut [f32], nb: usize, t: usize, c: usize, gamma: &[f32], beta: &[f32], eps: f32) {
    for tok in 0..t {
        let at = |ch: usize| ent[((ch / B) * t + tok) * B + ch % B] as f64;
        let media = (0..c).map(at).sum::<f64>() / c as f64;
        let var = (0..c).map(|ch| (at(ch) - media).powi(2)).sum::<f64>() / c as f64;
        let den = (var + eps as f64).sqrt();
        for ch in 0..nb * B {
            let idx = ((ch / B) * t + tok) * B + ch % B;
            sal[idx] = if ch < c { ((at(ch) - media) / den * gamma[ch] as f64 + beta[ch] as f64) as f32 } else { 0.0 };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn layernorm_avx(e: *const f32, s: *mut f32, nb: usize, t: usize, c: usize, g: *const f32, be: *const f32, eps: f32) {
    let ult = mascara(c - (nb - 1) * B);
    let cn = _mm512_set1_ps(c as f32);
    let epsv = _mm512_set1_ps(eps);
    for tok in 0..t {
        let mut acc = _mm512_setzero_ps();
        for b in 0..nb {
            let v = _mm512_loadu_ps(e.add((b * t + tok) * B));
            let v = if b + 1 == nb { _mm512_maskz_mov_ps(ult, v) } else { v };
            acc = _mm512_add_ps(acc, v);
        }
        let media = _mm512_div_ps(suma_h(acc), cn);
        let mut acc2 = _mm512_setzero_ps();
        for b in 0..nb {
            let v = _mm512_loadu_ps(e.add((b * t + tok) * B));
            let mut d = _mm512_sub_ps(v, media);
            if b + 1 == nb {
                d = _mm512_maskz_mov_ps(ult, d);
            }
            acc2 = _mm512_fmadd_ps(d, d, acc2);
        }
        let var = _mm512_div_ps(suma_h(acc2), cn);
        let den = _mm512_sqrt_ps(_mm512_add_ps(var, epsv));
        for b in 0..nb {
            let v = _mm512_loadu_ps(e.add((b * t + tok) * B));
            let mut d = _mm512_sub_ps(v, media);
            if b + 1 == nb {
                d = _mm512_maskz_mov_ps(ult, d);
            }
            let y = _mm512_fmadd_ps(_mm512_div_ps(d, den), _mm512_loadu_ps(g.add(b * B)), _mm512_loadu_ps(be.add(b * B)));
            let y = if b + 1 == nb { _mm512_maskz_mov_ps(ult, y) } else { y };
            _mm512_storeu_ps(s.add((b * t + tok) * B), y);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Atención por cabeza. qkv = [3*heads][t][16] (q, k, v), salida = [heads][t][16]
// ---------------------------------------------------------------------------------------------------------

/// Doble de sobra en `aux`: `16*tp` para K traspuesta y `4*tp` para las puntuaciones de 4 filas.
pub fn aux_atencion(t: usize) -> usize {
    t.div_ceil(B).saturating_mul(B).saturating_mul(20)
}

pub fn atencion(qkv: &[f32], sal: &mut [f32], t: usize, heads: usize, dim: usize, escala: f32, aux: &mut [f32]) {
    assert!(dim <= B && t > 0);
    assert!(qkv.len() == prod(&[3, heads, t, B]) && sal.len() == prod(&[heads, t, B]) && aux.len() >= aux_atencion(t));
    #[cfg(target_arch = "x86_64")]
    if hay_avx512() {
        // SAFETY: AVX-512F confirmado; tamaños comprobados arriba.
        unsafe { atencion_avx(qkv.as_ptr(), sal.as_mut_ptr(), t, heads, dim, escala, aux.as_mut_ptr()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if hay_avx2() {
        // SAFETY: AVX2+FMA confirmados; mismos tamaños comprobados arriba.
        unsafe { avx2::atencion_avx2(qkv.as_ptr(), sal.as_mut_ptr(), t, heads, dim, escala, aux.as_mut_ptr()) };
        return;
    }
    atencion_esc(qkv, sal, t, heads, dim, escala);
}

pub fn atencion_esc(qkv: &[f32], sal: &mut [f32], t: usize, heads: usize, dim: usize, escala: f32) {
    for h in 0..heads {
        let q = &qkv[h * t * B..];
        let k = &qkv[(heads + h) * t * B..];
        let v = &qkv[(2 * heads + h) * t * B..];
        for i in 0..t {
            let mut s: Vec<f64> = (0..t).map(|j| (0..dim).map(|d| q[i * B + d] as f64 * k[j * B + d] as f64).sum::<f64>() * escala as f64).collect();
            let m = s.iter().cloned().fold(f64::MIN, f64::max);
            let mut z = 0.0;
            for x in s.iter_mut() {
                *x = (*x - m).exp();
                z += *x;
            }
            for d in 0..B {
                let o: f64 = (0..t).map(|j| s[j] / z * v[j * B + d] as f64).sum();
                sal[(h * t + i) * B + d] = o as f32;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn atencion_avx(qkv: *const f32, sal: *mut f32, t: usize, heads: usize, dim: usize, escala: f32, aux: *mut f32) {
    let tp = t.div_ceil(B) * B;
    let nj = tp / B;
    let kt = aux;
    let sc = aux.add(16 * tp);
    let esc = _mm512_set1_ps(escala);
    let menos_inf = _mm512_set1_ps(f32::NEG_INFINITY);
    for h in 0..heads {
        let q = qkv.add(h * t * B);
        let k = qkv.add((heads + h) * t * B);
        let v = qkv.add((2 * heads + h) * t * B);
        // K traspuesta [16][tp], con ceros en las columnas que pasan de t
        for d in 0..B {
            for j in 0..t {
                *kt.add(d * tp + j) = if d < dim { *k.add(j * B + d) } else { 0.0 };
            }
            for j in t..tp {
                *kt.add(d * tp + j) = 0.0;
            }
        }
        let mut i0 = 0;
        while i0 < t {
            let filas = (t - i0).min(4);
            // puntuaciones de 4 filas
            for jb in 0..nj {
                let mut a = [_mm512_setzero_ps(); 4];
                for d in 0..dim {
                    let kv = _mm512_loadu_ps(kt.add(d * tp + jb * B));
                    for r in 0..4 {
                        let fila = i0 + r.min(filas - 1);
                        a[r] = _mm512_fmadd_ps(_mm512_set1_ps(*q.add(fila * B + d)), kv, a[r]);
                    }
                }
                for r in 0..4 {
                    _mm512_storeu_ps(sc.add(r * tp + jb * B), _mm512_mul_ps(a[r], esc));
                }
            }
            // softmax por fila
            for r in 0..filas {
                let fila = sc.add(r * tp);
                let mut m = menos_inf;
                for jb in 0..nj {
                    let mut x = _mm512_loadu_ps(fila.add(jb * B));
                    if (jb + 1) * B > t {
                        x = _mm512_mask_mov_ps(menos_inf, mascara(t - jb * B), x);
                    }
                    m = _mm512_max_ps(m, x);
                }
                let m = max_h(m);
                let mut z = _mm512_setzero_ps();
                for jb in 0..nj {
                    let x = _mm512_loadu_ps(fila.add(jb * B));
                    let mut e = exp_ps(_mm512_sub_ps(x, m));
                    if (jb + 1) * B > t {
                        e = _mm512_maskz_mov_ps(mascara(t - jb * B), e);
                    }
                    _mm512_storeu_ps(fila.add(jb * B), e);
                    z = _mm512_add_ps(z, e);
                }
                let z = suma_h(z);
                for jb in 0..nj {
                    _mm512_storeu_ps(fila.add(jb * B), _mm512_div_ps(_mm512_loadu_ps(fila.add(jb * B)), z));
                }
            }
            // P·V: 4 filas × 2 acumuladores
            let mut a = [[_mm512_setzero_ps(); 2]; 4];
            for j in 0..t {
                let vv = _mm512_loadu_ps(v.add(j * B));
                for r in 0..4 {
                    a[r][j & 1] = _mm512_fmadd_ps(_mm512_set1_ps(*sc.add(r * tp + j)), vv, a[r][j & 1]);
                }
            }
            for r in 0..filas {
                _mm512_storeu_ps(sal.add((h * t + i0 + r) * B), _mm512_add_ps(a[r][0], a[r][1]));
            }
            i0 += 4;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Softmax de salida: logits `[nb][t][16]` (v clases válidas) a `[t][v]` fila a fila
// ---------------------------------------------------------------------------------------------------------

pub fn softmax_salida(ent: &[f32], sal: &mut [f32], nb: usize, t: usize, v: usize, aux: &mut [f32]) {
    let nbb = prod(&[nb, B]);
    assert!(nb >= 1 && ent.len() == prod(&[nb, t, B]) && sal.len() == prod(&[t, v]) && aux.len() >= nbb && v <= nbb && v > nbb - B);
    #[cfg(target_arch = "x86_64")]
    if hay_avx512() {
        // SAFETY: AVX-512F confirmado; tamaños comprobados.
        unsafe { softmax_avx(ent.as_ptr(), sal.as_mut_ptr(), nb, t, v, aux.as_mut_ptr()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if hay_avx2() {
        // SAFETY: AVX2+FMA confirmados; mismos tamaños comprobados arriba.
        unsafe { avx2::softmax_avx2(ent.as_ptr(), sal.as_mut_ptr(), nb, t, v, aux.as_mut_ptr()) };
        return;
    }
    for tok in 0..t {
        let at = |c: usize| ent[((c / B) * t + tok) * B + c % B] as f64;
        let m = (0..v).map(at).fold(f64::MIN, f64::max);
        let z: f64 = (0..v).map(|c| (at(c) - m).exp()).sum();
        for c in 0..v {
            sal[tok * v + c] = ((at(c) - m).exp() / z) as f32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn softmax_avx(e: *const f32, s: *mut f32, nb: usize, t: usize, v: usize, tmp: *mut f32) {
    let ult = mascara(v - (nb - 1) * B);
    let menos_inf = _mm512_set1_ps(f32::NEG_INFINITY);
    for tok in 0..t {
        let mut m = menos_inf;
        for b in 0..nb {
            let mut x = _mm512_loadu_ps(e.add((b * t + tok) * B));
            if b + 1 == nb {
                x = _mm512_mask_mov_ps(menos_inf, ult, x);
            }
            m = _mm512_max_ps(m, x);
        }
        let m = max_h(m);
        let mut z = _mm512_setzero_ps();
        for b in 0..nb {
            let mut ex = exp_ps(_mm512_sub_ps(_mm512_loadu_ps(e.add((b * t + tok) * B)), m));
            if b + 1 == nb {
                ex = _mm512_maskz_mov_ps(ult, ex);
            }
            _mm512_storeu_ps(tmp.add(b * B), ex);
            z = _mm512_add_ps(z, ex);
        }
        let z = suma_h(z);
        let fila = s.add(tok * v);
        for b in 0..nb {
            let y = _mm512_div_ps(_mm512_loadu_ps(tmp.add(b * B)), z);
            if b + 1 == nb {
                _mm512_mask_storeu_ps(fila.add(b * B), ult, y);
            } else {
                _mm512_storeu_ps(fila.add(b * B), y);
            }
        }
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn f(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    fn cerca(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!((x - y).abs() <= tol * (1.0 + y.abs()), "i={i}: {x} vs {y}");
        }
    }

    #[test]
    fn afin_y_swish() {
        let mut r = Lcg(1);
        for &(nb, hw) in &[(1usize, 1usize), (3, 7), (8, 40), (2, 5)] {
            let x: Vec<f32> = (0..nb * hw * 16).map(|_| r.f() * 4.0).collect();
            let a: Vec<f32> = (0..nb * 16).map(|_| r.f()).collect();
            let b: Vec<f32> = (0..nb * 16).map(|_| r.f()).collect();
            let (mut u, mut v) = (x.clone(), x.clone());
            afin(&mut u, nb, hw, &a, &b);
            afin_esc(&mut v, nb, hw, &a, &b);
            cerca(&u, &v, 1e-6);
            let (mut u, mut v) = (x.clone(), x.clone());
            swish(&mut u);
            swish_esc(&mut v);
            cerca(&u, &v, 2e-6);
        }
        let mut g: Vec<f32> = (-300..300).map(|i| i as f32 * 0.4).collect();
        g.truncate(592);
        let mut h = g.clone();
        swish(&mut g);
        swish_esc(&mut h);
        cerca(&g, &h, 2e-6);
    }

    #[test]
    fn gap_y_pool() {
        let mut r = Lcg(2);
        let (nb, hw) = (5, 37);
        let x: Vec<f32> = (0..nb * hw * 16).map(|_| r.f()).collect();
        let mut s = vec![0.0; nb * 16];
        gap(&x, nb, hw, &mut s);
        for b in 0..nb {
            for j in 0..16 {
                let m: f64 = (0..hw).map(|p| x[(b * hw + p) * 16 + j] as f64).sum::<f64>() / hw as f64;
                assert!((s[b * 16 + j] as f64 - m).abs() < 1e-6);
            }
        }
        let (h, w) = (3, 11);
        let x: Vec<f32> = (0..2 * h * w * 16).map(|_| r.f()).collect();
        let mut s = vec![0.0; 2 * 5 * 16];
        avgpool(&x, 2, h, w, 3, 2, 3, 2, &mut s);
        let m: f64 = (0..3).flat_map(|dy| (0..2).map(move |dx| (dy, dx))).map(|(dy, dx)| x[((h + dy) * w + 4 + dx) * 16 + 3] as f64).sum::<f64>() / 6.0;
        assert!((s[((5) * 1 + 2) * 16 + 3] as f64 - m).abs() < 1e-6);
    }

    #[test]
    fn layernorm_contra_escalar() {
        let mut r = Lcg(3);
        for &(nb, t, c) in &[(8usize, 1usize, 120usize), (8, 30, 120), (8, 88, 120), (2, 5, 17), (1, 3, 16)] {
            let x: Vec<f32> = (0..nb * t * 16).map(|_| r.f() * 3.0).collect();
            let g: Vec<f32> = (0..nb * 16).map(|_| r.f()).collect();
            let be: Vec<f32> = (0..nb * 16).map(|_| r.f()).collect();
            let (mut u, mut v) = (vec![0.0; x.len()], vec![0.0; x.len()]);
            layernorm(&x, &mut u, nb, t, c, &g, &be, 1e-5);
            layernorm_esc(&x, &mut v, nb, t, c, &g, &be, 1e-5);
            // los carriles de relleno valen 0 en ambos
            cerca(&u, &v, 5e-5);
        }
    }

    #[test]
    fn atencion_y_softmax() {
        let mut r = Lcg(4);
        for &(t, heads, dim) in &[(1usize, 8usize, 15usize), (5, 8, 15), (30, 8, 15), (88, 8, 15), (17, 2, 16), (200, 4, 15)] {
            let mut qkv: Vec<f32> = (0..3 * heads * t * 16).map(|_| r.f() * 2.0).collect();
            for blk in 0..3 * heads {
                for p in 0..t {
                    for d in dim..16 {
                        qkv[(blk * t + p) * 16 + d] = 0.0;
                    }
                }
            }
            let (mut u, mut v) = (vec![0.0; heads * t * 16], vec![0.0; heads * t * 16]);
            let mut aux = vec![0.0; aux_atencion(t)];
            atencion(&qkv, &mut u, t, heads, dim, 0.25, &mut aux);
            atencion_esc(&qkv, &mut v, t, heads, dim, 0.25);
            cerca(&u, &v, 5e-5);
        }
        let (nb, t, vv) = (32usize, 9usize, 504usize);
        let x: Vec<f32> = (0..nb * t * 16).map(|_| r.f() * 6.0).collect();
        let (mut u, mut aux) = (vec![0.0; t * vv], vec![0.0; nb * 16]);
        softmax_salida(&x, &mut u, nb, t, vv, &mut aux);
        for tok in 0..t {
            let s: f32 = u[tok * vv..(tok + 1) * vv].iter().sum();
            assert!((s - 1.0).abs() < 1e-5);
        }
    }
}
