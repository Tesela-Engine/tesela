//! Softmax por filas y ArgMax por filas en f32 con AVX-512 (respaldo escalar con acumulador f64 para otras ISA).
#![allow(unsafe_op_in_unsafe_fn)]
use crate::{Isa, isa};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Softmax de `src.len() / n` filas contiguas de `n` elementos. Mismo largo de `dst`.
pub fn softmax_filas_f32(src: &[f32], dst: &mut [f32], n: usize) {
    let h = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(1).min(8);
    softmax_filas_f32_h(src, dst, n, h, 1 << 17)
}

/// Como `softmax_filas_f32`, con `hilos` hilos desde `min_elems` elementos (el resultado no depende de los hilos).
pub fn softmax_filas_f32_h(src: &[f32], dst: &mut [f32], n: usize, hilos: usize, min_elems: usize) {
    if n == 0 {
        return;
    }
    let total = src.len().min(dst.len()) / n * n;
    let (src, dst) = (&src[..total], &mut dst[..total]);
    #[cfg(target_arch = "x86_64")]
    if isa() == Isa::Avx512 {
        let filas = total / n;
        let h = if total >= min_elems { hilos.max(1) } else { 1 };
        if h <= 1 || filas < 2 {
            // SAFETY: AVX-512F confirmado por `isa()`; cada fila cabe en `src` y `dst` (total múltiplo de n).
            unsafe { softmax512(src, dst, n) };
        } else {
            let trozo = filas.div_ceil(h.saturating_mul(4)).max(1);
            let sig = std::sync::atomic::AtomicUsize::new(0);
            let p = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
            crate::pool::en_paralelo(h, &|| loop {
                let i = sig.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let (f0, f1) = (i * trozo, ((i + 1) * trozo).min(filas));
                if f0 >= filas {
                    break;
                }
                // SAFETY: AVX-512F confirmado; las filas f0..f1 son disjuntas entre tareas (índice atómico) y están dentro
                // de las rebanadas originales, que siguen vivas porque `en_paralelo` espera a todos.
                unsafe {
                    let s = std::slice::from_raw_parts((p.0 as *const f32).add(f0 * n), (f1 - f0) * n);
                    let d = std::slice::from_raw_parts_mut((p.1 as *mut f32).add(f0 * n), (f1 - f0) * n);
                    softmax512(s, d, n);
                }
            });
        }
        return;
    }
    for (s, d) in src.chunks_exact(n).zip(dst.chunks_exact_mut(n)) {
        let mx = s.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let suma: f64 = s.iter().map(|&v| (v as f64 - mx).exp()).sum();
        for (o, &v) in d.iter_mut().zip(s) {
            *o = ((v as f64 - mx).exp() / suma) as f32;
        }
    }
}

/// Mitad alta de un zmm como ymm con AVX-512F solo (`_mm512_extractf32x8_ps` es AVX512DQ, que `isa()` no comprueba).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn alta(e: __m512) -> __m256 {
    _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(e)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn softmax512(src: &[f32], dst: &mut [f32], n: usize) {
    let filas = src.len() / n;
    for r in 0..filas {
        let s = src.as_ptr().add(r * n);
        let d = dst.as_mut_ptr().add(r * n);
        let mut mx = _mm512_set1_ps(f32::NEG_INFINITY);
        let mut i = 0;
        while i + 16 <= n {
            mx = _mm512_max_ps(mx, _mm512_loadu_ps(s.add(i)));
            i += 16;
        }
        let masc = if i < n { ((1u32 << (n - i)) - 1) as u16 } else { 0 };
        if masc != 0 {
            mx = _mm512_mask_max_ps(mx, masc, mx, _mm512_maskz_loadu_ps(masc, s.add(i)));
        }
        let m = _mm512_set1_ps(_mm512_reduce_max_ps(mx));
        let (mut acc_a, mut acc_b) = (_mm512_setzero_pd(), _mm512_setzero_pd());
        i = 0;
        while i + 16 <= n {
            let e = crate::exp_v(_mm512_sub_ps(_mm512_loadu_ps(s.add(i)), m));
            _mm512_storeu_ps(d.add(i), e);
            acc_a = _mm512_add_pd(acc_a, _mm512_cvtps_pd(_mm512_castps512_ps256(e)));
            acc_b = _mm512_add_pd(acc_b, _mm512_cvtps_pd(alta(e)));
            i += 16;
        }
        if masc != 0 {
            let e = crate::exp_v(_mm512_sub_ps(_mm512_maskz_loadu_ps(masc, s.add(i)), m));
            _mm512_mask_storeu_ps(d.add(i), masc, e);
            let e = _mm512_maskz_mov_ps(masc, e);
            acc_a = _mm512_add_pd(acc_a, _mm512_cvtps_pd(_mm512_castps512_ps256(e)));
            acc_b = _mm512_add_pd(acc_b, _mm512_cvtps_pd(alta(e)));
        }
        let inv = _mm512_set1_ps((1.0 / _mm512_reduce_add_pd(_mm512_add_pd(acc_a, acc_b))) as f32);
        i = 0;
        while i + 16 <= n {
            _mm512_storeu_ps(d.add(i), _mm512_mul_ps(_mm512_loadu_ps(d.add(i)), inv));
            i += 16;
        }
        if masc != 0 {
            _mm512_mask_storeu_ps(d.add(i), masc, _mm512_mul_ps(_mm512_maskz_loadu_ps(masc, d.add(i)), inv));
        }
    }
}

/// Softmax de `filas` filas de `n` (en `s`, paso `n`) que escribe `P` directo en bf16 (`p`, paso `ldp >= n` par; el
/// relleno de un `n` impar queda en cero). Antes del Softmax de cada fila aplica `epi(fila, 0, fila_s)` (la escala/máscara
/// de la atención) mientras la fila está en L1. `s` queda con `exp(x − máx)` sin normalizar. Mismo máximo que
/// `softmax_filas_f32_h`; el `exp` es `exp_sm` (Taylor de grado 5) y la suma va en f32, no en f64; la normalización final se
/// redondea a bf16.
/// `Err` si no hay AVX-512 con BF16, el paso no sirve o las rebanadas no alcanzan.
pub fn softmax_filas_a_bf16(
    filas: usize,
    n: usize,
    s: &mut [f32],
    p: &mut [u16],
    ldp: usize,
    epi: Option<crate::Epilogo>,
) -> Result<(), crate::ErrorRutinas> {
    if filas == 0 || n == 0 {
        return Ok(());
    }
    if !crate::atencion_bf16_disponible() || ldp < n.div_ceil(2) * 2 {
        return Err(crate::ErrorRutinas::Forma(
            "softmax_filas_a_bf16: ISA o paso".into(),
        ));
    }
    let (ns, np) = (
        filas.checked_mul(n).unwrap_or(usize::MAX),
        (filas - 1)
            .saturating_mul(ldp)
            .saturating_add(n.div_ceil(2) * 2),
    );
    if s.len() < ns || p.len() < np {
        return Err(crate::ErrorRutinas::Longitud {
            que: "softmax bf16",
            esperada: ns.max(np),
            recibida: s.len().min(p.len()),
        });
    }
    for r in 0..filas {
        let fila = &mut s[r * n..(r + 1) * n];
        if let Some(e) = epi {
            e(r, 0, fila);
        }
        // SAFETY: AVX-512F/BW/BF16 confirmados arriba; `fila` tiene n elementos y la fila r de `p` tiene n.div_ceil(2)·2
        // (comprobado) y es exclusiva (&mut).
        unsafe { softmax_fila_bf16(fila.as_mut_ptr(), p.as_mut_ptr().add(r * ldp), n) };
    }
    Ok(())
}

/// `exp` para el Softmax bf16 (entrada <= 0 tras restar el máximo): el de `exp_v` sin el tope alto y con Taylor de grado 5
/// (truncamiento 2.5e-6 en |r| <= ln2/2, 160 veces bajo la resolución de bf16).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn exp_sm(x: __m512) -> __m512 {
    // El tope alto (<= 0) hace falta: con un NaN en S el máximo de la fila puede perderse (el `max` devuelve el segundo operando
    // ante NaN) y `x` sería positivo; sin tope `exp` desborda y `inf·0` da NaN, como en la ruta f32.
    let x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.0)), _mm512_setzero_ps());
    let n = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm512_mul_ps(x, _mm512_set1_ps(std::f32::consts::LOG2_E)));
    let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693_145_75), x);
    let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.428_606_8e-6), r);
    let mut y = _mm512_set1_ps(1.0 / 120.0);
    for c in [1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(c));
    }
    _mm512_scalef_ps(y, n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn softmax_fila_bf16(s: *mut f32, d: *mut u16, n: usize) {
    // Máximo con cuatro acumuladores (una sola cadena de `max` estaba limitada por la latencia, no por el ancho).
    let ninf = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut mx = [ninf; 4];
    let mut i = 0;
    while i + 64 <= n {
        for (j, x) in mx.iter_mut().enumerate() {
            *x = _mm512_max_ps(*x, _mm512_loadu_ps(s.add(i + 16 * j)));
        }
        i += 64;
    }
    while i + 16 <= n {
        mx[0] = _mm512_max_ps(mx[0], _mm512_loadu_ps(s.add(i)));
        i += 16;
    }
    let masc = if i < n {
        ((1u32 << (n - i)) - 1) as u16
    } else {
        0
    };
    if masc != 0 {
        mx[0] = _mm512_mask_max_ps(mx[0], masc, mx[0], _mm512_maskz_loadu_ps(masc, s.add(i)));
    }
    let m = _mm512_set1_ps(_mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(mx[0], mx[1]), _mm512_max_ps(mx[2], mx[3]))));
    // Suma en f32 con dos acumuladores: el resultado se redondea a bf16 (8 bits), así que la suma en f64 de la ruta f32 no aporta.
    let (mut acc_a, mut acc_b) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    i = 0;
    while i + 32 <= n {
        let ea = exp_sm(_mm512_sub_ps(_mm512_loadu_ps(s.add(i)), m));
        let eb = exp_sm(_mm512_sub_ps(_mm512_loadu_ps(s.add(i + 16)), m));
        _mm512_storeu_ps(s.add(i), ea);
        _mm512_storeu_ps(s.add(i + 16), eb);
        acc_a = _mm512_add_ps(acc_a, ea);
        acc_b = _mm512_add_ps(acc_b, eb);
        i += 32;
    }
    while i < n {
        let r = (n - i).min(16);
        let mk = ((1u32 << r) - 1) as u16;
        let e = exp_sm(_mm512_sub_ps(_mm512_maskz_loadu_ps(mk, s.add(i)), m));
        _mm512_mask_storeu_ps(s.add(i), mk, e);
        acc_a = _mm512_add_ps(acc_a, _mm512_maskz_mov_ps(mk, e));
        i += r;
    }
    let inv = _mm512_set1_ps(1.0 / _mm512_reduce_add_ps(_mm512_add_ps(acc_a, acc_b)));
    i = 0;
    while i + 32 <= n {
        let lo = _mm512_mul_ps(_mm512_loadu_ps(s.add(i)), inv);
        let hi = _mm512_mul_ps(_mm512_loadu_ps(s.add(i + 16)), inv);
        _mm512_storeu_si512(
            d.add(i) as *mut _,
            core::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(hi, lo)),
        );
        i += 32;
    }
    while i < n {
        let r = (n - i).min(16);
        let v = _mm512_mul_ps(
            _mm512_maskz_loadu_ps(((1u32 << r) - 1) as u16, s.add(i)),
            inv,
        );
        let mut tmp = [0u16; 16];
        _mm256_storeu_si256(
            tmp.as_mut_ptr() as *mut _,
            core::mem::transmute::<__m256bh, __m256i>(_mm512_cvtneps_pbh(v)),
        );
        core::ptr::copy_nonoverlapping(tmp.as_ptr(), d.add(i), r);
        i += r;
    }
    if n & 1 == 1 {
        *d.add(n) = 0;
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn softmax_fila_bf16(_: *mut f32, _: *mut u16, _: usize) {
    unreachable!("bf16 solo existe en x86_64")
}

/// Índice del máximo de cada fila de `n` elementos (el primero en empate; el último si `ultimo`). Una fila con NaN
/// se resuelve con la regla escalar (`a > b`), igual que la referencia.
pub fn argmax_filas_f32(src: &[f32], n: usize, ultimo: bool, sal: &mut [i64]) {
    if n == 0 {
        return;
    }
    for (fila, o) in src.chunks_exact(n).zip(sal.iter_mut()) {
        *o = argmax_fila(fila, ultimo) as i64;
    }
}

fn argmax_escalar(f: &[f32], ultimo: bool) -> usize {
    let mut mejor = 0;
    for k in 1..f.len() {
        if f[k] > f[mejor] || (ultimo && f[k] == f[mejor]) {
            mejor = k;
        }
    }
    mejor
}

fn argmax_fila(f: &[f32], ultimo: bool) -> usize {
    #[cfg(target_arch = "x86_64")]
    if isa() == Isa::Avx512 && f.len() >= 32 {
        // SAFETY: AVX-512F confirmado por `isa()`.
        if let Some(i) = unsafe { argmax512(f, ultimo) } {
            return i;
        }
    }
    argmax_escalar(f, ultimo)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn argmax512(f: &[f32], ultimo: bool) -> Option<usize> {
    let n = f.len();
    let p = f.as_ptr();
    let mut mx = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut nan: __mmask16 = 0;
    let mut i = 0;
    while i + 16 <= n {
        let v = _mm512_loadu_ps(p.add(i));
        nan |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v);
        mx = _mm512_max_ps(mx, v);
        i += 16;
    }
    let masc = if i < n { ((1u32 << (n - i)) - 1) as u16 } else { 0 };
    if masc != 0 {
        let v = _mm512_maskz_loadu_ps(masc, p.add(i));
        nan |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v) & masc;
        mx = _mm512_mask_max_ps(mx, masc, mx, v);
    }
    if nan != 0 {
        return None;
    }
    let m = _mm512_set1_ps(_mm512_reduce_max_ps(mx));
    let mut res = None;
    let mut j = 0;
    while j + 16 <= n {
        let k = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(_mm512_loadu_ps(p.add(j)), m);
        if k != 0 {
            if !ultimo {
                return Some(j + k.trailing_zeros() as usize);
            }
            res = Some(j + 15 - k.leading_zeros() as usize);
        }
        j += 16;
    }
    if masc != 0 {
        let k = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(_mm512_maskz_loadu_ps(masc, p.add(j)), m) & masc;
        if k != 0 {
            if !ultimo {
                return Some(j + k.trailing_zeros() as usize);
            }
            res = Some(j + 15 - k.leading_zeros() as usize);
        }
    }
    res
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use crate::{con_isa, isas_disponibles};

    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 40) as f32 / (1u64 << 24) as f32) * 20.0 - 10.0
    }

    #[test]
    fn softmax_contra_f64() {
        let mut s = 7u64;
        for &n in &[1usize, 3, 8, 16, 17, 50, 129, 1000, 50000] {
            let x: Vec<f32> = (0..n * 3).map(|_| lcg(&mut s)).collect();
            for isa in isas_disponibles() {
                let mut y = vec![0.0; x.len()];
                con_isa(isa, || softmax_filas_f32(&x, &mut y, n));
                for (f, g) in x.chunks(n).zip(y.chunks(n)) {
                    let mx = f.iter().copied().fold(f32::MIN, f32::max) as f64;
                    let sum: f64 = f.iter().map(|&v| (v as f64 - mx).exp()).sum();
                    for (a, b) in f.iter().zip(g) {
                        let r = (*a as f64 - mx).exp() / sum;
                        assert!((r - *b as f64).abs() <= 3e-7 * r.max(1e-3) + 1e-12, "{isa:?} n={n}: {b} vs {r}");
                    }
                }
            }
        }
    }

    #[test]
    fn argmax_igual_a_escalar() {
        let mut s = 11u64;
        for &n in &[1usize, 5, 31, 32, 33, 100, 1000, 50000] {
            for rep in 0..6 {
                let mut x: Vec<f32> = (0..n).map(|_| (lcg(&mut s) * 4.0).round()).collect();
                if rep == 5 && n > 3 {
                    x[n / 2] = f32::NAN;
                }
                for isa in isas_disponibles() {
                    for ultimo in [false, true] {
                        let mut o = [0i64];
                        con_isa(isa, || argmax_filas_f32(&x, n, ultimo, &mut o));
                        assert_eq!(o[0] as usize, argmax_escalar(&x, ultimo), "{isa:?} n={n} ultimo={ultimo}");
                    }
                }
            }
        }
    }

    #[test]
    fn softmax_con_infinitos_y_mascaras() {
        for isa in isas_disponibles() {
            let mut x = vec![0.5f32; 40];
            x[3] = f32::NEG_INFINITY;
            x[17] = -1e30;
            x[39] = -3.0e38;
            let mut y = vec![0.0; 40];
            con_isa(isa, || softmax_filas_f32(&x, &mut y, 40));
            assert!(y.iter().all(|v| v.is_finite()), "{isa:?}: {y:?}");
            assert!(y[3] < 1e-30 && y[17] < 1e-30 && y[39] < 1e-30, "{isa:?}");
            assert!((y.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{isa:?}");
        }
    }
}
