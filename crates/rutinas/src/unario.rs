//! Funciones elementales f32 vectorizadas (sigmoide y tanh) con la `exp` de las rutinas (error relativo <= 1.3e-7).
#![allow(unsafe_op_in_unsafe_fn)]
use crate::{Isa, isa};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Unaria {
    Sigmoide,
    Tanh,
    Erf,
}

fn escalar(u: Unaria, x: f32) -> f32 {
    match u {
        Unaria::Sigmoide => (1.0 / (1.0 + (-(x as f64)).exp())) as f32,
        Unaria::Tanh => (x as f64).tanh() as f32,
        Unaria::Erf => crate::erf_f64(x as f64) as f32,
    }
}

/// `dst[i] = f(src[i])`. Mismo largo obligatorio (si no, trabaja con el menor).
pub fn unaria_f32(u: Unaria, src: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    let (src, dst) = (&src[..n], &mut dst[..n]);
    #[cfg(target_arch = "x86_64")]
    match isa() {
        // SAFETY: AVX-512F confirmado por `isa()`; `src` y `dst` miden `n`.
        Isa::Avx512 => return unsafe { u512(u, src, dst) },
        // SAFETY: AVX2+FMA confirmados por `isa()`; `src` y `dst` miden `n`.
        Isa::Avx2 => return unsafe { u256(u, src, dst) },
        Isa::Escalar => {}
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = escalar(u, s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn f512(u: Unaria, x: __m512) -> __m512 {
    let uno = _mm512_set1_ps(1.0);
    match u {
        Unaria::Sigmoide => _mm512_div_ps(uno, _mm512_add_ps(uno, crate::exp_v(_mm512_sub_ps(_mm512_setzero_ps(), x)))),
        Unaria::Tanh => {
            // tanh x = 1 - 2 / (exp(2x) + 1); exp acotada en [-87, 88] satura bien en ±1.
            let e = crate::exp_v(_mm512_add_ps(x, x));
            _mm512_sub_ps(uno, _mm512_div_ps(_mm512_set1_ps(2.0), _mm512_add_ps(e, uno)))
        }
        Unaria::Erf => crate::epilogo::erf_v(x),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn u512(u: Unaria, src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    let mut i = 0;
    while i + 16 <= n {
        _mm512_storeu_ps(dst.as_mut_ptr().add(i), f512(u, _mm512_loadu_ps(src.as_ptr().add(i))));
        i += 16;
    }
    if i < n {
        let mascara = ((1u32 << (n - i)) - 1) as u16;
        let x = _mm512_maskz_loadu_ps(mascara, src.as_ptr().add(i));
        _mm512_mask_storeu_ps(dst.as_mut_ptr().add(i), mascara, f512(u, x));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn f256(u: Unaria, x: crate::avx2::V) -> crate::avx2::V {
    use crate::avx2::*;
    let uno = v_set1_ps(1.0);
    match u {
        Unaria::Sigmoide => v_div_ps(uno, v_add_ps(uno, exp_v2(v_sub_ps(v_setzero_ps(), x)))),
        Unaria::Tanh => {
            let e = exp_v2(v_add_ps(x, x));
            v_sub_ps(uno, v_div_ps(v_set1_ps(2.0), v_add_ps(e, uno)))
        }
        Unaria::Erf => erf_v(x),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn u256(u: Unaria, src: &[f32], dst: &mut [f32]) {
    use crate::avx2::*;
    let n = src.len();
    let mut i = 0;
    while i + 16 <= n {
        v_storeu_ps(dst.as_mut_ptr().add(i), f256(u, v_loadu_ps(src.as_ptr().add(i))));
        i += 16;
    }
    if i < n {
        let (mut ent, mut sal) = ([0.0f32; 16], [0.0f32; 16]);
        ent[..n - i].copy_from_slice(&src[i..]);
        v_storeu_ps(sal.as_mut_ptr(), f256(u, v_loadu_ps(ent.as_ptr())));
        dst[i..].copy_from_slice(&sal[..n - i]);
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use crate::{con_isa, isas_disponibles};

    #[test]
    fn coincide_con_f64() {
        let x: Vec<f32> = (0..1003).map(|i| (i as f32 - 500.0) * 0.04).chain([0.0, 1e-4, -1e-4, 90.0, -90.0]).collect();
        for isa in isas_disponibles() {
            for u in [Unaria::Sigmoide, Unaria::Tanh, Unaria::Erf] {
                let mut y = vec![0.0f32; x.len()];
                con_isa(isa, || unaria_f32(u, &x, &mut y));
                for (a, b) in x.iter().zip(&y) {
                    assert!((escalar(u, *a) - b).abs() <= 2e-7, "{isa:?} {u:?} x={a}: {b} vs {}", escalar(u, *a));
                }
            }
        }
    }
}
