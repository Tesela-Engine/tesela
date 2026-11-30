//! LLVM no instrumenta para TSan los accesos de 32 ni de 64 bytes (`getMemoryAccessFuncIndex` solo admite
//! 1 a 16 bytes; la mordida `carrera32` y `carrera64` de `sanitizador_mordida` lo mide). Sin esto, TSan no ve ni un acceso de los
//! kernels AVX2 y AVX-512. `herramientas/sanitizadores.sh` copia este archivo a una COPIA de las fuentes y añade a cada
//! `use core::arch::x86_64::*;` un `use` explícito de estos nombres, que tapa al glob. No forma parte del código normal.
#![allow(clippy::missing_safety_doc)]

use core::arch::x86_64 as a;
use core::arch::x86_64::{__m256, __m256i, __m512, __m512i, __mmask16};
use core::ffi::c_void;

unsafe extern "C" {
    fn __tsan_read_range(p: *const c_void, n: usize);
    fn __tsan_write_range(p: *const c_void, n: usize);
}

#[inline(always)]
unsafe fn lee<T>(p: *const T, n: usize) {
    unsafe { __tsan_read_range(p.cast(), n) }
}
#[inline(always)]
unsafe fn escribe<T>(p: *const T, n: usize) {
    unsafe { __tsan_write_range(p.cast(), n) }
}

#[inline]
#[target_feature(enable = "avx512f")]
pub unsafe fn _mm512_loadu_ps(p: *const f32) -> __m512 {
    unsafe { lee(p, 64) };
    unsafe { a::_mm512_loadu_ps(p) }
}
#[inline]
#[target_feature(enable = "avx512f")]
pub unsafe fn _mm512_storeu_ps(p: *mut f32, v: __m512) {
    unsafe { escribe(p, 64) };
    unsafe { a::_mm512_storeu_ps(p, v) }
}
#[inline]
#[target_feature(enable = "avx512f")]
pub unsafe fn _mm512_loadu_si512(p: *const __m512i) -> __m512i {
    unsafe { lee(p, 64) };
    unsafe { a::_mm512_loadu_si512(p) }
}
#[inline]
#[target_feature(enable = "avx512f")]
pub unsafe fn _mm512_storeu_si512(p: *mut __m512i, v: __m512i) {
    unsafe { escribe(p, 64) };
    unsafe { a::_mm512_storeu_si512(p, v) }
}
/// Solo los carriles de la máscara: un kernel de cola no toca los demás, que pueden ser de otro hilo.
#[inline]
#[target_feature(enable = "avx512f")]
pub unsafe fn _mm512_maskz_loadu_ps(k: __mmask16, p: *const f32) -> __m512 {
    for i in 0..16 {
        if k >> i & 1 != 0 {
            unsafe { lee(p.wrapping_add(i), 4) };
        }
    }
    unsafe { a::_mm512_maskz_loadu_ps(k, p) }
}
#[inline]
#[target_feature(enable = "avx512f")]
pub unsafe fn _mm512_mask_storeu_ps(p: *mut f32, k: __mmask16, v: __m512) {
    for i in 0..16 {
        if k >> i & 1 != 0 {
            unsafe { escribe(p.wrapping_add(i), 4) };
        }
    }
    unsafe { a::_mm512_mask_storeu_ps(p, k, v) }
}
#[inline]
#[target_feature(enable = "avx512f")]
pub unsafe fn _mm512_stream_si512(p: *mut __m512i, v: __m512i) {
    unsafe { escribe(p, 64) };
    unsafe { a::_mm512_stream_si512(p, v) }
}
#[inline]
#[target_feature(enable = "avx")]
pub unsafe fn _mm256_loadu_ps(p: *const f32) -> __m256 {
    unsafe { lee(p, 32) };
    unsafe { a::_mm256_loadu_ps(p) }
}
#[inline]
#[target_feature(enable = "avx")]
pub unsafe fn _mm256_storeu_ps(p: *mut f32, v: __m256) {
    unsafe { escribe(p, 32) };
    unsafe { a::_mm256_storeu_ps(p, v) }
}
#[inline]
#[target_feature(enable = "avx")]
pub unsafe fn _mm256_loadu_si256(p: *const __m256i) -> __m256i {
    unsafe { lee(p, 32) };
    unsafe { a::_mm256_loadu_si256(p) }
}
#[inline]
#[target_feature(enable = "avx")]
pub unsafe fn _mm256_storeu_si256(p: *mut __m256i, v: __m256i) {
    unsafe { escribe(p, 32) };
    unsafe { a::_mm256_storeu_si256(p, v) }
}
#[inline]
#[target_feature(enable = "avx")]
pub unsafe fn _mm256_maskstore_ps(p: *mut f32, m: __m256i, v: __m256) {
    let bits = a::_mm256_movemask_ps(a::_mm256_castsi256_ps(m));
    for i in 0..8 {
        if bits >> i & 1 != 0 {
            unsafe { escribe(p.wrapping_add(i), 4) };
        }
    }
    unsafe { a::_mm256_maskstore_ps(p, m, v) }
}
