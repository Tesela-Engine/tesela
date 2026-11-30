//! Pico de `vpdpbusd` (24 acumuladores independientes) en GOP/s equivalentes (2 operaciones por MAC), 1 hilo, y el de FMA f32 y
//! `vdpbf16ps` para comparar. Uso: int8_pico [cpu]
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use std::time::Instant;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn vnni(iter: u64) -> i32 {
    let mut a = [_mm512_set1_epi32(1); 24];
    let (x, w) = (_mm512_set1_epi32(std::hint::black_box(0x01020304)), _mm512_set1_epi32(std::hint::black_box(0x01010101)));
    let mut a = std::hint::black_box(a);
    for _ in 0..iter {
        for v in a.iter_mut() {
            *v = _mm512_dpbusd_epi32(*v, x, w);
        }
    }
    let mut s = _mm512_setzero_si512();
    for v in a {
        s = _mm512_add_epi32(s, v);
    }
    _mm512_reduce_add_epi32(s)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn fma(iter: u64) -> f32 {
    let mut a = [_mm512_set1_ps(1.0); 24];
    let (m, c) = (_mm512_set1_ps(std::hint::black_box(0.999_999)), _mm512_set1_ps(std::hint::black_box(1e-7)));
    for _ in 0..iter {
        for v in a.iter_mut() {
            *v = _mm512_fmadd_ps(*v, m, c);
        }
    }
    let mut s = _mm512_setzero_ps();
    for v in a {
        s = _mm512_add_ps(s, v);
    }
    _mm512_reduce_add_ps(s)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn bf16(iter: u64) -> f32 {
    let mut a = [_mm512_set1_ps(1.0); 24];
    let x = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(std::hint::black_box(0x3f803f80)));
    for _ in 0..iter {
        for v in a.iter_mut() {
            *v = _mm512_dpbf16_ps(*v, x, x);
        }
    }
    let mut s = _mm512_setzero_ps();
    for v in a {
        s = _mm512_add_ps(s, v);
    }
    _mm512_reduce_add_ps(s)
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(cpu) = std::env::args().nth(1).and_then(|s| s.parse::<usize>().ok()) {
            rutinas::fijar_hilo(cpu);
        }
        let iter = 20_000_000u64;
        let mejor = |f: &dyn Fn() -> f64| (0..5).map(|_| f()).fold(0.0f64, f64::max);
        // SAFETY: las características se comprueban antes de cada llamada.
        unsafe {
            let g = mejor(&|| { let t = Instant::now(); std::hint::black_box(fma(iter)); iter as f64 * 24.0 * 16.0 * 2.0 / t.elapsed().as_secs_f64() / 1e9 });
            println!("fma f32      {g:7.1} GFLOP/s");
            if std::is_x86_feature_detected!("avx512bf16") {
                let g = mejor(&|| { let t = Instant::now(); std::hint::black_box(bf16(iter)); iter as f64 * 24.0 * 32.0 * 2.0 / t.elapsed().as_secs_f64() / 1e9 });
                println!("vdpbf16ps    {g:7.1} GFLOP/s eq.");
            }
            if std::is_x86_feature_detected!("avx512vnni") {
                let g = mejor(&|| { let t = Instant::now(); std::hint::black_box(vnni(iter)); iter as f64 * 24.0 * 64.0 * 2.0 / t.elapsed().as_secs_f64() / 1e9 });
                println!("vpdpbusd     {g:7.1} GOP/s eq.");
            }
        }
    }
}
