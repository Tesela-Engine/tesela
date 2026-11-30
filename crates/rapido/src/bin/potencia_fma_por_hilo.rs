//! ¿cuánto baja el pico por hilo al cargar N núcleos con FMA f32 contra dpbf16 contra vpdpbusd? (solo registros, sin memoria)
//!   potencia_fma_por_hilo <f32|bf16|int8> <hilos> <segundos>
#![allow(unsafe_op_in_unsafe_fn)]
use core::arch::x86_64::*;
use std::time::Instant;

#[cfg(windows)]
unsafe extern "system" {
    fn GetCurrentThread() -> isize;
    fn SetThreadAffinityMask(h: isize, mask: usize) -> usize;
}

#[target_feature(enable = "avx512f,avx512bw,avx512bf16,avx512vnni")]
unsafe fn bucle(modo: u8, iteraciones: usize) -> f32 {
    let mut a = [_mm512_set1_ps(0.0); 20];
    let x = _mm512_set1_ps(1.0001);
    let y = _mm512_set1_ps(0.9999);
    let mut ai = [_mm512_setzero_si512(); 20];
    let xi = _mm512_set1_epi8(3);
    let yi = _mm512_set1_epi8(2);
    let xb = core::mem::transmute::<__m512, __m512bh>(x);
    for _ in 0..iteraciones {
        for k in 0..20 {
            match modo {
                0 => a[k] = _mm512_fmadd_ps(x, y, a[k]),
                1 => a[k] = _mm512_dpbf16_ps(a[k], xb, xb),
                _ => ai[k] = _mm512_dpbusd_epi32(ai[k], xi, yi),
            }
        }
    }
    let mut s = _mm512_setzero_ps();
    for k in 0..20 {
        s = _mm512_add_ps(s, a[k]);
        s = _mm512_add_ps(s, _mm512_cvtepi32_ps(ai[k]));
    }
    _mm512_reduce_add_ps(s)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let modo = match a[1].as_str() { "f32" => 0u8, "bf16" => 1, _ => 2 };
    let nh: usize = a[2].parse().unwrap();
    let seg: f64 = a[3].parse().unwrap();
    let hs: Vec<_> = (0..nh)
        .map(|k| {
            std::thread::spawn(move || {
                #[cfg(windows)]
                // SAFETY: kernel32 con el pseudo-manejador del hilo actual.
                unsafe {
                    SetThreadAffinityMask(GetCurrentThread(), 1usize << (2 * k));
                }
                let n = 2_000_000usize;
                let t0 = Instant::now();
                let mut tot = 0usize;
                let mut s = 0f32;
                while t0.elapsed().as_secs_f64() < seg {
                    s += unsafe { bucle(modo, n) };
                    tot += n;
                }
                // 20 instrucciones por iteración; operaciones por instrucción: f32 32, bf16 64, int8 128
                let ops = [32.0, 64.0, 128.0][modo as usize];
                (tot as f64 * 20.0 * ops / t0.elapsed().as_secs_f64() / 1e9, s)
            })
        })
        .collect();
    let r: Vec<f64> = hs.into_iter().map(|h| h.join().unwrap().0).collect();
    println!("{} hilos {nh}: GOP/s por hilo min {:.0} media {:.0}", a[1], r.iter().cloned().fold(f64::MAX, f64::min), r.iter().sum::<f64>() / r.len() as f64);
}
