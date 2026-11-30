//! ¿el sanitizador muerde? Cada caso comete adrede UNA falta con una clase de acceso de las que usan los
//! kernels. `herramientas/sanitizadores.sh morde` corre cada caso en su proceso y anota si el sanitizador lo informó:
//! lo que no informa es un punto ciego, y debe quedar anotado (`entorno::saneado`) o escrito en la documentación del arnés.
//!
//!   cargo run --example sanitizador_mordida -- <caso>      (sin caso: lista los casos)
#![allow(clippy::missing_safety_doc)]

#[cfg(target_arch = "x86_64")]
mod casos {
    use core::arch::x86_64::*;
    use std::hint::black_box;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// Un bloque de `n` f32 con el final justo en el límite del asignador.
    fn exacto(n: usize) -> Vec<f32> {
        let mut v = Vec::with_capacity(n);
        v.resize(n, 1.0f32);
        black_box(v)
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn load512() {
        let v = exacto(16);
        black_box(_mm512_loadu_ps(v.as_ptr().add(4)));
    }
    #[target_feature(enable = "avx512f")]
    pub unsafe fn store512() {
        let mut v = exacto(16);
        _mm512_storeu_ps(v.as_mut_ptr().add(4), _mm512_set1_ps(2.0));
        black_box(&v);
    }
    #[target_feature(enable = "avx512f")]
    pub unsafe fn maskz_load512() {
        let v = exacto(16);
        black_box(_mm512_maskz_loadu_ps(black_box(0xF000), v.as_ptr().add(4)));
    }
    #[target_feature(enable = "avx512f")]
    pub unsafe fn mask_store512() {
        let mut v = exacto(16);
        _mm512_mask_storeu_ps(v.as_mut_ptr().add(4), black_box(0xF000), _mm512_set1_ps(2.0));
        black_box(&v);
    }
    #[target_feature(enable = "avx,avx2")]
    pub unsafe fn load256() {
        let v = exacto(8);
        black_box(_mm256_loadu_ps(v.as_ptr().add(2)));
    }
    #[target_feature(enable = "avx,avx2")]
    pub unsafe fn maskstore256() {
        let mut v = exacto(8);
        let m = _mm256_set1_epi32(black_box(-1));
        _mm256_maskstore_ps(v.as_mut_ptr().add(2), m, _mm256_set1_ps(2.0));
        black_box(&v);
    }
    #[target_feature(enable = "avx512f")]
    pub unsafe fn gather512() {
        let v = vec![1u8; 64];
        let v = black_box(v);
        let iv = _mm512_set1_epi32(black_box(200));
        black_box(_mm512_i32gather_epi32::<1>(iv, v.as_ptr() as *const i32));
    }
    #[target_feature(enable = "avx,avx2")]
    pub unsafe fn gather256() {
        let v = vec![1u8; 64];
        let v = black_box(v);
        let iv = _mm256_set1_epi32(black_box(200));
        black_box(_mm256_i32gather_epi32::<1>(v.as_ptr() as *const i32, iv));
    }
    #[target_feature(enable = "avx512f")]
    pub unsafe fn stream512() {
        let mut v = vec![0u8; 256];
        let d = black_box(v.as_mut_ptr());
        let p = ((d as usize + 63) & !63) + 256; // alineado y más allá del bloque
        _mm512_stream_si512(p as *mut _, _mm512_set1_epi32(7));
        _mm_sfence();
    }
    /// Sobrelectura de un registro desde un `Buf64`: cae en su holgura de alineación.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn buf64_holgura() {
        let b = rutinas::Buf64::ceros(32);
        let p = black_box(b.como_ref().as_ptr());
        black_box(_mm512_loadu_ps(p.add(32)));
    }
    /// Uso de un búfer grande ya devuelto a la reserva: el bloque sigue vivo para el asignador.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn buf64_reserva() {
        let b = rutinas::Buf64::ceros(1 << 15);
        let p = black_box(b.como_ref().as_ptr());
        drop(b);
        black_box(_mm512_loadu_ps(p.add(64)));
    }
    #[target_feature(enable = "avx512f")]
    pub unsafe fn pila() {
        let a = [1.0f32; 8];
        let p = black_box(a.as_ptr());
        black_box(_mm512_loadu_ps(p));
    }
    #[target_feature(enable = "avx512f")]
    pub unsafe fn uso_tras_soltar() {
        let v = exacto(16);
        let p = black_box(v.as_ptr());
        drop(v);
        black_box(_mm512_loadu_ps(p));
    }
    /// El kernel real sobre `Buf64` justos, en serie y en el pool. Limpios sin falta inyectada (`sanitizadores.sh real`).
    pub fn softmax_real() {
        let src = rutinas::Buf64::ceros(64 * 8);
        let mut dst = rutinas::Buf64::ceros(64 * 8);
        rutinas::softmax_filas_f32_h(src.como_ref(), dst.como_mut(), 64, 1, usize::MAX);
        black_box(&dst);
    }
    pub fn softmax_par() {
        let src = rutinas::Buf64::ceros(64 * 4096);
        let mut dst = rutinas::Buf64::ceros(64 * 4096);
        rutinas::softmax_filas_f32_h(src.como_ref(), dst.como_mut(), 64, 8, 0);
        black_box(&dst);
    }
    pub fn fuga() {
        std::mem::forget(black_box(vec![1u8; 4096]));
    }

    /// Dos hilos escriben la misma memoria sin sincronizar, con accesos de `ancho` bytes.
    fn carrera(ancho: usize) {
        let mut datos = vec![0u8; 256];
        let dir = datos.as_mut_ptr() as usize;
        let listo = AtomicU32::new(0);
        std::thread::scope(|s| {
            for h in 0..2 {
                let listo = &listo;
                s.spawn(move || {
                    listo.fetch_add(1, Ordering::Relaxed);
                    while listo.load(Ordering::Relaxed) < 2 {
                        std::hint::spin_loop();
                    }
                    let p = (dir + 64) as *mut u8;
                    for _ in 0..2000 {
                        // SAFETY: es la falta que se busca; los dos hilos pisan los mismos bytes del bloque.
                        unsafe {
                            match ancho {
                                4 => p.cast::<f32>().write_volatile(h as f32),
                                16 => _mm_storeu_ps(p.cast(), _mm_set1_ps(h as f32)),
                                32 => con_avx(p),
                                _ => con_avx512(p),
                            }
                        }
                    }
                });
            }
        });
        black_box(&datos);
    }
    #[target_feature(enable = "avx,avx2")]
    unsafe fn con_avx(p: *mut u8) {
        _mm256_storeu_ps(p.cast(), _mm256_set1_ps(1.0));
    }
    #[target_feature(enable = "avx512f")]
    unsafe fn con_avx512(p: *mut u8) {
        _mm512_storeu_ps(p.cast(), _mm512_set1_ps(1.0));
    }
    pub fn carrera4() {
        carrera(4)
    }
    pub fn carrera16() {
        carrera(16)
    }
    pub fn carrera32() {
        carrera(32)
    }
    pub fn carrera64() {
        carrera(64)
    }

    /// Lectura de memoria sin iniciar con un registro, y decisión que depende de ella.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn sin_iniciar512() {
        let mut v: Vec<f32> = Vec::with_capacity(32);
        let p = black_box(v.as_mut_ptr());
        let x = _mm512_loadu_ps(p);
        let s = _mm512_reduce_add_ps(x);
        if s > 0.0 {
            println!("positivo");
        }
        black_box(&v);
    }
    pub fn sin_iniciar_escalar() {
        let mut v: Vec<f32> = Vec::with_capacity(32);
        let p = black_box(v.as_mut_ptr());
        // SAFETY: es la falta que se busca.
        let x = unsafe { p.add(3).read() };
        if x > 0.0 {
            println!("positivo");
        }
        black_box(&v);
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    {
        use casos::*;
        type F = unsafe fn();
        // Los `#[target_feature]` se envuelven: un puntero a ellos pide `unsafe` y este binario solo corre en x86-64.
        macro_rules! c {
            ($($n:ident),* $(,)?) => { [$((stringify!($n), (|| unsafe { $n() }) as F)),*] };
        }
        let lista = c![
            load512, store512, maskz_load512, mask_store512, load256, maskstore256, gather512, gather256, stream512,
            buf64_holgura, buf64_reserva, pila, uso_tras_soltar, fuga, carrera4, carrera16, carrera32, carrera64,
            sin_iniciar512, sin_iniciar_escalar, softmax_real, softmax_par,
        ];
        match std::env::args().nth(1) {
            None => lista.iter().for_each(|(n, _)| println!("{n}")),
            Some(q) => {
                let (_, f) = lista.iter().find(|(n, _)| *n == q).expect("caso desconocido");
                // SAFETY: cada caso comete su falta a propósito; este binario solo corre bajo un sanitizador.
                unsafe { f() };
                println!("sin informe");
            }
        }
    }
}
