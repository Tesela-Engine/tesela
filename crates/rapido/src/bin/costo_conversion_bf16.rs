//! costo de la conversión f32 -> bf16 de la entrada de cada 1x1 densa del rec a W=320 (planos de 16 canales x H x W').
//!   costo_conversion_bf16 <cpu>
use std::time::Instant;

#[cfg(windows)]
unsafe extern "system" {
    fn GetCurrentThread() -> isize;
    fn SetThreadAffinityMask(h: isize, mask: usize) -> usize;
}

fn main() {
    let cpu: usize = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(6);
    #[cfg(windows)]
    // SAFETY: kernel32 con el pseudo-manejador del hilo actual.
    unsafe {
        SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu);
    }
    // (cin, H*W') de las 1x1 anchas del rec a W=320 (de `banco perfil`):
    let capas: [(usize, usize); 8] = [(128, 24 * 40), (128, 12 * 80), (240, 12 * 80), (240, 12 * 80), (240, 12 * 80), (240, 12 * 80), (480, 6 * 80), (480, 6 * 80)];
    let mut total = 0.0;
    for (cin, px) in capas {
        let nci = cin / 16;
        let plano = px * 16;
        let x: Vec<f32> = (0..nci * plano).map(|i| (i % 97) as f32 * 0.01).collect();
        for _ in 0..50 {
            std::hint::black_box(rutinas::convierte_entrada_banco(&x, nci, plano));
        }
        let mut t: Vec<f64> = (0..400)
            .map(|_| {
                let t0 = Instant::now();
                std::hint::black_box(rutinas::convierte_entrada_banco(&x, nci, plano));
                t0.elapsed().as_secs_f64() * 1e6
            })
            .collect();
        t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("cin {cin} px {px}: mediana {:.2} us, mínimo {:.2} us", t[t.len() / 2], t[0]);
        total += t[0];
    }
    println!("suma de mínimos de estas 8 capas: {total:.1} us");
}
