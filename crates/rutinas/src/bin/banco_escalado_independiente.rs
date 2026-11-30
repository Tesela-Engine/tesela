//! escalado puro. `T` hilos propios, cada uno con su GEMM privado (m,k,n/T) sobre A, B y C privadas, sincronizados con
//! una barrera de espera activa en cada iteración. Da el techo de escalado sin reparto compartido ni el pool.
use rutinas::*;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::time::Instant;

fn llena(n: usize, semilla: u64) -> Vec<f32> {
    let mut s = semilla | 1;
    (0..n).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5 }).collect()
}

fn main() {
    let t: usize = std::env::var("T").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let compartida = std::env::var("COMPARTIDA").is_ok();
    for arg in std::env::args().skip(1) {
        let f: Vec<usize> = arg.split(',').map(|x| x.parse().unwrap()).collect();
        let (m, k, n) = (f[0], f[1], f[2]);
        let nt = n / t;
        let iters = 400;
        let llegada = AtomicUsize::new(0);
        let tiempos = std::sync::Mutex::new(vec![0.0f64; iters]);
        let a_comun = llena(m * k, 1);
        std::thread::scope(|sc| {
            for id in 0..t {
                let (llegada, tiempos, a_comun) = (&llegada, &tiempos, &a_comun);
                sc.spawn(move || {
                    let a_prop = llena(m * k, 10 + id as u64);
                    let a = if compartida { a_comun } else { &a_prop };
                    let pesos: Vec<BEmpaquetada> = (0..12).map(|i| empaquetar_b(k, nt, &llena(k * nt, 100 + i + 100 * id as u64)).unwrap()).collect();
                    let mut c = vec![0.0f32; m * nt];
                    let mut t0 = Instant::now();
                    for it in 0..iters + 20 {
                        // barrera de espera activa
                        let g = (2 * it + 1) * t;
                        llegada.fetch_add(1, AcqRel);
                        while llegada.load(Acquire) < g { std::hint::spin_loop(); }
                        if id == 0 { t0 = Instant::now(); }
                        sgemm_lote_emp(m, &[(0, 0)], a, &pesos[it % 12], &mut c, 1).unwrap();
                        llegada.fetch_add(1, AcqRel);
                        while llegada.load(Acquire) < (2 * it + 2) * t { std::hint::spin_loop(); }
                        if id == 0 && it >= 20 { tiempos.lock().unwrap()[it - 20] = t0.elapsed().as_secs_f64(); }
                    }
                });
            }
        });
        let mut v = tiempos.into_inner().unwrap();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = v[v.len() / 2];
        println!("{arg} T={t} compartida={compartida}: mediana {:.1} us (min {:.1}) -> {:.0} GFLOP/s", med * 1e6, v[0] * 1e6, 2.0 * (m * k * n) as f64 / med / 1e9);
    }
}
