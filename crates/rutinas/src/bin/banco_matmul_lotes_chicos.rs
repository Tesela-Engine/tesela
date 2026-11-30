//! Banco de MatMul por lotes pequeños: `lote,m,k,n` por argumento; imprime GFLOP/s de un hilo y de `H` hilos.
use rutinas::*;
use std::time::Instant;

fn llena(n: usize, semilla: u64) -> Vec<f32> {
    let mut s = semilla | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

fn mediana(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let hilos: usize = std::env::var("H").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    println!("pico_1h={:.0} GFLOP/s isa={}", pico_fma_gflops(), isa().nombre());
    for arg in std::env::args().skip(1) {
        let f: Vec<usize> = arg.split(',').map(|x| x.parse().unwrap()).collect();
        let (l, m, k, n) = (f[0], f[1], f[2], f[3]);
        let a = llena(l * m * k, 1);
        let b = llena(l * k * n, 2);
        let mut c = vec![0.0f32; l * m * n];
        let offs: Vec<Offsets> = (0..l).map(|i| (i * m * k, i * k * n, i * m * n)).collect();
        let flops = 2.0 * (l * m * n * k) as f64;
        let mut ts = Vec::new();
        for r in 0..25 {
            let t = Instant::now();
            sgemm_lote(m, n, k, &offs, &a, &b, &mut c, hilos).unwrap();
            if r >= 3 {
                ts.push(t.elapsed().as_secs_f64());
            }
        }
        let t = mediana(ts);
        let mut cr = vec![0.0f32; m * n];
        let mut maxerr = 0f32;
        for &(oa, ob, oc) in offs.iter().take(3) {
            sgemm_ref(m, n, k, &a[oa..oa + m * k], &b[ob..ob + k * n], &mut cr);
            for (x, y) in cr.iter().zip(&c[oc..oc + m * n]) {
                maxerr = maxerr.max((x - y).abs());
            }
        }
        println!("{arg}: {:.1} us  {:.1} GFLOP/s  err={:.1e}", t * 1e6, flops / t / 1e9, maxerr);
    }
}
