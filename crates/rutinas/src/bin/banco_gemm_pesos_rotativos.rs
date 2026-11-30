//! Banco: GEMM chico con B empaquetada y 12 pesos rotativos (como las capas de un transformer).
//! Uso: `H=8 banco_gemm_pesos_rotativos m,k,n ...`; imprime us por llamada y GFLOP/s, sin y con epílogo (sesgo).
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
    let pesos: usize = std::env::var("PESOS").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
    println!("pico_1h={:.0} GFLOP/s isa={} H={hilos}", pico_fma_gflops(), isa().nombre());
    for arg in std::env::args().skip(1) {
        let f: Vec<usize> = arg.split(',').map(|x| x.parse().unwrap()).collect();
        let (m, k, n) = (f[0], f[1], f[2]);
        let a = llena(m * k, 1);
        let bs: Vec<BEmpaquetada> = (0..pesos).map(|i| empaquetar_b(k, n, &llena(k * n, 2 + i as u64)).unwrap()).collect();
        let sesgo = llena(n, 9);
        let mut craw = vec![0.0f32; m * n + 32];
        let off = (craw.as_ptr() as usize).wrapping_neg() / 4 % 16;
        let desalin: usize = std::env::var("DESALIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let c = &mut craw[off + desalin..off + desalin + m * n];
        let flops = 2.0 * (m * n * k) as f64;
        for con_epi in if std::env::var("REV").is_ok() { [true, false] } else { [false, true] } {
            let mut ts = Vec::new();
            let epi = |_f: usize, j0: usize, t: &mut [f32]| {
                for (v, s) in t.iter_mut().zip(&sesgo[j0..]) {
                    *v += *s;
                }
            };
            for r in 0..(3 + 20 * pesos) {
                let t = Instant::now();
                let e: Option<Epilogo> = if con_epi { Some(&epi) } else { None };
                sgemm_lote_emp_epi(m, &[(0, 0)], &a, &bs[r % pesos], c, hilos, e).unwrap();
                if r >= 3 {
                    ts.push(t.elapsed().as_secs_f64());
                }
            }
            let t = mediana(ts);
            println!("{arg} epi={con_epi}: {:.1} us  {:.1} GFLOP/s", t * 1e6, flops / t / 1e9);
        }
    }
}
