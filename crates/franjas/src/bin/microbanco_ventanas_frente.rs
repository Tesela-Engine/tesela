//! Micro-banco de las capas del frente (stride 2) en ventanas de filas: GFLOP/s de la misma capa con la imagen
//! completa y con ventanas de R filas. Uso: microbanco_ventanas_frente [reps]
#![forbid(unsafe_code)]
use rutinas::{Activacion, ConvDensa, Formato, Geom, Params, tam_c16};
use std::time::Instant;

fn vecf(n: usize, mut s: u64) -> Vec<f32> {
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn mediana(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let reps: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(7);
    let w: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(1280);
    let h = 1664usize;
    let (h2, w2) = (h / 2, w / 2);
    // (nombre, fmt, cin, cout, k, s, pl, pr, ancho de entrada, alto de entrada)
    let casos: [(&str, Formato, usize, usize, usize, usize, usize, usize, usize, usize); 4] = [
        ("Conv.0 tallo 3->16 3x3 s2", Formato::Nchw, 3, 16, 3, 2, 1, 1, w, h),
        ("Conv.1 16->8 2x2", Formato::Nchwc16, 16, 8, 2, 1, 0, 1, w2, h2),
        ("Conv.2 8->16 2x2", Formato::Nchwc16, 8, 16, 2, 1, 0, 1, w2, h2),
        ("Conv.3 32->16 3x3 s2", Formato::Nchwc16, 32, 16, 3, 2, 1, 1, w2, h2),
    ];
    for (nombre, fmt, cin, cout, k, s, pl, pr, wi, hi) in casos {
        let g = Geom { cin, cout, kh: k, kw: k, sh: s, sw: s, pt: 0, pl, pb: 0, pr };
        let p = Params { pesos: vecf(cout * cin * k * k, 3), sesgo: Some(vecf(cout, 4)), escala: None, desplazamiento: None, activacion: Activacion::Relu, residual_antes: false };
        let capa = ConvDensa::nueva(g, fmt, p).unwrap();
        let ent_len = if fmt == Formato::Nchw { cin * hi * wi } else { tam_c16(cin, hi, wi) };
        let x = vecf(ent_len, 9);
        let cbs_in = if fmt == Formato::Nchw { hi * wi } else { hi * wi * 16 };
        let (oh, ow) = (((hi + 2 - k) / s) + 1, ((wi + pl + pr - k) / s) + 1);
        let mut y = vec![0.0f32; tam_c16(cout, oh, ow)];
        let flops = 2.0 * (oh * ow * cout * cin * k * k) as f64;
        // ventanas de R filas de SALIDA (con halo de entrada), sobre el mismo búfer completo
        for r in [0usize, 1, 2, 4, 8, 16] {
            let mut cache: std::collections::HashMap<(usize, usize), ConvDensa> = std::collections::HashMap::new();
            let mut t = Vec::new();
            for _ in 0..reps + 2 {
                let t0 = Instant::now();
                if r == 0 {
                    capa.ejecutar_ventana(hi, wi, &x, cbs_in, &mut y, oh * ow * 16, None).unwrap();
                } else {
                    let mut o0 = 0;
                    while o0 < oh {
                        let o1 = (o0 + r).min(oh);
                        let (ilo, ihi) = ((o0 * s) as isize - if k == 3 { 1 } else { 0 }, ((o1 - 1) * s + k) as isize - if k == 3 { 1 } else { 0 });
                        let (lo, hi_) = (ilo.max(0) as usize, (ihi.min(hi as isize)) as usize);
                        // instancia con los rellenos efectivos de esta ventana
                        let mut g2 = g;
                        g2.pt = (lo as isize - ilo) as usize;
                        g2.pb = (ihi - hi_ as isize).max(0) as usize;
                        let c2 = cache.entry((g2.pt, g2.pb)).or_insert_with(|| ConvDensa::nueva(g2, fmt, capa_params(&g, cin, cout, k)).unwrap());
                        let e = if fmt == Formato::Nchw { &x[lo * wi..] } else { &x[lo * wi * 16..] };
                        c2.ejecutar_ventana(hi_ - lo, wi, e, cbs_in, &mut y[o0 * ow * 16..], oh * ow * 16, None).unwrap();
                        o0 = o1;
                    }
                }
                t.push(t0.elapsed().as_secs_f64());
            }
            let m = mediana(t[2..].to_vec());
            println!("{nombre:<28} ventana={:>4} filas  {:>8.2} ms  {:>6.1} GFLOP/s", if r == 0 { oh } else { r }, m * 1e3, flops / m / 1e9);
        }
    }
}

fn capa_params(_g: &Geom, cin: usize, cout: usize, k: usize) -> Params {
    Params { pesos: vecf(cout * cin * k * k, 3), sesgo: Some(vecf(cout, 4)), escala: None, desplazamiento: None, activacion: Activacion::Relu, residual_antes: false }
}
