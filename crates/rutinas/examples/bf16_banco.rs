//! Banco de ConvDensa f32 contra bf16, intercalado en un hilo: `bf16_banco <cpu> <h> <w>` con las formas del det y del rec.
//! Imprime ms (mínimo de 60 repeticiones) y GFLOP/s equivalentes por forma.
use rutinas::{Activacion, Buf64, ConvDensa, Formato, Geom, Params, fijar_hilo, tam_c16};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let cpu: usize = a[1].parse().unwrap();
    let (h, w): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    fijar_hilo(cpu);
    let formas: &[(usize, usize, usize)] = &[
        (16, 16, 1), (16, 64, 1), (64, 16, 1), (32, 64, 1), (64, 32, 1), (48, 96, 1), (96, 48, 1), (64, 128, 1), (128, 64, 1), (160, 320, 1), (320, 160, 1),
        (240, 240, 1), (480, 120, 1), (64, 16, 3), (32, 16, 3), (32, 32, 3), (64, 64, 3),
    ];
    let mut s = 99u64;
    let mut r = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    for &(cin, cout, k) in formas {
        let p = if k == 1 { 0 } else { 1 };
        let g = Geom { cin, cout, kh: k, kw: k, sh: 1, sw: 1, pt: p, pl: p, pb: p, pr: p };
        let params = Params { pesos: (0..cout * cin * k * k).map(|_| r()).collect(), sesgo: Some((0..cout).map(|_| r()).collect()), escala: None, desplazamiento: None, activacion: Activacion::Relu, residual_antes: false };
        let c32 = ConvDensa::nueva(g, Formato::Nchwc16, params.clone()).unwrap();
        let cbf = ConvDensa::nueva(g, Formato::Nchwc16, params).unwrap().con_bf16().unwrap();
        let mut ent = Buf64::ceros(tam_c16(cin, h, w));
        for v in ent.como_mut() {
            *v = r();
        }
        let mut sal = Buf64::ceros(c32.tam_salida(h, w).unwrap());
        let mut t = [f64::MAX; 2];
        for _ in 0..60 {
            for (i, c) in [&c32, &cbf].iter().enumerate() {
                let t0 = Instant::now();
                c.ejecutar(h, w, ent.como_ref(), sal.como_mut(), None).unwrap();
                t[i] = t[i].min(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        let flop = 2.0 * (cin * cout * k * k * h * w) as f64;
        println!("{{\"cin\":{cin},\"cout\":{cout},\"k\":{k},\"f32_ms\":{:.3},\"bf16_ms\":{:.3},\"x\":{:.2},\"gflops_f32\":{:.0},\"gflops_bf16\":{:.0}}}", t[0], t[1], t[0] / t[1], flop / t[0] / 1e6, flop / t[1] / 1e6);
    }
}
