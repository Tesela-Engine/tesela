//! Banco de Conv3C16 contra ConvDensa: exactitud y GFLOP/s en una tira.
use rutinas::{Activacion, Conv3C16, ConvDensa, Formato, Geom, Params, Buf64};
use std::time::Instant;

fn main() {
    let (cin, cout, w, h) = (64usize, 16usize, 416usize, 8usize);
    let mut s = 99u64;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    let pesos: Vec<f32> = (0..cout * cin * 9).map(|_| rnd() * 0.2).collect();
    let sesgo: Vec<f32> = (0..cout).map(|_| rnd()).collect();
    let p = Params { pesos, sesgo: Some(sesgo), escala: None, desplazamiento: None, activacion: Activacion::Relu, residual_antes: false };
    let g = Geom { cin, cout, kh: 3, kw: 3, sh: 1, sw: 1, pt: 1, pl: 1, pb: 1, pr: 1 };
    let d = ConvDensa::nueva(g, Formato::Nchwc16, p.clone()).unwrap();
    let n = Conv3C16::nueva(cin, cout, p).unwrap();
    let cbs = h * w * 16;
    let mut e = Buf64::ceros(4 * cbs);
    for v in e.como_mut().iter_mut() {
        *v = rnd();
    }
    let mut so = Buf64::ceros(h * w * 16);
    let mut sn = Buf64::ceros(h * w * 16);
    d.ejecutar_ventana(h, w, e.como_ref(), cbs, so.como_mut(), cbs, None).unwrap();
    n.ejecutar_filas(h, w, 0, h, e.como_ref(), 0, cbs, sn.como_mut(), 0).unwrap();
    let mx = so.como_ref().iter().zip(sn.como_ref()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("max_abs {mx:.2e}");
    let fl = (h * w * cin * cout * 9 * 2) as f64;
    let t = |f: &mut dyn FnMut()| {
        let mut best = f64::MAX;
        for _ in 0..60 {
            let t0 = Instant::now();
            f();
            best = best.min(t0.elapsed().as_secs_f64());
        }
        best
    };
    let td = t(&mut || d.ejecutar_ventana(h, w, e.como_ref(), cbs, so.como_mut(), cbs, None).unwrap());
    let tn = t(&mut || n.ejecutar_filas(h, w, 0, h, e.como_ref(), 0, cbs, sn.como_mut(), 0).unwrap());
    println!("densa {:.1} GFLOP/s ({:.3} ms)  nueva {:.1} GFLOP/s ({:.3} ms)  pico {:.0}", fl / td / 1e9, td * 1e3, fl / tn / 1e9, tn * 1e3, rutinas::pico_fma_gflops());
}
