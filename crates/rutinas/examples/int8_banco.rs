//! Banco de 1x1 f32 / bf16 / INT8 intercalado en un hilo (formas del rec): `int8_banco <cpu> <h> <w>`.
//! Imprime el mínimo de 80 repeticiones por modo y los GOP/s equivalentes (2·cin·cout·píxeles / tiempo).
use rutinas::{Activacion, Buf64, ConvDensa, Formato, Geom, Params, fijar_hilo, tam_c16};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let cpu: usize = a[1].parse().unwrap();
    let (h, w): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    fijar_hilo(cpu);
    let formas: &[(usize, usize)] = &[(480, 16), (240, 16), (64, 16), (16, 16), (16, 32), (32, 64), (64, 64), (64, 128), (128, 128), (128, 240), (240, 240), (240, 480), (480, 480), (120, 384), (240, 120), (120, 504)];
    let mut s = 99u64;
    let mut r = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    for &(cin, cout) in formas {
        let g = Geom { cin, cout, kh: 1, kw: 1, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 };
        let params = Params { pesos: (0..cout * cin).map(|_| r()).collect(), sesgo: Some((0..cout).map(|_| r()).collect()), escala: None, desplazamiento: None, activacion: Activacion::HardSwish, residual_antes: false };
        let q: Vec<i8> = (0..cout * cin).map(|_| (r() * 127.0) as i8).collect();
        let esc = vec![0.01f32; cout];
        let c32 = ConvDensa::nueva(g, Formato::Nchwc16, params.clone()).unwrap();
        let cbf = ConvDensa::nueva(g, Formato::Nchwc16, params.clone()).unwrap().con_bf16().unwrap();
        let c8 = ConvDensa::nueva(g, Formato::Nchwc16, params).unwrap().con_int8(&q, &esc).unwrap();
        let mut ent = Buf64::ceros(tam_c16(cin, h, w));
        for v in ent.como_mut() {
            *v = r();
        }
        let mut sal = Buf64::ceros(c32.tam_salida(h, w).unwrap());
        let mut t = [f64::MAX; 3];
        for _ in 0..80 {
            for (i, c) in [&c32, &cbf, &c8].iter().enumerate() {
                let t0 = Instant::now();
                c.ejecutar(h, w, ent.como_ref(), sal.como_mut(), None).unwrap();
                t[i] = t[i].min(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        let op = 2.0 * (cin * cout * h * w) as f64;
        println!("{cin:4}->{cout:4} f32 {:7.3} ms ({:4.0})  bf16 {:7.3} ({:4.0})  int8 {:7.3} ({:4.0})  | f32/int8 {:.2}x bf16/int8 {:.2}x", t[0], op / t[0] / 1e6, t[1], op / t[1] / 1e6, t[2], op / t[2] / 1e6, t[0] / t[2], t[1] / t[2]);
    }
}
