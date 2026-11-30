//! `Depthwise::ejecutar_par` (bandas de filas x bloques de canales) da bit a bit lo mismo que `ejecutar`, con
//! 3x3 y 5x5, pasos 1 y 2, rellenos distintos, residual y varios hilos, tanto en la ruta de dos filas como en la general.
use rutinas::*;

struct Rng(u64);
impl Rng {
    fn sig(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn rango(&mut self, a: usize, b: usize) -> usize {
        a + (self.sig() % (b - a + 1) as u64) as usize
    }
    fn f(&mut self) -> f32 {
        ((self.sig() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.f()).collect()
    }
}

#[test]
fn par_igual_a_serie() {
    let mut r = Rng(0x0A10_6001);
    let mut casos = 0;
    for _ in 0..120 {
        let k = if r.rango(0, 1) == 0 { 3 } else { 5 };
        let cin = r.rango(1, 70);
        let sw = r.rango(1, 2);
        let sh = if k == 3 && r.rango(0, 1) == 0 { 1 } else { r.rango(1, 2) };
        let p = k / 2;
        let (pt, pb, pl, pr) = if r.rango(0, 3) == 0 { (r.rango(0, p), r.rango(0, p), r.rango(0, p), r.rango(0, p)) } else { (p, p, p, p) };
        let g = Geom { cin, cout: cin, kh: k, kw: k, sh, sw, pt, pl, pb, pr };
        let (h, w) = (r.rango(4, 90), r.rango(4, 120));
        let Ok((oh, ow)) = g.salida(h, w) else { continue };
        if oh == 0 || ow == 0 {
            continue;
        }
        let con_res = r.rango(0, 2) == 0;
        let act = [Activacion::Ninguna, Activacion::Relu, Activacion::HardSwish][r.rango(0, 2)];
        let opc = |r: &mut Rng, n: usize| if r.rango(0, 1) == 1 { Some(r.vec(n)) } else { None };
        let prm = Params { pesos: r.vec(cin * k * k), sesgo: opc(&mut r, cin), escala: opc(&mut r, cin), desplazamiento: opc(&mut r, cin), activacion: act, residual_antes: con_res && r.rango(0, 1) == 1 };
        let capa = Depthwise::nueva(g, prm).unwrap();
        let x = r.vec(cin * h * w);
        let mut e = Buf64::ceros(tam_c16(cin, h, w));
        nchw_a_c16(&x, cin, h, w, e.como_mut()).unwrap();
        let res = if con_res {
            let rv = r.vec(cin * oh * ow);
            let mut b = Buf64::ceros(tam_c16(cin, oh, ow));
            nchw_a_c16(&rv, cin, oh, ow, b.como_mut()).unwrap();
            Some(b)
        } else {
            None
        };
        let mut s0 = Buf64::ceros(tam_c16(cin, oh, ow));
        capa.ejecutar(h, w, e.como_ref(), s0.como_mut(), res.as_ref().map(|b| b.como_ref())).unwrap();
        for hilos in [2usize, 3, 8] {
            let mut s1 = Buf64::ceros(tam_c16(cin, oh, ow));
            s1.como_mut().fill(f32::NAN);
            capa.ejecutar_par(h, w, e.como_ref(), s1.como_mut(), res.as_ref().map(|b| b.como_ref()), hilos).unwrap();
            let (a, b) = (s0.como_ref(), s1.como_ref());
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "k={k} cin={cin} {h}x{w} s={sh}x{sw} pads={pt}{pl}{pb}{pr} res={con_res} hilos={hilos}");
        }
        casos += 1;
    }
    assert!(casos > 60, "casos útiles: {casos}");
}

/// Una capa grande de verdad (por encima del mínimo de trabajo) para que sí se reparta.
#[test]
fn par_grande() {
    let mut r = Rng(0x0A10_6002);
    for &(cin, h, w, k, sw) in &[(16usize, 240usize, 240usize, 3usize, 1usize), (32, 240, 240, 3, 2), (48, 90, 120, 5, 1), (16, 200, 200, 3, 1)] {
        let p = k / 2;
        let g = Geom { cin, cout: cin, kh: k, kw: k, sh: sw, sw, pt: p, pl: p, pb: p, pr: p };
        let (oh, ow) = g.salida(h, w).unwrap();
        let prm = Params { pesos: r.vec(cin * k * k), sesgo: None, escala: Some(r.vec(cin)), desplazamiento: Some(r.vec(cin)), activacion: Activacion::Relu, residual_antes: false };
        let capa = Depthwise::nueva(g, prm).unwrap();
        let x = r.vec(cin * h * w);
        let mut e = Buf64::ceros(tam_c16(cin, h, w));
        nchw_a_c16(&x, cin, h, w, e.como_mut()).unwrap();
        let mut s0 = Buf64::ceros(tam_c16(cin, oh, ow));
        capa.ejecutar(h, w, e.como_ref(), s0.como_mut(), None).unwrap();
        let mut s1 = Buf64::ceros(tam_c16(cin, oh, ow));
        s1.como_mut().fill(f32::NAN);
        capa.ejecutar_par(h, w, e.como_ref(), s1.como_mut(), None, 8).unwrap();
        assert!(s0.como_ref().iter().zip(s1.como_ref()).all(|(a, b)| a.to_bits() == b.to_bits()), "cin={cin} {h}x{w} k={k}");
    }
}
