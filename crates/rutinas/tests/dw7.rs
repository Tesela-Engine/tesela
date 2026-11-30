//! Depthwise 7x7 (ConvNeXt): la ruta vectorial coincide con la referencia escalar (tolerancia de suma), con pasos 1 y 2,
//! rellenos distintos, residual, en cada ISA disponible, y `ejecutar_par` da bit a bit lo mismo que `ejecutar`.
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
fn dw7_igual_a_la_referencia() {
    let mut r = Rng(0x0B11_7001);
    let mut casos = 0;
    for isa in isas_disponibles() {
        for _ in 0..80 {
            let k = 7;
            let cin = r.rango(1, 40);
            let (sh, sw) = if r.rango(0, 3) == 0 { (r.rango(1, 2), r.rango(1, 2)) } else { (1, 1) };
            let p = k / 2;
            let (pt, pb, pl, pr) = if r.rango(0, 3) == 0 { (r.rango(0, p), r.rango(0, p), r.rango(0, p), r.rango(0, p)) } else { (p, p, p, p) };
            let g = Geom { cin, cout: cin, kh: k, kw: k, sh, sw, pt, pl, pb, pr };
            let (h, w) = (r.rango(3, 40), r.rango(3, 60));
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
            let rr = res.as_ref().map(|b| b.como_ref());
            let mut s_ref = Buf64::ceros(tam_c16(cin, oh, ow));
            capa.ejecutar_escalar(h, w, e.como_ref(), s_ref.como_mut(), rr).unwrap();
            let mut s0 = Buf64::ceros(tam_c16(cin, oh, ow));
            con_isa(isa, || capa.ejecutar(h, w, e.como_ref(), s0.como_mut(), rr).unwrap());
            for (a, b) in s_ref.como_ref().iter().zip(s0.como_ref()) {
                assert!((a - b).abs() <= 2e-5 * (1.0 + a.abs()), "isa={isa:?} cin={cin} {h}x{w} s={sh}x{sw} pads={pt}{pl}{pb}{pr} res={con_res}: {a} vs {b}");
            }
            for hilos in [2usize, 8] {
                let mut s1 = Buf64::ceros(tam_c16(cin, oh, ow));
                s1.como_mut().fill(f32::NAN);
                con_isa(isa, || capa.ejecutar_par(h, w, e.como_ref(), s1.como_mut(), rr, hilos).unwrap());
                assert!(s0.como_ref().iter().zip(s1.como_ref()).all(|(x, y)| x.to_bits() == y.to_bits()), "par isa={isa:?} cin={cin} {h}x{w}");
            }
            casos += 1;
        }
    }
    assert!(casos > 60, "casos útiles: {casos}");
}
