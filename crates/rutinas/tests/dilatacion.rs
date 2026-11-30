//! Densa con dilatación y reparto por hilos contra la referencia escalar (f64) y contra la ejecución de un hilo.
use rutinas::referencia::conv_nchw_dil;
use rutinas::*;

struct Rng(u64);
impl Rng {
    fn sig(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f(&mut self) -> f32 {
        ((self.sig() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.f()).collect()
    }
}

fn caso(r: &mut Rng, cin: usize, cout: usize, k: usize, s: usize, d: usize, p: usize, h: usize, w: usize, fmt: Formato, res: bool) {
    let g = Geom { cin, cout, kh: k, kw: k, sh: s, sw: s, pt: p, pl: p, pb: p, pr: p };
    let params = Params {
        pesos: r.vec(cout * cin * k * k),
        sesgo: None,
        escala: Some(r.vec(cout).iter().map(|v| 1.0 + 0.3 * v).collect()),
        desplazamiento: Some(r.vec(cout)),
        activacion: Activacion::Relu,
        residual_antes: true,
    };
    let densa = ConvDensa::nueva(g, fmt, params.clone()).unwrap().con_dilatacion(d, d).unwrap();
    let (oh, ow) = densa.forma_salida(h, w).unwrap();
    let x = r.vec(cin * h * w);
    let rnchw = r.vec(cout * oh * ow);
    let rf = conv_nchw_dil(&g, 1, &params, h, w, &x, if res { Some(&rnchw) } else { None }, (d, d)).unwrap();
    let mut xe = vec![0.0; densa.tam_entrada(h, w)];
    if fmt == Formato::Nchw {
        xe.copy_from_slice(&x);
    } else {
        nchw_a_c16(&x, cin, h, w, &mut xe).unwrap();
    }
    let mut re = vec![0.0; tam_c16(cout, oh, ow)];
    nchw_a_c16(&rnchw, cout, oh, ow, &mut re).unwrap();
    let rr = if res { Some(&re[..]) } else { None };
    let mut y1 = vec![0.0; tam_c16(cout, oh, ow)];
    densa.ejecutar(h, w, &xe, &mut y1, rr).unwrap();
    let mut yn = vec![0.0; tam_c16(cout, oh, ow)];
    densa.ejecutar_par(h, w, &xe, &mut yn, rr, 5).unwrap();
    assert_eq!(y1, yn, "hilos distinto de un hilo (k={k} s={s} d={d} p={p} {h}x{w})");
    let mut y = vec![0.0; cout * oh * ow];
    c16_a_nchw(&y1, cout, oh, ow, &mut y).unwrap();
    // sin residual de referencia cuando res = false el residual de la referencia no se aplica
    for (i, (a, b)) in rf.iter().zip(&y).enumerate() {
        let tol = 2e-4 * (a.abs() as f64 + 1.0);
        if res {
            assert!((*a as f64 - *b as f64).abs() <= tol, "i={i} ref={a} obtenido={b} (k={k} s={s} d={d} p={p} {h}x{w})");
        } else {
            assert!((*a as f64 - *b as f64).abs() <= tol, "i={i} ref={a} obtenido={b} (k={k} s={s} d={d} p={p} {h}x{w})");
        }
    }
}

#[test]
fn dilatada_contra_referencia_y_hilos() {
    let mut r = Rng(0x9e3779b97f4a7c15);
    for &(k, s, d, p, h, w) in &[(3, 1, 1, 1, 17, 23), (3, 1, 2, 2, 20, 19), (3, 1, 6, 6, 30, 41), (3, 1, 18, 18, 45, 31), (5, 1, 3, 6, 40, 33), (5, 2, 1, 2, 31, 29), (5, 1, 1, 0, 24, 24), (3, 2, 3, 3, 33, 27), (1, 1, 1, 0, 64, 70), (3, 1, 12, 12, 26, 26)] {
        for &(cin, cout) in &[(16, 16), (24, 40), (32, 64), (48, 48), (40, 144)] {
            for res in [false, true] {
                caso(&mut r, cin, cout, k, s, d, p, h, w, Formato::Nchwc16, res);
            }
        }
        caso(&mut r, 3, 32, k, s, d, p, h, w, Formato::Nchw, true);
    }
}
