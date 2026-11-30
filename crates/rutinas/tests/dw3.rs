//! Pruebas de la ruta de dos filas del depthwise 3x3: contra la referencia escalar, contra la ruta general,
//! con ventana de bloques (pasos mayores que el plano, huecos de NaN que no deben tocarse) y determinismo bit a bit.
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

fn geom(cin: usize, sw: usize) -> Geom {
    Geom { cin, cout: cin, kh: 3, kw: 3, sh: 1, sw, pt: 1, pl: 1, pb: 1, pr: 1 }
}

fn params(r: &mut Rng, cin: usize, act: Activacion) -> Params {
    let opc = |r: &mut Rng, n: usize| if r.rango(0, 1) == 1 { Some(r.vec(n)) } else { None };
    Params { pesos: r.vec(cin * 9), sesgo: opc(r, cin), escala: opc(r, cin), desplazamiento: opc(r, cin), activacion: act, residual_antes: false }
}

fn error_rel(y: &[f32], r: &[f32]) -> f64 {
    let rms = (r.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / r.len().max(1) as f64).sqrt();
    y.iter().zip(r).map(|(a, b)| if a.is_nan() { f64::INFINITY } else { (*a as f64 - *b as f64).abs() / (b.abs() as f64 + rms + 1e-9) }).fold(0.0, f64::max)
}

/// Una capa completa: compara con la referencia, con la ruta general y entre ejecuciones.
fn caso(r: &mut Rng, cin: usize, h: usize, w: usize, sw: usize, act: Activacion) {
    let mut g = geom(cin, sw);
    if h >= 3 && r.rango(0, 2) == 0 {
        g.pt = r.rango(0, 1);
        g.pb = r.rango(0, 1);
    }
    if r.rango(0, 3) == 0 {
        g.pr = 0;
    }
    if g.salida(h, w).is_err() {
        return;
    }
    let p = params(r, cin, act);
    let capa = Depthwise::nueva(g, p.clone()).unwrap();
    let general = Depthwise::nueva(g, p.clone()).unwrap().sin_ruta_dw3();
    let (oh, ow) = g.salida(h, w).unwrap();
    let x = r.vec(cin * h * w);
    let mut e = Buf64::ceros(tam_c16(cin, h, w));
    nchw_a_c16(&x, cin, h, w, e.como_mut()).unwrap();
    let refe = referencia::conv_nchw(&g, cin, &p, h, w, &x, None).unwrap();
    let corre = |c: &Depthwise, relleno: f32| {
        let mut s = Buf64::ceros(tam_c16(cin, oh, ow));
        s.como_mut().fill(relleno);
        c.ejecutar(h, w, e.como_ref(), s.como_mut(), None).unwrap();
        let mut y = vec![0.0; cin * oh * ow];
        c16_a_nchw(s.como_ref(), cin, oh, ow, &mut y).unwrap();
        y
    };
    let (y1, y2, yg) = (corre(&capa, f32::NAN), corre(&capa, 77.5), corre(&general, f32::NAN));
    let ctx = format!("cin={cin} {h}x{w} sw={sw} act={act:?}");
    assert!(error_rel(&y1, &refe) < 1e-5, "{ctx}: contra la referencia {}", error_rel(&y1, &refe));
    assert!(error_rel(&yg, &refe) < 1e-5, "{ctx}: ruta general {}", error_rel(&yg, &refe));
    assert!(y1.iter().zip(&y2).all(|(a, b)| a.to_bits() == b.to_bits()), "{ctx}: no determinista");
}

fn act_al_azar(r: &mut Rng) -> Activacion {
    [Activacion::Ninguna, Activacion::Relu, Activacion::HardSwish, Activacion::HARD_SIGMOID_ONNX, Activacion::Gelu, Activacion::Swish][r.rango(0, 5)]
}

#[test]
fn dw3_aleatorio_contra_referencia() {
    let mut r = Rng(0xD3D3_0006);
    for _ in 0..400 {
        let (cin, sw) = (r.rango(1, 100), r.rango(1, 2));
        let (h, w) = if r.rango(0, 4) == 0 { (r.rango(1, 30), r.rango(1, 130)) } else { (r.rango(1, 9), r.rango(1, 45)) };
        let act = act_al_azar(&mut r);
        caso(&mut r, cin, h, w, sw, act);
    }
}

#[test]
fn dw3_formas_reales_del_rec() {
    let mut r = Rng(0xD3D3_0007);
    for w in [80, 160, 320] {
        for (cin, h, sw) in [(16, 24, 1), (32, 24, 1), (64, 24, 1), (128, 12, 1), (128, 12, 2)] {
            for act in [Activacion::Ninguna, Activacion::Relu, Activacion::HardSwish] {
                caso(&mut r, cin, h, w, sw, act);
            }
        }
    }
}

#[test]
fn dw3_con_residual_o_otro_paso_usa_la_ruta_general() {
    // Con residual la ruta de dos filas no se usa; el resultado debe seguir siendo el de la referencia.
    let mut r = Rng(0xD3D3_0008);
    for _ in 0..40 {
        let (cin, h, w) = (r.rango(1, 40), r.rango(1, 9), r.rango(1, 40));
        let g = geom(cin, 1);
        let p = params(&mut r, cin, Activacion::Relu);
        let capa = Depthwise::nueva(g, p.clone()).unwrap();
        let x = r.vec(cin * h * w);
        let res = r.vec(cin * h * w);
        let mut e = Buf64::ceros(tam_c16(cin, h, w));
        nchw_a_c16(&x, cin, h, w, e.como_mut()).unwrap();
        let mut rc = Buf64::ceros(tam_c16(cin, h, w));
        nchw_a_c16(&res, cin, h, w, rc.como_mut()).unwrap();
        let refe = referencia::conv_nchw(&g, cin, &p, h, w, &x, Some(&res)).unwrap();
        let mut s = Buf64::ceros(tam_c16(cin, h, w));
        capa.ejecutar(h, w, e.como_ref(), s.como_mut(), Some(rc.como_ref())).unwrap();
        let mut y = vec![0.0; cin * h * w];
        c16_a_nchw(s.como_ref(), cin, h, w, &mut y).unwrap();
        assert!(error_rel(&y, &refe) < 1e-5, "cin={cin} {h}x{w}");
    }
}

#[test]
fn dw3_con_ventana_no_toca_los_huecos_y_coincide() {
    let mut r = Rng(0xD3D3_0009);
    for _ in 0..60 {
        let (cin, sw) = (r.rango(1, 70), r.rango(1, 2));
        let (h, w) = (r.rango(1, 10), r.rango(1, 50));
        let act = [Activacion::Ninguna, Activacion::Relu, Activacion::HardSwish][r.rango(0, 2)];
        let g = geom(cin, sw);
        let capa = Depthwise::nueva(g, params(&mut r, cin, act)).unwrap();
        let (oh, ow) = g.salida(h, w).unwrap();
        let nb = bloques(cin);
        let x = r.vec(cin * h * w);
        let mut e = Buf64::ceros(tam_c16(cin, h, w));
        nchw_a_c16(&x, cin, h, w, e.como_mut()).unwrap();
        let mut s0 = Buf64::ceros(tam_c16(cin, oh, ow));
        capa.ejecutar(h, w, e.como_ref(), s0.como_mut(), None).unwrap();
        // Ventana: pasos con huecos de NaN entre planos.
        let (ci_p, so_p) = (h * w * 16, oh * ow * 16);
        let (ec, sc) = (ci_p + 16 * r.rango(1, 5), so_p + 16 * r.rango(1, 5));
        let mut ev = Buf64::ceros(nb * ec);
        ev.como_mut().fill(f32::NAN);
        let mut sv = Buf64::ceros(nb * sc);
        sv.como_mut().fill(f32::NAN);
        for b in 0..nb {
            ev.como_mut()[b * ec..b * ec + ci_p].copy_from_slice(&e.como_ref()[b * ci_p..(b + 1) * ci_p]);
        }
        capa.ejecutar_ventana(h, w, ev.como_ref(), ec, sv.como_mut(), sc, None).unwrap();
        for b in 0..nb {
            let (a, c) = (&sv.como_ref()[b * sc..b * sc + so_p], &s0.como_ref()[b * so_p..(b + 1) * so_p]);
            assert!(a.iter().zip(c).all(|(p, q)| p.to_bits() == q.to_bits()), "cin={cin} {h}x{w} sw={sw}: ventana distinta");
            assert!(sv.como_ref()[b * sc + so_p..(b + 1) * sc].iter().all(|v| v.is_nan()), "escribió fuera del plano");
        }
    }
}

#[test]
fn dw3_franjas_dan_los_mismos_bits_que_la_imagen_entera() {
    // Las franjas interiores del det llaman con pads verticales 0: deben dar lo mismo que la imagen entera.
    let mut r = Rng(0xD3D3_000A);
    for _ in 0..80 {
        let (cin, sw) = (r.rango(1, 40), r.rango(1, 2));
        let (h, w) = (r.rango(4, 20), r.rango(1, 60));
        let act = [Activacion::Ninguna, Activacion::Relu, Activacion::HardSwish][r.rango(0, 2)];
        let p = params(&mut r, cin, act);
        let g = geom(cin, sw);
        let (oh, ow) = g.salida(h, w).unwrap();
        let x = r.vec(cin * h * w);
        let corre = |g: Geom, filas: &[f32], hh: usize| {
            let capa = Depthwise::nueva(g, p.clone()).unwrap();
            let (o_h, o_w) = g.salida(hh, w).unwrap();
            let mut e = Buf64::ceros(tam_c16(cin, hh, w));
            nchw_a_c16(filas, cin, hh, w, e.como_mut()).unwrap();
            let mut s = Buf64::ceros(tam_c16(cin, o_h, o_w));
            capa.ejecutar(hh, w, e.como_ref(), s.como_mut(), None).unwrap();
            let mut y = vec![0.0; cin * o_h * o_w];
            c16_a_nchw(s.como_ref(), cin, o_h, o_w, &mut y).unwrap();
            y
        };
        let entera = corre(g, &x, h);
        let a = r.rango(1, oh - 1);
        for (ini, fin) in [(0, a), (a, oh)] {
            let (r0, r1) = (ini.saturating_sub(1), (fin + 1).min(h));
            let (pt, pb) = (usize::from(ini == 0), usize::from(fin == oh));
            let mut sub = vec![0.0f32; cin * (r1 - r0) * w];
            for c in 0..cin {
                sub[c * (r1 - r0) * w..(c + 1) * (r1 - r0) * w].copy_from_slice(&x[(c * h + r0) * w..(c * h + r1) * w]);
            }
            let gf = Geom { pt, pb, ..g };
            let y = corre(gf, &sub, r1 - r0);
            for c in 0..cin {
                for fila in ini..fin {
                    let (a_, b_) = (&y[(c * (fin - ini) + (fila - ini)) * ow..][..ow], &entera[(c * oh + fila) * ow..][..ow]);
                    assert!(a_.iter().zip(b_).all(|(p, q)| p.to_bits() == q.to_bits()), "cin={cin} {h}x{w} sw={sw}: franja {ini}..{fin} fila {fila} distinta");
                }
            }
        }
    }
}
