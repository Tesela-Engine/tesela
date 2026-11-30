//! Pruebas de las rutinas con ventana de filas, GELU, maxpool, producto y suma por canal.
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
fn erf_f64_valores_conocidos() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_erf_f64_valores_conocidos);
    }
}

fn cuerpo_erf_f64_valores_conocidos() {
    for (x, e) in [
        (0.0, 0.0),
        (0.5, 0.520_499_877_813_046_5),
        (1.0, 0.842_700_792_949_714_9),
        (2.0, 0.995_322_265_018_952_7),
        (3.5, 0.999_999_256_901_627_7),
        (-1.0, -0.842_700_792_949_714_9),
    ] {
        assert!((erf_f64(x) - e).abs() < 1e-12, "erf({x}) = {} esperado {e}", erf_f64(x));
    }
    assert_eq!(erf_f64(7.0), 1.0);
}

#[test]
fn gelu_vectorial_contra_f64() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_gelu_vectorial_contra_f64);
    }
}

fn cuerpo_gelu_vectorial_contra_f64() {
    // 1x1 con pesos identidad: la salida es gelu(entrada); barrido de [-8, 8] en 16 canales.
    let g = Geom { cin: 16, cout: 16, kh: 1, kw: 1, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 };
    let mut pesos = vec![0.0f32; 256];
    for i in 0..16 {
        pesos[i * 16 + i] = 1.0;
    }
    let p = Params { pesos, sesgo: None, escala: None, desplazamiento: None, activacion: Activacion::Gelu, residual_antes: false };
    let capa = ConvDensa::nueva(g, Formato::Nchwc16, p).unwrap();
    let n = 4001;
    let x: Vec<f32> = (0..n * 16).map(|i| -8.0 + 16.0 * (i / 16) as f32 / (n - 1) as f32 + (i % 16) as f32 * 1e-4).collect();
    let mut y = vec![0.0f32; x.len()];
    capa.ejecutar(1, n, &x, &mut y, None).unwrap();
    let mut peor = 0.0f64;
    for (a, b) in x.iter().zip(&y) {
        let r = Activacion::Gelu.aplicar_f64(*a as f64);
        peor = peor.max((r - *b as f64).abs() / (1.0 + a.abs() as f64));
    }
    assert!(peor < 3e-7, "error relativo a (1+|x|): {peor}");
}

fn extrae(buf: &[f32], nb: usize, cap: usize, w: usize, desde: usize, filas: usize) -> Vec<f32> {
    let mut v = Vec::new();
    for b in 0..nb {
        v.extend_from_slice(&buf[(b * cap + desde) * w * 16..(b * cap + desde + filas) * w * 16]);
    }
    v
}

#[test]
fn ventanas_densa_y_depthwise_igual_que_compactas() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_ventanas_densa_y_depthwise_igual_que_compactas);
    }
}

fn cuerpo_ventanas_densa_y_depthwise_igual_que_compactas() {
    let mut r = Rng(0x1234_5678_9abc_def1);
    let mut hechos = 0;
    for caso in 0..160 {
        let dw = caso % 2 == 1;
        let cin = r.rango(1, 40);
        let cout = if dw { cin } else { r.rango(1, 40) };
        let k = [1usize, 3, 5][r.rango(0, 2)];
        let k = if dw && k == 1 { 3 } else { k };
        let s = if k == 1 { 1 } else { r.rango(1, 2) };
        let (pt, pb) = if k == 1 { (0, 0) } else { (r.rango(0, k / 2), r.rango(0, k / 2)) };
        let g = Geom { cin, cout, kh: k, kw: k, sh: s, sw: s, pt, pl: k / 2, pb, pr: k / 2 };
        let h = r.rango(k, 20);
        let w = r.rango(k, 30);
        let Ok((oh, ow)) = g.salida(h, w) else { continue };
        let p = Params {
            pesos: r.vec(cout * if dw { 1 } else { cin } * k * k),
            sesgo: Some(r.vec(cout)),
            escala: None,
            desplazamiento: None,
            activacion: if r.rango(0, 1) == 1 { Activacion::Gelu } else { Activacion::Relu },
            residual_antes: false,
        };
        let (nbi, nbo) = (bloques(cin), bloques(cout));
        let off_i = r.rango(0, 3);
        let cap_i = h + off_i + r.rango(0, 5);
        let off_o = r.rango(0, 3);
        let cap_o = oh + off_o + r.rango(0, 5);
        let ent_buf = r.vec(nbi * cap_i * w * 16);
        let res_buf = r.vec(nbo * cap_o * ow * 16);
        let compact_in = extrae(&ent_buf, nbi, cap_i, w, off_i, h);
        let compact_res = extrae(&res_buf, nbo, cap_o, ow, off_o, oh);
        let mut esp = vec![0.0f32; tam_c16(cout, oh, ow)];
        let mut sal_buf = vec![f32::NAN; nbo * cap_o * ow * 16];
        let (ec, sc) = (cap_i * w * 16, cap_o * ow * 16);
        if dw {
            let c = Depthwise::nueva(g, p).unwrap();
            c.ejecutar(h, w, &compact_in, &mut esp, Some(&compact_res)).unwrap();
            c.ejecutar_ventana(h, w, &ent_buf[off_i * w * 16..], ec, &mut sal_buf[off_o * ow * 16..], sc, Some((&res_buf[off_o * ow * 16..], sc))).unwrap();
        } else {
            let c = ConvDensa::nueva(g, Formato::Nchwc16, p).unwrap();
            c.ejecutar(h, w, &compact_in, &mut esp, Some(&compact_res)).unwrap();
            c.ejecutar_ventana(h, w, &ent_buf[off_i * w * 16..], ec, &mut sal_buf[off_o * ow * 16..], sc, Some((&res_buf[off_o * ow * 16..], sc))).unwrap();
        }
        let obt = extrae(&sal_buf, nbo, cap_o, ow, off_o, oh);
        for b in 0..nbo {
            for px in 0..oh * ow {
                for j in 0..16 {
                    if b * 16 + j < cout {
                        let i = (b * oh * ow + px) * 16 + j;
                        assert_eq!(esp[i].to_bits(), obt[i].to_bits(), "caso {caso} dw={dw} {g:?} {h}x{w}");
                    }
                }
            }
        }
        hechos += 1;
    }
    assert!(hechos > 100);
}

#[test]
fn ventana_nchw_del_tallo() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_ventana_nchw_del_tallo);
    }
}

fn cuerpo_ventana_nchw_del_tallo() {
    let mut r = Rng(77);
    let (h, w, hh) = (11usize, 17usize, 30usize);
    let g = Geom { cin: 3, cout: 16, kh: 3, kw: 3, sh: 2, sw: 2, pt: 0, pl: 1, pb: 0, pr: 1 };
    let p = Params { pesos: r.vec(16 * 27), sesgo: Some(r.vec(16)), escala: None, desplazamiento: None, activacion: Activacion::Relu, residual_antes: false };
    let c = ConvDensa::nueva(g, Formato::Nchw, p).unwrap();
    let img = r.vec(3 * hh * w);
    let mut compacta = Vec::new();
    for ch in 0..3 {
        compacta.extend_from_slice(&img[(ch * hh + 5) * w..(ch * hh + 5 + h) * w]);
    }
    let (oh, ow) = c.forma_salida(h, w).unwrap();
    let mut esp = vec![0.0; tam_c16(16, oh, ow)];
    c.ejecutar(h, w, &compacta, &mut esp, None).unwrap();
    let mut obt = vec![0.0; esp.len()];
    c.ejecutar_ventana(h, w, &img[5 * w..], hh * w, &mut obt, oh * ow * 16, None).unwrap();
    assert_eq!(esp, obt);
}

fn maxpool_ingenuo(x: &[f32], c: usize, h: usize, w: usize, oh: usize) -> Vec<f32> {
    let mut y = vec![0.0; c * oh * w];
    for ch in 0..c {
        for yy in 0..oh {
            for xx in 0..w {
                let mut m = f32::NEG_INFINITY;
                for dy in 0..2 {
                    for dx in 0..2 {
                        if yy + dy < h && xx + dx < w {
                            m = m.max(x[(ch * h + yy + dy) * w + xx + dx]);
                        }
                    }
                }
                y[(ch * oh + yy) * w + xx] = m;
            }
        }
    }
    y
}

#[test]
fn maxpool_contra_ingenuo_y_escalar() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_maxpool_contra_ingenuo_y_escalar);
    }
}

fn cuerpo_maxpool_contra_ingenuo_y_escalar() {
    let mut r = Rng(5150);
    for caso in 0..80 {
        let c = r.rango(1, 40);
        let (h, w) = (r.rango(2, 14), r.rango(1, 25));
        let con_pie = caso % 2 == 0;
        let oh = if con_pie { h } else { h - 1 };
        let nb = bloques(c);
        let x = r.vec(c * h * w);
        let mut x16 = vec![0.0; tam_c16(c, h, w)];
        nchw_a_c16(&x, c, h, w, &mut x16).unwrap();
        let esp = maxpool_ingenuo(&x, c, h, w, oh);
        let (cap_o, off) = (oh + 3, 2usize);
        let mut y = vec![f32::NAN; nb * cap_o * w * 16];
        maxpool2x2(nb, h, w, &x16, h * w * 16, &mut y[off * w * 16..], cap_o * w * 16, con_pie).unwrap();
        let mut ys = vec![f32::NAN; nb * cap_o * w * 16];
        maxpool_escalar(nb, h, w, oh, &x16, h * w * 16, &mut ys[off * w * 16..], cap_o * w * 16);
        let obt = extrae(&y, nb, cap_o, w, off, oh);
        let obt_s = extrae(&ys, nb, cap_o, w, off, oh);
        let mut nchw = vec![0.0; c * oh * w];
        c16_a_nchw(&obt, c, oh, w, &mut nchw).unwrap();
        assert_eq!(nchw, esp, "caso {caso} c={c} {h}x{w} pie={con_pie}");
        assert_eq!(obt, obt_s);
    }
}

#[test]
fn producto_y_suma_por_canal() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_producto_y_suma_por_canal);
    }
}

fn cuerpo_producto_y_suma_por_canal() {
    let mut r = Rng(31337);
    for _ in 0..40 {
        let c = r.rango(1, 50);
        let (f, w) = (r.rango(1, 9), r.rango(1, 40));
        let nb = bloques(c);
        let (cap, off) = (f + 4, 3usize);
        let ent = r.vec(nb * cap * w * 16);
        let gate = r.vec(nb * 16);
        let mut sal = vec![0.0; nb * f * w * 16];
        mul_canal(nb, f, w, &ent[off * w * 16..], cap * w * 16, &mut sal, f * w * 16, &gate).unwrap();
        for b in 0..nb {
            for p in 0..f * w {
                for j in 0..16 {
                    let e = ent[b * cap * w * 16 + off * w * 16 + p * 16 + j] * gate[b * 16 + j];
                    assert_eq!(sal[(b * f * w + p) * 16 + j], e);
                }
            }
        }
        let mut acc = vec![1.0f64; nb * 16];
        sumar_canal(nb, f, w, &ent[off * w * 16..], cap * w * 16, &mut acc).unwrap();
        for b in 0..nb {
            for j in 0..16 {
                let mut e = 1.0f64;
                for p in 0..f * w {
                    e += ent[b * cap * w * 16 + off * w * 16 + p * 16 + j] as f64;
                }
                assert!((acc[b * 16 + j] - e).abs() < 1e-4 * (1.0 + e.abs()), "suma {} vs {}", acc[b * 16 + j], e);
            }
        }
    }
}

#[test]
fn ventana_rechaza_longitudes_malas() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_ventana_rechaza_longitudes_malas);
    }
}

fn cuerpo_ventana_rechaza_longitudes_malas() {
    let g = Geom { cin: 16, cout: 16, kh: 1, kw: 1, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 };
    let p = Params { pesos: vec![0.0; 256], sesgo: None, escala: None, desplazamiento: None, activacion: Activacion::Ninguna, residual_antes: false };
    let c = ConvDensa::nueva(g, Formato::Nchwc16, p).unwrap();
    let x = vec![0.0; 10 * 16];
    let mut y = vec![0.0; 10 * 16];
    assert!(c.ejecutar_ventana(2, 5, &x, 10 * 16 - 1, &mut y, 10 * 16, None).is_err());
    assert!(c.ejecutar_ventana(2, 5, &x[..159], 160, &mut y, 160, None).is_err());
    assert!(maxpool2x2(1, 1, 5, &x, 80, &mut y, 80, false).is_err());
}
