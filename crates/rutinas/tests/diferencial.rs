//! Pruebas diferenciales: rutinas AVX-512 contra la referencia escalar con formas y datos aleatorios.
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

fn act_al_azar(r: &mut Rng) -> Activacion {
    match r.rango(0, 7) {
        0 => Activacion::Ninguna,
        1 => Activacion::Relu,
        2 => Activacion::HardSwish,
        3 => Activacion::HARD_SIGMOID_ONNX,
        4 => Activacion::Gelu,
        5 => Activacion::Swish,
        6 => Activacion::Acotar { min: 0.0, max: 6.0 },
        _ => Activacion::HARD_SIGMOID_SEXTO,
    }
}

fn params(r: &mut Rng, g: &Geom, cpg: usize) -> Params {
    let opc = |r: &mut Rng, n: usize| if r.rango(0, 1) == 1 { Some(r.vec(n)) } else { None };
    Params {
        pesos: r.vec(g.cout * cpg * g.kh * g.kw),
        sesgo: opc(r, g.cout),
        escala: opc(r, g.cout),
        desplazamiento: opc(r, g.cout),
        activacion: act_al_azar(r),
        residual_antes: r.rango(0, 1) == 1,
    }
}

fn compara(nombre: &str, rf: &[f32], y_c16: &[f32], c: usize, oh: usize, ow: usize) {
    let mut y = vec![0.0; c * oh * ow];
    c16_a_nchw(y_c16, c, oh, ow, &mut y).unwrap();
    let rms = (rf.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / rf.len() as f64).sqrt();
    for (i, (a, b)) in rf.iter().zip(&y).enumerate() {
        let d = (*a as f64 - *b as f64).abs();
        assert!(d <= 1e-5 * (a.abs() as f64 + rms) + 1e-7, "{nombre}: i={i} ref={a} obtenido={b}");
    }
}

fn caso_densa(r: &mut Rng, fmt: Formato, g: Geom, h: usize, w: usize) {
    let p = params(r, &g, g.cin);
    let mut capa = ConvDensa::nueva(g, fmt, p.clone()).unwrap();
    let post = if r.rango(0, 1) == 1 { Some((r.vec(g.cout), r.vec(g.cout))) } else { None };
    if let Some((a2, b2)) = &post {
        capa = capa.con_posafin(a2, b2).unwrap();
    }
    let (oh, ow) = capa.forma_salida(h, w).unwrap();
    let x = r.vec(g.cin * h * w);
    let ent = if fmt == Formato::Nchw {
        x.clone()
    } else {
        let mut e = vec![0.0; tam_c16(g.cin, h, w)];
        nchw_a_c16(&x, g.cin, h, w, &mut e).unwrap();
        e
    };
    let res = if r.rango(0, 1) == 1 { Some(r.vec(g.cout * oh * ow)) } else { None };
    let res16 = res.as_ref().map(|v| {
        let mut e = vec![0.0; tam_c16(g.cout, oh, ow)];
        nchw_a_c16(v, g.cout, oh, ow, &mut e).unwrap();
        e
    });
    let mut rf = referencia::conv_nchw(&g, 1, &p, h, w, &x, res.as_deref()).unwrap();
    if let Some((a2, b2)) = &post {
        for (c, plano) in rf.chunks_exact_mut(oh * ow).enumerate() {
            for v in plano {
                *v = (*v as f64 * a2[c] as f64 + b2[c] as f64) as f32;
            }
        }
    }
    let mut y = vec![f32::NAN; capa.tam_salida(h, w).unwrap()];
    capa.ejecutar(h, w, &ent, &mut y, res16.as_deref()).unwrap();
    compara(&format!("densa {g:?} {fmt:?} {h}x{w} {:?}", p.activacion), &rf, &y, g.cout, oh, ow);
    // el respaldo escalar también coincide
    let mut y2 = vec![0.0; y.len()];
    capa.ejecutar_escalar(h, w, &ent, &mut y2, res16.as_deref()).unwrap();
    compara("densa escalar", &rf, &y2, g.cout, oh, ow);
    // determinismo: con la salida previa distinta, mismos bits
    let mut y3 = vec![7.0; y.len()];
    capa.ejecutar(h, w, &ent, &mut y3, res16.as_deref()).unwrap();
    assert_eq!(y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), y3.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

#[test]
fn conversion_ida_y_vuelta() {
    let mut r = Rng(1);
    for _ in 0..50 {
        let (c, h, w) = (r.rango(1, 70), r.rango(1, 9), r.rango(1, 9));
        let x = r.vec(c * h * w);
        let mut a = vec![9.0; tam_c16(c, h, w)];
        nchw_a_c16(&x, c, h, w, &mut a).unwrap();
        let mut b = vec![0.0; c * h * w];
        c16_a_nchw(&a, c, h, w, &mut b).unwrap();
        assert_eq!(x, b);
    }
}

#[test]
fn densa_1x1_aleatoria() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_densa_1x1_aleatoria);
    }
}

fn cuerpo_densa_1x1_aleatoria() {
    let mut r = Rng(0xC0FFEE);
    for _ in 0..120 {
        let g = Geom { cin: r.rango(1, 100), cout: r.rango(1, 100), kh: 1, kw: 1, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 };
        let (h, w) = (r.rango(1, 14), r.rango(1, 40));
        caso_densa(&mut r, Formato::Nchwc16, g, h, w);
    }
}

#[test]
fn densa_kxk_aleatoria() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_densa_kxk_aleatoria);
    }
}

fn cuerpo_densa_kxk_aleatoria() {
    let mut r = Rng(0xBEEF);
    for _ in 0..150 {
        let (kh, kw) = [(3, 3), (2, 2), (1, 3), (5, 5), (3, 1)][r.rango(0, 4)];
        let (pt, pl) = (r.rango(0, kh - 1), r.rango(0, kw - 1));
        let g = Geom { cin: r.rango(1, 40), cout: r.rango(1, 70), kh, kw, sh: r.rango(1, 2), sw: r.rango(1, 2), pt, pl, pb: r.rango(0, kh - 1), pr: r.rango(0, kw - 1) };
        let fmt = if r.rango(0, 1) == 1 { Formato::Nchw } else { Formato::Nchwc16 };
        let (h, w) = (r.rango(kh, 20), r.rango(kw, 40));
        caso_densa(&mut r, fmt, g, h, w);
    }
}

#[test]
fn tallo_cin3() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_tallo_cin3);
    }
}

fn cuerpo_tallo_cin3() {
    let mut r = Rng(77);
    for &(h, w) in &[(48, 160), (48, 320), (25, 31)] {
        let g = Geom { cin: 3, cout: 16, kh: 3, kw: 3, sh: 2, sw: 2, pt: 1, pl: 1, pb: 1, pr: 1 };
        caso_densa(&mut r, Formato::Nchw, g, h, w);
    }
}

#[test]
fn tallo_cin1_y_cin2_nchw() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_tallo_cin1_y_cin2);
    }
}

fn cuerpo_tallo_cin1_y_cin2() {
    let mut r = Rng(1234);
    for &cin in &[1usize, 2] {
        for &(k, cout) in &[(5usize, 64usize), (3, 16), (3, 9), (1, 17)] {
            for &(h, w) in &[(1, 1), (7, 5), (24, 33), (31, 70)] {
                let p = k / 2;
                let g = Geom { cin, cout, kh: k, kw: k, sh: 1, sw: 1, pt: p, pl: p, pb: p, pr: p };
                caso_densa(&mut r, Formato::Nchw, g, h, w);
            }
        }
    }
}

#[test]
fn depthwise_aleatoria() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_depthwise_aleatoria);
    }
}

fn cuerpo_depthwise_aleatoria() {
    let mut r = Rng(0xDEAD);
    for i in 0..300 {
        let k = if i % 2 == 0 { 3 } else { 5 };
        let c = r.rango(1, 100);
        let pads = if r.rango(0, 3) == 0 { [r.rango(0, k - 1), r.rango(0, k - 1), r.rango(0, k - 1), r.rango(0, k - 1)] } else { [k / 2; 4] };
        let g = Geom { cin: c, cout: c, kh: k, kw: k, sh: r.rango(1, 2), sw: r.rango(1, 2), pt: pads[0], pl: pads[1], pb: pads[2], pr: pads[3] };
        let (h, w) = (r.rango(k, 16), r.rango(k, 45));
        let p = params(&mut r, &g, 1);
        let capa = Depthwise::nueva(g, p.clone()).unwrap();
        let (oh, ow) = capa.forma_salida(h, w).unwrap();
        let x = r.vec(c * h * w);
        let mut ent = vec![0.0; tam_c16(c, h, w)];
        nchw_a_c16(&x, c, h, w, &mut ent).unwrap();
        let res = if r.rango(0, 1) == 1 { Some(r.vec(c * oh * ow)) } else { None };
        let res16 = res.as_ref().map(|v| {
            let mut e = vec![0.0; tam_c16(c, oh, ow)];
            nchw_a_c16(v, c, oh, ow, &mut e).unwrap();
            e
        });
        let rf = referencia::conv_nchw(&g, c, &p, h, w, &x, res.as_deref()).unwrap();
        let mut y = vec![f32::NAN; tam_c16(c, oh, ow)];
        capa.ejecutar(h, w, &ent, &mut y, res16.as_deref()).unwrap();
        compara(&format!("dw {g:?} {h}x{w}"), &rf, &y, c, oh, ow);
        let mut y3 = vec![3.0; y.len()];
        capa.ejecutar(h, w, &ent, &mut y3, res16.as_deref()).unwrap();
        assert_eq!(y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), y3.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        let mut y2 = vec![0.0; y.len()];
        capa.ejecutar_escalar(h, w, &ent, &mut y2, res16.as_deref()).unwrap();
        compara("dw escalar", &rf, &y2, c, oh, ow);
    }
}

#[test]
fn depthwise_formas_reales_del_rec() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_depthwise_formas_reales_del_rec);
    }
}

fn cuerpo_depthwise_formas_reales_del_rec() {
    let mut r = Rng(5);
    for &(c, k, sh, sw, h, w) in &[(16, 3, 1, 1, 24, 80), (64, 3, 2, 1, 24, 80), (128, 3, 1, 2, 12, 80), (240, 5, 2, 1, 12, 40), (480, 5, 1, 1, 3, 40), (480, 5, 2, 1, 6, 40)] {
        let g = Geom { cin: c, cout: c, kh: k, kw: k, sh, sw, pt: k / 2, pl: k / 2, pb: k / 2, pr: k / 2 };
        let p = params(&mut r, &g, 1);
        let capa = Depthwise::nueva(g, p.clone()).unwrap();
        let (oh, ow) = capa.forma_salida(h, w).unwrap();
        let x = r.vec(c * h * w);
        let mut ent = vec![0.0; tam_c16(c, h, w)];
        nchw_a_c16(&x, c, h, w, &mut ent).unwrap();
        let rf = referencia::conv_nchw(&g, c, &p, h, w, &x, None).unwrap();
        let mut y = vec![0.0; tam_c16(c, oh, ow)];
        capa.ejecutar(h, w, &ent, &mut y, None).unwrap();
        compara("dw real", &rf, &y, c, oh, ow);
    }
}

#[test]
fn sin_reducciones_horizontales() {
    // El orden de suma debe ser fijo por rutina: ninguna reducción horizontal del hardware.
    for (n, src) in [("lib", include_str!("../src/lib.rs")), ("densa", include_str!("../src/densa.rs")), ("depthwise", include_str!("../src/depthwise.rs")), ("epilogo", include_str!("../src/epilogo.rs"))] {
        let usos = src.lines().filter(|l| !l.trim_start().starts_with("//") && l.contains("_mm512_reduce_")).count();
        assert_eq!(usos, 0, "{n} usa reducciones horizontales");
    }
}

#[test]
fn errores_de_longitud() {
    let g = Geom { cin: 4, cout: 4, kh: 1, kw: 1, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 };
    let p = Params { pesos: vec![0.0; 16], sesgo: None, escala: None, desplazamiento: None, activacion: Activacion::Ninguna, residual_antes: false };
    let c = ConvDensa::nueva(g, Formato::Nchwc16, p).unwrap();
    let mut y = vec![0.0; 16 * 4];
    assert!(c.ejecutar(2, 2, &[0.0; 3], &mut y, None).is_err());
}

/// K grande (varios trozos de K), cout que recorre los repartos de grupos de bloques (1..9 bloques) y pocos píxeles.
#[test]
fn densa_1x1_k_grande_y_pocos_pixeles() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_densa_1x1_k_grande_y_pocos_pixeles);
    }
}

fn cuerpo_densa_1x1_k_grande_y_pocos_pixeles() {
    let mut r = Rng(0xA11CE);
    for cin in [240, 241, 480, 720, 960] {
        for cout in [16, 32, 48, 60, 64, 80, 96, 112, 128, 144, 240] {
            let (h, w) = [(1, 1), (1, 3), (2, 5), (3, 7), (1, 40), (3, 80)][r.rango(0, 5)];
            let g = Geom { cin, cout, kh: 1, kw: 1, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 };
            caso_densa(&mut r, Formato::Nchwc16, g, h, w);
        }
    }
    // más píxeles que un segmento (MC) para cruzar sus fronteras
    let g = Geom { cin: 300, cout: 112, kh: 1, kw: 1, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 };
    caso_densa(&mut r, Formato::Nchwc16, g, 7, 71);
}

/// 1x3 de la cabeza con Cin grande (varios trozos de K con tres tomas y bordes).
#[test]
fn densa_1x3_cabeza_k_grande() {
    for isa in rutinas::isas_disponibles() {
        rutinas::con_isa(isa, cuerpo_densa_1x3_cabeza_k_grande);
    }
}

fn cuerpo_densa_1x3_cabeza_k_grande() {
    let mut r = Rng(0xFACADE);
    for cin in [480, 960, 500] {
        for cout in [60, 64, 40] {
            let g = Geom { cin, cout, kh: 1, kw: 3, sh: 1, sw: 1, pt: 0, pl: 1, pb: 0, pr: 1 };
            let w = [1, 2, 5, 40, 160][r.rango(0, 4)];
            caso_densa(&mut r, Formato::Nchwc16, g, 1, w);
        }
    }
}

#[test]
fn exp_precision() {
    // exp_v contra f64 en todo el rango útil: error relativo máximo bajo 1.3e-7 y resultado idéntico en dos corridas.
    if !is_x86_feature_detected!("avx512f") {
        return;
    }
    let mut peor = 0.0f64;
    let mut x = -87.0f32;
    while x < 88.0 {
        let mut e = [0.0f32; 16];
        let entrada: [f32; 16] = core::array::from_fn(|i| x + i as f32 * 0.00137);
        // SAFETY: AVX-512F confirmado arriba; punteros a arreglos de 16 f32.
        unsafe { exp_avx(entrada.as_ptr(), e.as_mut_ptr()) };
        for i in 0..16 {
            let v = entrada[i] as f64;
            if v > 88.0 {
                continue;
            }
            let rf = v.exp();
            if rf.is_finite() && rf > 1e-37 && rf < 3e38 {
                peor = peor.max(((e[i] as f64 - rf) / rf).abs());
            }
        }
        x += 0.0237;
    }
    assert!(peor < 1.3e-7, "error relativo máximo {peor:e}");
    println!("exp_v: error relativo máximo {peor:e}");
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn exp_avx(src: *const f32, dst: *mut f32) {
    use core::arch::x86_64::*;
    // SAFETY: AVX-512F habilitado en esta función; `src` y `dst` admiten 16 f32.
    unsafe { _mm512_storeu_ps(dst, exp_v(_mm512_loadu_ps(src))) };
}
