//! Densa bf16 (`vdpbf16ps`) contra la referencia en f64 con entradas y pesos redondeados a bf16: el mismo redondeo de los
//! operandos y otro orden de suma, así que debe dar casi exacto (solo difiere el orden de la acumulación en f32).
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

fn act(r: &mut Rng) -> Activacion {
    match r.rango(0, 3) {
        0 => Activacion::Ninguna,
        1 => Activacion::Relu,
        2 => Activacion::Swish,
        _ => Activacion::HardSwish,
    }
}

fn compara(nombre: &str, rf: &[f32], y_c16: &[f32], c: usize, oh: usize, ow: usize, tol: f64) {
    let mut y = vec![0.0; c * oh * ow];
    c16_a_nchw(y_c16, c, oh, ow, &mut y).unwrap();
    let rms = (rf.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / rf.len() as f64).sqrt();
    for (i, (a, b)) in rf.iter().zip(&y).enumerate() {
        let d = (*a as f64 - *b as f64).abs();
        assert!(d <= tol * (a.abs() as f64 + rms) + 1e-7, "{nombre}: i={i} ref={a} obtenido={b}");
    }
}

fn caso(r: &mut Rng, g: Geom, h: usize, w: usize) {
    let opc = |r: &mut Rng, n: usize| if r.rango(0, 1) == 1 { Some(r.vec(n)) } else { None };
    let p = Params {
        pesos: r.vec(g.cout * g.cin * g.kh * g.kw),
        sesgo: opc(r, g.cout),
        escala: opc(r, g.cout),
        desplazamiento: opc(r, g.cout),
        activacion: act(r),
        residual_antes: r.rango(0, 1) == 1,
    };
    let capa = ConvDensa::nueva(g, Formato::Nchwc16, p.clone()).unwrap().con_bf16().unwrap();
    assert_eq!(capa.es_bf16(), g.cin >= 16);
    let (oh, ow) = capa.forma_salida(h, w).unwrap();
    // operandos redondeados a bf16 (si la capa no es bf16, quedan tal cual)
    let mut x = r.vec(g.cin * h * w);
    let mut pr = p.clone();
    if capa.es_bf16() {
        redondea_bf16(&mut x);
        redondea_bf16(&mut pr.pesos);
    }
    let mut ent = vec![0.0; tam_c16(g.cin, h, w)];
    nchw_a_c16(&x, g.cin, h, w, &mut ent).unwrap();
    let res = if r.rango(0, 1) == 1 { Some(r.vec(g.cout * oh * ow)) } else { None };
    let res16 = res.as_ref().map(|v| {
        let mut e = vec![0.0; tam_c16(g.cout, oh, ow)];
        nchw_a_c16(v, g.cout, oh, ow, &mut e).unwrap();
        e
    });
    let rf = referencia::conv_nchw(&g, 1, &pr, h, w, &x, res.as_deref()).unwrap();
    let mut y = vec![f32::NAN; capa.tam_salida(h, w).unwrap()];
    capa.ejecutar(h, w, &ent, &mut y, res16.as_deref()).unwrap();
    compara(&format!("bf16 {g:?} {h}x{w} {:?}", p.activacion), &rf, &y, g.cout, oh, ow, 2e-5);
    // respaldo escalar (redondea la entrada por su cuenta)
    let mut ent_sin = vec![0.0; tam_c16(g.cin, h, w)];
    let mut x0 = x.clone();
    // x ya está redondeado: redondearlo otra vez no cambia nada
    nchw_a_c16(&x0, g.cin, h, w, &mut ent_sin).unwrap();
    x0.clear();
    let mut y2 = vec![0.0; y.len()];
    capa.ejecutar_escalar(h, w, &ent_sin, &mut y2, res16.as_deref()).unwrap();
    compara("bf16 escalar", &rf, &y2, g.cout, oh, ow, 1e-6);
    // determinismo
    let mut y3 = vec![7.0; y.len()];
    capa.ejecutar(h, w, &ent, &mut y3, res16.as_deref()).unwrap();
    assert_eq!(y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), y3.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

#[test]
fn bf16_1x1_aleatoria() {
    if !rutinas::hay_bf16() {
        return; // bf16 solo existe con AVX-512 BF16 y sin `TESELA_ISA` más bajo
    }
    let mut r = Rng(0xBF16);
    for _ in 0..150 {
        let g = Geom { cin: r.rango(1, 130), cout: r.rango(1, 130), kh: 1, kw: 1, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 };
        let (h, w) = (r.rango(1, 12), r.rango(1, 40));
        caso(&mut r, g, h, w);
    }
}

#[test]
fn bf16_1x1_anchas_y_largas() {
    if !rutinas::hay_bf16() {
        return; // bf16 solo existe con AVX-512 BF16 y sin `TESELA_ISA` más bajo
    }
    let mut r = Rng(0xB0B);
    for &(cin, cout) in &[(960usize, 60usize), (480, 120), (64, 256), (256, 1024), (1024, 512), (16, 16), (17, 33)] {
        let g = Geom { cin, cout, kh: 1, kw: 1, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 };
        caso(&mut r, g, 3, 37);
    }
}

#[test]
fn bf16_kxk_aleatoria() {
    if !rutinas::hay_bf16() {
        return; // bf16 solo existe con AVX-512 BF16 y sin `TESELA_ISA` más bajo
    }
    let mut r = Rng(0xD3);
    for _ in 0..120 {
        let (kh, kw) = [(3, 3), (1, 3), (3, 1), (5, 5), (2, 2)][r.rango(0, 4)];
        let (sh, sw) = (r.rango(1, 2), r.rango(1, 2));
        let (pt, pl) = (r.rango(0, kh / 2), r.rango(0, kw / 2));
        let g = Geom { cin: r.rango(16, 70), cout: r.rango(1, 70), kh, kw, sh, sw, pt, pl, pb: r.rango(0, kh / 2), pr: r.rango(0, kw / 2) };
        let (h, w) = (r.rango(kh, 12), r.rango(kw, 30));
        if g.salida(h, w).is_ok() {
            caso(&mut r, g, h, w);
        }
    }
}

#[test]
fn bf16_ventana_con_paso_entre_bloques() {
    if !rutinas::hay_bf16() {
        return; // bf16 solo existe con AVX-512 BF16 y sin `TESELA_ISA` más bajo
    }
    let mut r = Rng(0xAB);
    let g = Geom { cin: 48, cout: 40, kh: 1, kw: 1, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 };
    let (h, w) = (5, 21);
    let p = Params { pesos: r.vec(40 * 48), sesgo: Some(r.vec(40)), escala: None, desplazamiento: None, activacion: Activacion::Relu, residual_antes: false };
    let capa = ConvDensa::nueva(g, Formato::Nchwc16, p).unwrap().con_bf16().unwrap();
    let x = r.vec(48 * h * w);
    let mut ent = vec![0.0; tam_c16(48, h, w)];
    nchw_a_c16(&x, 48, h, w, &mut ent).unwrap();
    let plano = h * w * 16;
    let cbs = plano + 64;
    let mut ancho = vec![9.0f32; 2 * cbs + plano];
    for b in 0..3 {
        ancho[b * cbs..b * cbs + plano].copy_from_slice(&ent[b * plano..(b + 1) * plano]);
    }
    let mut y0 = vec![0.0; capa.tam_salida(h, w).unwrap()];
    capa.ejecutar(h, w, &ent, &mut y0, None).unwrap();
    let mut y1 = vec![0.0; 2 * cbs + plano];
    capa.ejecutar_ventana(h, w, &ancho, cbs, &mut y1, cbs, None).unwrap();
    for b in 0..3 {
        assert_eq!(&y0[b * plano..(b + 1) * plano], &y1[b * cbs..b * cbs + plano][..plano].to_vec()[..]);
    }
}

#[test]
fn redondeo_bf16_al_par() {
    assert_eq!(a_bf16(1.0), 0x3f80);
    assert_eq!(a_bf16(1.0 + 1.0 / 256.0), 0x3f80); // empate exacto: al par (mantisa par)
    assert_eq!(a_bf16(1.0 + 3.0 / 256.0), 0x3f82); // empate exacto: al par hacia arriba
    assert_eq!(de_bf16(a_bf16(-2.5)), -2.5);
    assert_eq!(a_bf16(f32::from_bits(1)), 0);
}

/// con entrada grande y varios hilos, la conversión a bf16 se reparte dentro de la llamada
/// (fase 1, barrera, fase 2:). Sin la barrera, una tarea de la fase 2 lee planos a medio convertir. Cada ronda trae
/// una entrada NUEVA y la repartida va primero: el búfer del hilo aún tiene la entrada de la ronda anterior, así que leer
/// antes de tiempo da otro resultado, no el mismo por casualidad.
#[test]
fn bf16_repartida_lee_la_entrada_ya_convertida() {
    if !rutinas::hay_bf16() {
        return;
    }
    let mut r = Rng(0x0B15);
    let g = Geom { cin: 64, cout: 32, kh: 3, kw: 3, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 };
    let p = Params { pesos: r.vec(g.cout * g.cin * 9), sesgo: None, escala: None, desplazamiento: None, activacion: Activacion::Ninguna, residual_antes: false };
    let capa = ConvDensa::nueva(g, Formato::Nchwc16, p).unwrap().con_bf16().unwrap();
    let (h, w) = (64, 96);
    for ronda in 0..24 {
        let x = r.vec(g.cin * h * w);
        let mut ent = vec![0.0; tam_c16(g.cin, h, w)];
        nchw_a_c16(&x, g.cin, h, w, &mut ent).unwrap();
        let mut par = vec![f32::NAN; capa.tam_salida(h, w).unwrap()];
        capa.ejecutar_par_con(h, w, &ent, &mut par, None, 8, None).unwrap();
        let mut uno = vec![f32::NAN; par.len()];
        capa.ejecutar(h, w, &ent, &mut uno, None).unwrap();
        for (i, (a, b)) in uno.iter().zip(&par).enumerate() {
            assert!((a - b).abs() <= 1e-4 * (1.0 + a.abs()), "ronda {ronda}: i={i} un hilo {a}, repartida {b}");
        }
    }
}

/// Conv dilatada en bf16 (serie y en paralelo) contra la referencia con dilatación y operandos redondeados.
#[test]
fn bf16_dilatada_aleatoria() {
    if !rutinas::hay_bf16() {
        return; // bf16 solo existe con AVX-512 BF16 y sin `TESELA_ISA` más bajo
    }
    let mut r = Rng(0xD11A7);
    for _ in 0..80 {
        let (kh, kw) = [(3, 3), (1, 3), (3, 1), (3, 3)][r.rango(0, 3)];
        let (dh, dw) = (r.rango(1, 4), r.rango(1, 4));
        let (sh, sw) = (r.rango(1, 2), r.rango(1, 2));
        let (pt, pl) = (r.rango(0, dh * (kh - 1) / 2 + 1), r.rango(0, dw * (kw - 1) / 2 + 1));
        let g = Geom { cin: r.rango(16, 70), cout: r.rango(1, 70), kh, kw, sh, sw, pt, pl, pb: pt, pr: pl };
        let (h, w) = (r.rango(1, 14), r.rango(1, 30));
        let p = Params {
            pesos: r.vec(g.cout * g.cin * g.kh * g.kw),
            sesgo: Some(r.vec(g.cout)),
            escala: None,
            desplazamiento: None,
            activacion: act(&mut r),
            residual_antes: false,
        };
        let Ok(capa) = ConvDensa::nueva(g, Formato::Nchwc16, p.clone()).and_then(|c| c.con_dilatacion(dh, dw)) else { continue };
        let Ok((oh, ow)) = capa.forma_salida(h, w) else { continue };
        if oh == 0 || ow == 0 {
            continue;
        }
        let capa = capa.con_bf16().unwrap();
        assert!(capa.es_bf16());
        let mut x = r.vec(g.cin * h * w);
        let mut pr = p.clone();
        redondea_bf16(&mut x);
        redondea_bf16(&mut pr.pesos);
        let mut ent = vec![0.0; tam_c16(g.cin, h, w)];
        nchw_a_c16(&x, g.cin, h, w, &mut ent).unwrap();
        let rf = referencia::conv_nchw_dil(&g, 1, &pr, h, w, &x, None, (dh, dw)).unwrap();
        let nombre = format!("bf16 dil ({dh},{dw}) {g:?} {h}x{w}");
        let mut y = vec![f32::NAN; capa.tam_salida(h, w).unwrap()];
        capa.ejecutar(h, w, &ent, &mut y, None).unwrap();
        compara(&nombre, &rf, &y, g.cout, oh, ow, 2e-5);
        let mut yp = vec![f32::NAN; y.len()];
        capa.ejecutar_par(h, w, &ent, &mut yp, None, 4).unwrap();
        assert_eq!(y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), yp.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{nombre}: serie != paralelo");
        let mut ye = vec![0.0; y.len()];
        capa.ejecutar_escalar(h, w, &ent, &mut ye, None).unwrap();
        compara("bf16 dil escalar", &rf, &ye, g.cout, oh, ow, 1e-6);
    }
}
