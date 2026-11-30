//! INT8 real (`vpdpbusd`) contra una referencia ENTERA independiente: cuantiza cada píxel con la definición de la rutina
//! (`cuantiza_pixel_ref`), acumula en i64 (exacto), descuantiza y aplica el epílogo en f64. También: caso de escala 1 donde
//! la salida debe ser entera y EXACTA, el respaldo escalar, la ventana con paso entre bloques, trozos de K y el rechazo
//! limpio sin VNNI. Las pruebas que necesitan VNNI se saltan (con aviso) en CPU sin ella.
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
    fn q8(&mut self, n: usize) -> Vec<i8> {
        (0..n).map(|_| (self.rango(0, 254) as i32 - 127) as i8).collect()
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

fn g1x1(cin: usize, cout: usize) -> Geom {
    Geom { cin, cout, kh: 1, kw: 1, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 }
}

/// Salida de referencia NCHW en f64: cuantización por píxel + acumulación entera exacta + epílogo.
#[allow(clippy::too_many_arguments)]
fn ref_entera(g: &Geom, q: &[i8], esc: &[f32], p: &Params, post: Option<(&[f32], &[f32])>, x: &[f32], res: Option<&[f32]>, hw: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; g.cout * hw];
    let mut px = vec![0.0f32; g.cin];
    for pix in 0..hw {
        for c in 0..g.cin {
            px[c] = x[c * hw + pix];
        }
        let (uq, zp, s) = cuantiza_pixel_ref(&px);
        for oc in 0..g.cout {
            let (mut acc, mut sq) = (0i64, 0i64);
            for ci in 0..g.cin {
                acc += uq[ci] as i64 * q[oc * g.cin + ci] as i64;
                sq += q[oc * g.cin + ci] as i64;
            }
            let real = (acc - zp as i64 * sq) as f64 * s as f64 * esc[oc] as f64;
            let sesgo = p.sesgo.as_ref().map_or(0.0, |v| v[oc] as f64);
            let e = p.escala.as_ref().map_or(1.0, |v| v[oc] as f64);
            let d = p.desplazamiento.as_ref().map_or(0.0, |v| v[oc] as f64);
            let mut v = (real + sesgo) * e + d;
            let r = res.map(|r| r[oc * hw + pix] as f64);
            if let (Some(r), true) = (r, p.residual_antes) {
                v += r;
            }
            v = p.activacion.aplicar_f64(v);
            if let (Some(r), false) = (r, p.residual_antes) {
                v += r;
            }
            if let Some((a2, b2)) = post {
                v = v * a2[oc] as f64 + b2[oc] as f64;
            }
            y[oc * hw + pix] = v;
        }
    }
    y
}

fn compara(nombre: &str, rf: &[f64], y_c16: &[f32], c: usize, hw: usize, tol: f64) {
    let mut y = vec![0.0; c * hw];
    c16_a_nchw(y_c16, c, hw, 1, &mut y).unwrap();
    let rms = (rf.iter().map(|v| v * v).sum::<f64>() / rf.len() as f64).sqrt();
    for (i, (a, b)) in rf.iter().zip(&y).enumerate() {
        let d = (a - *b as f64).abs();
        assert!(d <= tol * (a.abs() + rms) + 1e-6, "{nombre}: i={i} ref={a} obtenido={b}");
    }
}

fn caso(r: &mut Rng, cin: usize, cout: usize, h: usize, w: usize) {
    let con_pre = r.rango(0, 1) == 1;
    caso_con(r, cin, cout, h, w, con_pre)
}

fn caso_con(r: &mut Rng, cin: usize, cout: usize, h: usize, w: usize, con_pre: bool) {
    let g = g1x1(cin, cout);
    let hw = h * w;
    let opc = |r: &mut Rng, n: usize| if r.rango(0, 1) == 1 { Some(r.vec(n)) } else { None };
    let p = Params {
        pesos: r.vec(cout * cin),
        sesgo: opc(r, cout),
        escala: opc(r, cout),
        desplazamiento: opc(r, cout),
        activacion: act(r),
        residual_antes: r.rango(0, 1) == 1,
    };
    let q = r.q8(cout * cin);
    let esc: Vec<f32> = (0..cout).map(|_| 0.001 + r.f().abs() * 0.02).collect();
    let mut capa = ConvDensa::nueva(g, Formato::Nchwc16, p.clone()).unwrap();
    let con_post = r.rango(0, 1) == 1;
    let (a2, b2) = (r.vec(cout), r.vec(cout));
    if con_post && r.rango(0, 1) == 1 {
        capa = capa.con_posafin(&a2, &b2).unwrap();
    }
    let capa = capa.con_int8(&q, &esc).unwrap();
    let capa = if con_post && !capa.tiene_posafin() { capa.con_posafin(&a2, &b2).unwrap() } else { capa };
    let (pa, pb): (Vec<f32>, Vec<f32>) = (r.vec(cin).iter().map(|v| v * 2.0 + 0.3).collect(), r.vec(cin));
    let capa = if con_pre { capa.con_preafin(&pa, &pb).unwrap() } else { capa };
    assert!(capa.es_int8(), "debería ser int8 ({cin}->{cout})");
    // entrada con escalas muy distintas entre píxeles y canales
    let mut x = r.vec(cin * hw);
    for c in 0..cin {
        let m = 1.0 + (c % 5) as f32 * 3.0;
        for pix in 0..hw {
            x[c * hw + pix] *= m * (1.0 + (pix % 7) as f32 * 0.5);
        }
    }
    let mut ent = vec![0.0; tam_c16(cin, h, w)];
    nchw_a_c16(&x, cin, h, w, &mut ent).unwrap();
    // carriles de relleno con basura: no deben entrar en el rango de ningún píxel
    let (ncb, plano) = (bloques(cin), h * w * BLOQUE);
    for j in cin % BLOQUE..if cin % BLOQUE == 0 { 0 } else { BLOQUE } {
        for px in 0..hw {
            ent[(ncb - 1) * plano + px * BLOQUE + j] = 1.0e6;
        }
    }
    let res = if r.rango(0, 1) == 1 { Some(r.vec(cout * hw)) } else { None };
    let res16 = res.as_ref().map(|v| {
        let mut e = vec![0.0; tam_c16(cout, h, w)];
        nchw_a_c16(v, cout, h, w, &mut e).unwrap();
        e
    });
    let post = if con_post { Some((&a2[..], &b2[..])) } else { None };
    // con afín previo, la referencia cuantiza x' = fma(a, x, b)
    let xr: Vec<f32> = if con_pre { (0..cin * hw).map(|i| pa[i / hw].mul_add(x[i], pb[i / hw])).collect() } else { x.clone() };
    let rf = ref_entera(&g, &q, &esc, &p, post, &xr, res.as_deref(), hw);
    let mut y = vec![f32::NAN; capa.tam_salida(h, w).unwrap()];
    capa.ejecutar(h, w, &ent, &mut y, res16.as_deref()).unwrap();
    let nombre = format!("int8 {cin}->{cout} {h}x{w} {:?} pre={con_pre}", p.activacion);
    // c16_a_nchw con alto hw y ancho 1: mismo orden de píxeles
    compara(&nombre, &rf, &y, cout, hw, 3e-5);
    // determinismo: misma salida bit a bit
    let mut y2 = vec![f32::NAN; y.len()];
    capa.ejecutar(h, w, &ent, &mut y2, res16.as_deref()).unwrap();
    assert_eq!(y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), y2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{nombre}: no determinista");
}

#[test]
fn cuantiza_pixel_definicion() {
    let (q, zp, s) = cuantiza_pixel_ref(&[0.0, 0.0, 0.0]);
    assert_eq!((q, zp), (vec![0, 0, 0], 0));
    assert!(s > 0.0);
    // todo positivo: el 0 queda dentro del rango, zp = 0 y el máximo en 255
    let (q, zp, s) = cuantiza_pixel_ref(&[1.0, 2.0, 0.5]);
    assert_eq!(zp, 0);
    assert_eq!(q[1], 255);
    assert!((s - 2.0 / 255.0).abs() < 1e-9);
    // mixto: el mínimo cae en 0 y el máximo en 255
    let (q, zp, _) = cuantiza_pixel_ref(&[-1.0, 1.0, 0.0]);
    // (el 1/s en f32 puede quedar a media unidad de 127.5: el extremo cae en 254 o 255)
    assert_eq!(q[0], 0);
    assert!(q[1] >= 254);
    assert!(zp == 127 || zp == 128);
    // todo negativo: el máximo (0 implícito) es el cero
    let (q, zp, _) = cuantiza_pixel_ref(&[-3.0, -1.0]);
    assert_eq!((q[0], zp), (0, 255));
}

#[test]
fn diferencial_aleatorio() {
    for isa in isas_disponibles() {
        con_isa(isa, diferencial_aleatorio_en);
    }
}

fn diferencial_aleatorio_en() {
    if !hay_vnni() {
        eprintln!("sin VNNI en esta ISA: prueba omitida");
        return;
    }
    let mut r = Rng(0x1234_5678_9abc_def1);
    for _ in 0..150 {
        let (cin, cout) = (r.rango(16, 130), r.rango(1, 130));
        let (h, w) = (r.rango(1, 3), r.rango(1, 40));
        caso(&mut r, cin, cout, h, w);
    }
}

#[test]
fn diferencial_formas_del_rec() {
    for isa in isas_disponibles() {
        con_isa(isa, diferencial_formas_del_rec_en);
    }
}

fn diferencial_formas_del_rec_en() {
    if !hay_vnni() {
        eprintln!("sin VNNI en esta ISA: prueba omitida");
        return;
    }
    let mut r = Rng(0xfeed_beef_1234_0001);
    // anchas (nb = 4, 3, 2, 1 y todos los MR), con 1 y con 2 filas de píxeles y bordes de segmento (MC = 192)
    for (cin, cout, h, w) in [(16, 32, 1, 25), (32, 64, 1, 57), (64, 128, 1, 193), (128, 240, 1, 100), (240, 240, 1, 61), (240, 480, 1, 200), (480, 120, 1, 77), (480, 480, 1, 130), (120, 504, 1, 33), (504, 120, 1, 90), (360, 120, 1, 23), (60, 120, 1, 5)] {
        caso(&mut r, cin, cout, h, w);
    }
}

#[test]
fn diferencial_trozos_de_k() {
    for isa in isas_disponibles() {
        con_isa(isa, diferencial_trozos_de_k_en);
    }
}

fn diferencial_trozos_de_k_en() {
    if !hay_vnni() {
        eprintln!("sin VNNI en esta ISA: prueba omitida");
        return;
    }
    // nb = 4 y más de 33 bloques de entrada: el K se parte en trozos (parcial f32 + corrección del cero por trozo)
    let mut r = Rng(0x0bad_cafe_0000_0007);
    for (cin, cout, h, w) in [(560, 64, 1, 30), (800, 100, 1, 45), (1000, 48, 1, 19)] {
        caso(&mut r, cin, cout, h, w);
    }
}

#[test]
fn exacta_con_escala_uno() {
    for isa in isas_disponibles() {
        con_isa(isa, exacta_con_escala_uno_en);
    }
}

fn exacta_con_escala_uno_en() {
    if !hay_vnni() {
        eprintln!("sin VNNI en esta ISA: prueba omitida");
        return;
    }
    // Cada píxel lleva un 0 y un 255 (rango exacto 255 -> s = 1, zp = 0, q = x): la salida es la suma entera exacta.
    let mut r = Rng(0x5555_aaaa_1111_2222);
    for (cin, cout, hw) in [(16usize, 16usize, 9usize), (37, 50, 20), (200, 130, 17), (480, 96, 31)] {
        let g = g1x1(cin, cout);
        let p = Params { pesos: vec![0.0; cout * cin], sesgo: None, escala: None, desplazamiento: None, activacion: Activacion::Ninguna, residual_antes: false };
        let q = r.q8(cout * cin);
        let esc = vec![1.0f32; cout];
        let capa = ConvDensa::nueva(g, Formato::Nchwc16, p).unwrap().con_int8(&q, &esc).unwrap();
        assert!(capa.es_int8());
        let mut x = vec![0.0f32; cin * hw];
        for pix in 0..hw {
            for c in 0..cin {
                x[c * hw + pix] = r.rango(0, 255) as f32;
            }
            x[(pix % cin) * hw + pix] = 0.0;
            x[((pix + 1) % cin) * hw + pix] = 255.0;
        }
        let mut ent = vec![0.0; tam_c16(cin, 1, hw)];
        nchw_a_c16(&x, cin, 1, hw, &mut ent).unwrap();
        let mut y = vec![f32::NAN; capa.tam_salida(1, hw).unwrap()];
        capa.ejecutar(1, hw, &ent, &mut y, None).unwrap();
        let mut y_nchw = vec![0.0; cout * hw];
        c16_a_nchw(&y, cout, 1, hw, &mut y_nchw).unwrap();
        for pix in 0..hw {
            for oc in 0..cout {
                let exacto: i64 = (0..cin).map(|ci| x[ci * hw + pix] as i64 * q[oc * cin + ci] as i64).sum();
                assert!(exacto.abs() < (1 << 24));
                assert_eq!(y_nchw[oc * hw + pix], exacto as f32, "{cin}->{cout} px {pix} oc {oc}");
            }
        }
    }
}

#[test]
fn respaldo_escalar_y_sin_vnni() {
    for isa in isas_disponibles() {
        con_isa(isa, respaldo_escalar_y_sin_vnni_en);
    }
}

fn respaldo_escalar_y_sin_vnni_en() {
    let mut r = Rng(0x7777_8888_9999_0000);
    let (cin, cout, h, w) = (48usize, 40usize, 2usize, 13usize);
    let g = g1x1(cin, cout);
    let p = Params { pesos: r.vec(cout * cin), sesgo: Some(r.vec(cout)), escala: None, desplazamiento: None, activacion: Activacion::Relu, residual_antes: false };
    let q = r.q8(cout * cin);
    let esc: Vec<f32> = (0..cout).map(|_| 0.002 + r.f().abs() * 0.01).collect();
    // sin AVX-512 la capa queda intacta (f32 con sus pesos originales)
    let sin = con_isa(Isa::Escalar, || ConvDensa::nueva(g, Formato::Nchwc16, p.clone()).unwrap().con_int8(&q, &esc).unwrap());
    assert!(!sin.es_int8());
    assert_eq!(sin.params().pesos, p.pesos);
    if !hay_vnni() {
        eprintln!("sin AVX512-VNNI: resto de la prueba omitido");
        return;
    }
    let capa = ConvDensa::nueva(g, Formato::Nchwc16, p.clone()).unwrap().con_int8(&q, &esc).unwrap();
    assert!(capa.es_int8());
    let hw = h * w;
    let x = r.vec(cin * hw);
    let mut ent = vec![0.0; tam_c16(cin, h, w)];
    nchw_a_c16(&x, cin, h, w, &mut ent).unwrap();
    let rf = ref_entera(&g, &q, &esc, &p, None, &x, None, hw);
    let mut y_esc = vec![f32::NAN; capa.tam_salida(h, w).unwrap()];
    con_isa(Isa::Escalar, || capa.ejecutar(h, w, &ent, &mut y_esc, None).unwrap());
    compara("escalar", &rf, &y_esc, cout, hw, 3e-5);
    let mut y = vec![f32::NAN; capa.tam_salida(h, w).unwrap()];
    capa.ejecutar(h, w, &ent, &mut y, None).unwrap();
    compara("avx512", &rf, &y, cout, hw, 3e-5);
}

#[test]
fn ventana_con_paso_entre_bloques() {
    for isa in isas_disponibles() {
        con_isa(isa, ventana_con_paso_entre_bloques_en);
    }
}

fn ventana_con_paso_entre_bloques_en() {
    if !hay_vnni() {
        eprintln!("sin VNNI en esta ISA: prueba omitida");
        return;
    }
    let mut r = Rng(0x3333_4444_5555_6666);
    let (cin, cout, h, w) = (70usize, 90usize, 1usize, 29usize);
    let g = g1x1(cin, cout);
    let p = Params { pesos: r.vec(cout * cin), sesgo: Some(r.vec(cout)), escala: None, desplazamiento: None, activacion: Activacion::HardSwish, residual_antes: false };
    let q = r.q8(cout * cin);
    let esc: Vec<f32> = (0..cout).map(|_| 0.002 + r.f().abs() * 0.01).collect();
    let capa = ConvDensa::nueva(g, Formato::Nchwc16, p.clone()).unwrap().con_int8(&q, &esc).unwrap();
    let hw = h * w;
    let x = r.vec(cin * hw);
    let mut compacta = vec![0.0; tam_c16(cin, h, w)];
    nchw_a_c16(&x, cin, h, w, &mut compacta).unwrap();
    let (ncb, nco, plano) = (bloques(cin), bloques(cout), hw * BLOQUE);
    let (ecbs, scbs) = (plano + 3 * BLOQUE, plano + 5 * BLOQUE);
    let mut ent = vec![7.0f32; ncb * ecbs];
    for b in 0..ncb {
        ent[b * ecbs..b * ecbs + plano].copy_from_slice(&compacta[b * plano..(b + 1) * plano]);
    }
    let mut sal = vec![f32::NAN; nco * scbs];
    capa.ejecutar_ventana(h, w, &ent, ecbs, &mut sal, scbs, None).unwrap();
    let mut y = vec![0.0; nco * plano];
    for b in 0..nco {
        y[b * plano..(b + 1) * plano].copy_from_slice(&sal[b * scbs..b * scbs + plano]);
    }
    let rf = ref_entera(&g, &q, &esc, &p, None, &x, None, hw);
    compara("ventana", &rf, &y, cout, hw, 3e-5);
}

#[test]
fn rechaza_formas_inconsistentes() {
    let g = g1x1(32, 16);
    let p = Params { pesos: vec![0.0; 16 * 32], sesgo: None, escala: None, desplazamiento: None, activacion: Activacion::Ninguna, residual_antes: false };
    let capa = ConvDensa::nueva(g, Formato::Nchwc16, p.clone()).unwrap();
    assert!(capa.con_int8(&[0i8; 10], &[1.0; 16]).is_err());
    let capa = ConvDensa::nueva(g, Formato::Nchwc16, p.clone()).unwrap();
    assert!(capa.con_int8(&vec![0i8; 16 * 32], &[1.0; 3]).is_err());
    let capa = ConvDensa::nueva(g, Formato::Nchwc16, p.clone()).unwrap();
    assert!(capa.con_int8(&vec![0i8; 16 * 32], &[f32::NAN; 16]).is_err());
    // una kxk no es apta: queda intacta, sin error
    let gk = Geom { kh: 3, kw: 3, pt: 1, pl: 1, pb: 1, pr: 1, ..g1x1(16, 16) };
    let pk = Params { pesos: vec![0.0; 16 * 16 * 9], ..p };
    let capa = ConvDensa::nueva(gk, Formato::Nchwc16, pk).unwrap().con_int8(&vec![0i8; 16 * 16], &[1.0; 16]).unwrap();
    assert!(!capa.es_int8());
}

#[test]
fn preafin_aleatorio_y_escalar() {
    for isa in isas_disponibles() {
        con_isa(isa, preafin_aleatorio_y_escalar_en);
    }
}

fn preafin_aleatorio_y_escalar_en() {
    if !hay_vnni() {
        eprintln!("sin VNNI en esta ISA: prueba omitida");
        return;
    }
    let mut r = Rng(0xabcd_ef01_2345_6789);
    for (cin, cout, h, w) in [(16, 32, 1, 9), (37, 50, 2, 11), (200, 130, 1, 31), (480, 96, 1, 17), (64, 64, 1, 70)] {
        caso_con(&mut r, cin, cout, h, w, true);
    }
    // respaldo escalar con afín previo
    let (cin, cout, h, w) = (40usize, 24usize, 1usize, 15usize);
    let g = g1x1(cin, cout);
    let p = Params { pesos: r.vec(cout * cin), sesgo: Some(r.vec(cout)), escala: None, desplazamiento: None, activacion: Activacion::Ninguna, residual_antes: false };
    let q = r.q8(cout * cin);
    let esc: Vec<f32> = (0..cout).map(|_| 0.003 + r.f().abs() * 0.01).collect();
    let (pa, pb) = (r.vec(cin), r.vec(cin));
    let capa = ConvDensa::nueva(g, Formato::Nchwc16, p.clone()).unwrap().con_int8(&q, &esc).unwrap().con_preafin(&pa, &pb).unwrap();
    let hw = h * w;
    let x = r.vec(cin * hw);
    let mut ent = vec![0.0; tam_c16(cin, h, w)];
    nchw_a_c16(&x, cin, h, w, &mut ent).unwrap();
    let xr: Vec<f32> = (0..cin * hw).map(|i| pa[i / hw].mul_add(x[i], pb[i / hw])).collect();
    let rf = ref_entera(&g, &q, &esc, &p, None, &xr, None, hw);
    let mut y = vec![f32::NAN; capa.tam_salida(h, w).unwrap()];
    con_isa(Isa::Escalar, || capa.ejecutar(h, w, &ent, &mut y, None).unwrap());
    compara("escalar con preafín", &rf, &y, cout, hw, 3e-5);
    // una capa f32 no admite preafín
    let f32c = ConvDensa::nueva(g, Formato::Nchwc16, p).unwrap();
    assert!(f32c.con_preafin(&pa, &pb).is_err());
}
