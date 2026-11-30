//! `Depthwise` (ruta general, `dw3`, AVX2, `ejecutar_par`, `ejecutar_ventana`), `Conv3C16::ejecutar_filas`
//! y `ConvReplica3::sumar_filas` con entrada, salida, residual y ramas en búferes con página de guarda (ambos lados), en
//! geometrías de borde (1, carril±1, w < 16, h = 1, rellenos mayores que el núcleo, pasos 1-3, ventanas `y0..y1` en los
//! bordes y ajustadas al mínimo que admite el chequeo) y en cada ISA, contra la referencia del módulo. Los huecos entre
//! bloques de las ventanas llevan NaN (si el núcleo los lee, el resultado deja de coincidir) y en la salida un centinela
//! que no debe cambiar. Además, las geometrías que desbordan o salen de la ventana deben dar `Err`.
mod guarda;
use guarda::*;
use rutinas::*;

/// Centinela de los huecos de la salida (un NaN con carga útil: ningún cálculo lo produce).
const CENTINELA: u32 = 0x7fc0_dead;

fn sent() -> f32 {
    f32::from_bits(CENTINELA)
}

/// `nb` planos de `plano` floats de `v` (compacto) con paso `cbs`; el hueco entre planos lleva `relleno`.
fn a_ventana(v: &[f32], nb: usize, plano: usize, cbs: usize, relleno: f32) -> Vec<f32> {
    let mut r = vec![relleno; (nb - 1) * cbs + plano];
    for b in 0..nb {
        r[b * cbs..b * cbs + plano].copy_from_slice(&v[b * plano..(b + 1) * plano]);
    }
    r
}

/// Inversa de `a_ventana`, comprobando que el hueco conserva el centinela.
fn de_ventana(v: &[f32], nb: usize, plano: usize, cbs: usize, que: &str) -> Vec<f32> {
    let mut r = vec![0.0; nb * plano];
    for b in 0..nb {
        r[b * plano..(b + 1) * plano].copy_from_slice(&v[b * cbs..b * cbs + plano]);
        if b + 1 < nb {
            assert!(v[b * cbs + plano..(b + 1) * cbs].iter().all(|x| x.to_bits() == CENTINELA), "{que}: escribió en el hueco tras el bloque {b}");
        }
    }
    r
}

/// Compara solo los canales válidos de dos tensores NCHWc16.
fn compara_c16(x: &[f32], r: &[f32], c: usize, h: usize, w: usize, tol: f32, que: &str) {
    let (mut a, mut b) = (vec![0.0; c * h * w], vec![0.0; c * h * w]);
    c16_a_nchw(x, c, h, w, &mut a).unwrap();
    c16_a_nchw(r, c, h, w, &mut b).unwrap();
    cerca(&a, &b, tol, que);
}

fn activacion(i: usize) -> Activacion {
    [
        Activacion::Ninguna,
        Activacion::Relu,
        Activacion::HardSwish,
        Activacion::HardSigmoid { alfa: 0.2, beta: 0.5 },
        Activacion::Acotar { min: -0.1, max: 0.3 },
    ][i % 5]
}

fn params(cout: usize, cpg: usize, kh: usize, kw: usize, act: Activacion, antes: bool, s: u64) -> Params {
    Params {
        pesos: datos(cout * cpg * kh * kw, s),
        sesgo: Some(datos(cout, s + 1)),
        escala: Some(datos(cout, s + 2).iter().map(|v| 1.0 + v).collect()),
        desplazamiento: Some(datos(cout, s + 3)),
        activacion: act,
        residual_antes: antes,
    }
}

// ---------------------------------------------------------------- Depthwise

struct CasoDw {
    g: Geom,
    act: Activacion,
    /// 0 sin residual, 1 residual después de la activación, 2 antes.
    res: u8,
    h: usize,
    w: usize,
    rapida: bool,
    semilla: u64,
}

impl CasoDw {
    fn capa(&self) -> Depthwise {
        let g = &self.g;
        let c = Depthwise::nueva(*g, params(g.cin, 1, g.kh, g.kw, self.act, self.res == 2, self.semilla)).unwrap();
        if self.rapida { c } else { c.sin_ruta_dw3() }
    }

    fn desc(&self, isa: Isa, lado: Lado) -> String {
        let g = &self.g;
        format!(
            "dw {isa:?} c{} k{}x{} s{}x{} p(t{} l{} b{} r{}) {}x{} act {:?} res{} dw3 {} {lado:?}",
            g.cin, g.kh, g.kw, g.sh, g.sw, g.pt, g.pl, g.pb, g.pr, self.h, self.w, self.act, self.res, self.rapida
        )
    }

    /// Entrada, residual y salida de referencia (ruta escalar), o `None` si la geometría no es válida.
    fn referencia(&self, capa: &Depthwise) -> Option<(Vec<f32>, Option<Vec<f32>>, Vec<f32>, usize, usize)> {
        let (oh, ow) = self.g.salida(self.h, self.w).ok()?;
        let (te, ts) = (tam_c16(self.g.cin, self.h, self.w), tam_c16(self.g.cin, oh, ow));
        let ev = datos(te, self.semilla + 4);
        let rv = (self.res > 0).then(|| datos(ts, self.semilla + 5));
        let mut sr = vec![0.0; ts];
        capa.ejecutar_escalar(self.h, self.w, &ev, &mut sr, rv.as_deref()).unwrap();
        Some((ev, rv, sr, oh, ow))
    }

    /// `ejecutar`, `ejecutar_par` y `ejecutar_ventana` (huecos `gap` y `gap + 3`) en `isa` con guardas en `lado`.
    /// Devuelve las llamadas hechas.
    fn correr(&self, isa: Isa, lado: Lado, hilos: usize, gap: usize) -> usize {
        let capa = self.capa();
        let (h, w, cin) = (self.h, self.w, self.g.cin);
        let d = self.desc(isa, lado);
        let Some((ev, rv, sr, oh, ow)) = self.referencia(&capa) else {
            caso(format!("{d} geometría inválida"));
            let e = Guardado::lleno(tam_c16(cin, h, w), lado, 0.0f32);
            let mut s = Guardado::lleno(0, lado, 0.0f32);
            con_isa(isa, || {
                assert!(capa.ejecutar(h, w, &e, &mut s, None).is_err(), "{d}");
                assert!(capa.ejecutar_par(h, w, &e, &mut s, None, hilos).is_err(), "{d}");
                assert!(capa.ejecutar_ventana(h, w, &e, h * w * 16, &mut s, 0, None).is_err(), "{d}");
            });
            return 3;
        };
        let ts = sr.len();
        let e = Guardado::desde(&ev, lado);
        let r = rv.as_ref().map(|v| Guardado::desde(v, lado));

        caso(format!("{d} ejecutar"));
        let mut s = Guardado::lleno(ts, lado, f32::NAN);
        con_isa(isa, || capa.ejecutar(h, w, &e, &mut s, r.as_deref())).unwrap();
        compara_c16(&s, &sr, cin, oh, ow, 1e-4, &format!("{d} ejecutar"));

        caso(format!("{d} ejecutar_par h{hilos}"));
        let mut s2 = Guardado::lleno(ts, lado, f32::NAN);
        con_isa(isa, || capa.ejecutar_par(h, w, &e, &mut s2, r.as_deref(), hilos)).unwrap();
        assert!(s.iter().zip(s2.iter()).all(|(a, b)| a.to_bits() == b.to_bits()), "{d} ejecutar_par difiere de ejecutar");

        let nb = bloques(cin);
        let (pe, ps) = (h * w * 16, oh * ow * 16);
        let (ce, cs, cr) = (pe + gap, ps + gap, ps + gap + 3);
        caso(format!("{d} ventana gap{gap}"));
        let ew = Guardado::desde(&a_ventana(&ev, nb, pe, ce, f32::NAN), lado);
        let rw = rv.as_ref().map(|v| Guardado::desde(&a_ventana(v, nb, ps, cr, f32::NAN), lado));
        let mut sw = Guardado::lleno((nb - 1) * cs + ps, lado, sent());
        con_isa(isa, || capa.ejecutar_ventana(h, w, &ew, ce, &mut sw, cs, rw.as_deref().map(|x| (x, cr)))).unwrap();
        let sc = de_ventana(&sw, nb, ps, cs, &d);
        compara_c16(&sc, &sr, cin, oh, ow, 1e-4, &format!("{d} ventana"));
        3
    }
}

const KS: [(usize, usize); 6] = [(3, 3), (5, 5), (7, 7), (1, 3), (5, 3), (3, 7)];
const PASOS: [(usize, usize); 5] = [(1, 1), (2, 2), (1, 2), (2, 1), (3, 3)];
const HW: [(usize, usize); 9] = [(1, 1), (1, 17), (2, 3), (3, 2), (5, 16), (13, 7), (4, 29), (9, 40), (6, 15)];
const CS: [usize; 5] = [1, 15, 16, 17, 33];

fn rellenos(kh: usize, kw: usize) -> [(usize, usize, usize, usize); 6] {
    [(kh / 2, kw / 2, kh / 2, kw / 2), (0, 0, 0, 0), (1, 1, 1, 1), (0, 1, 1, 0), (kh + 1, kw + 2, 0, 1), (0, 0, kh + 2, kw + 3)]
}

#[test]
fn depthwise_rejilla_con_guardas() {
    let (mut n, mut validos) = (0usize, 0usize);
    for isa in isas_simd() {
        let mut i = 0usize;
        for &(kh, kw) in &KS {
            for &(sh, sw) in &PASOS {
                for (pt, pl, pb, pr) in rellenos(kh, kw) {
                    for &(h, w) in &HW {
                        i += 1;
                        let cin = CS[i % CS.len()];
                        let g = Geom { cin, cout: cin, kh, kw, sh, sw, pt, pl, pb, pr };
                        let c = CasoDw { g, act: activacion(i / 3), res: (i % 3) as u8, h, w, rapida: i % 7 != 0, semilla: i as u64 };
                        validos += g.salida(h, w).is_ok() as usize;
                        for lado in LADOS {
                            n += c.correr(isa, lado, 3, [0, 7, 16][i % 3]);
                        }
                    }
                }
            }
        }
    }
    eprintln!("depthwise_rejilla: {n} llamadas ({validos} geometrías válidas)");
    assert!(validos > 1000, "pocas geometrías válidas: {validos}");
}

/// La ruta de dos filas (`dw3`): todos los rellenos que admite, pasos 1 y 2, anchos alrededor de su mosaico de 6.
#[test]
fn dw3_con_guardas() {
    let mut n = 0usize;
    for isa in isas_simd() {
        let mut i = 0usize;
        for sw in [1usize, 2] {
            for pt in [0usize, 1] {
                for pb in [0usize, 1] {
                    for pr in [0usize, 1] {
                        for h in [1usize, 2, 3, 4, 5, 8] {
                            for w in [1usize, 2, 3, 7, 8, 9, 13, 14, 15, 20, 31] {
                                i += 1;
                                let cin = CS[i % CS.len()];
                                let g = Geom { cin, cout: cin, kh: 3, kw: 3, sh: 1, sw, pt, pl: 1, pb, pr };
                                let c = CasoDw { g, act: activacion(i % 3), res: 0, h, w, rapida: true, semilla: 1000 + i as u64 };
                                for lado in LADOS {
                                    n += c.correr(isa, lado, 2, [0, 5][i % 2]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!("dw3: {n} llamadas");
}

/// `ejecutar_par` de verdad en paralelo (más de `MACS_MIN_PAR`): bandas de filas impares, `oh` = 2 y 3, muchos bloques.
#[test]
fn depthwise_par_con_guardas() {
    let (mut n, mut en_par) = (0usize, 0usize);
    let formas: [(usize, usize, usize); 5] = [(48, 40, 41), (17, 57, 33), (32, 3, 1500), (16, 2, 4000), (64, 21, 20)];
    let mut i = 0usize;
    for &(kh, kw) in &[(3usize, 3usize), (5, 5), (7, 7), (5, 3)] {
        for &(sh, sw) in &[(1usize, 1usize), (2, 2), (1, 2)] {
            for &(cin, h, w) in &formas {
                i += 1;
                let (pt, pl, pb, pr) = if i % 2 == 0 { (kh / 2, kw / 2, kh / 2, kw / 2) } else { (1, 1, 1, 1) };
                let g = Geom { cin, cout: cin, kh, kw, sh, sw, pt, pl, pb, pr };
                let c = CasoDw { g, act: activacion(i), res: (i % 3) as u8, h, w, rapida: true, semilla: 5000 + i as u64 };
                let capa = c.capa();
                let Some((ev, rv, sr, oh, ow)) = c.referencia(&capa) else { continue };
                // el umbral de `ejecutar_par` (MACS_MIN_PAR = 400 000 y oh >= 2): por debajo corre en un hilo
                let par = bloques(cin) * oh * ow * 16 * kh * kw >= 400_000 && oh >= 2;
                for isa in isas_simd() {
                    for lado in LADOS {
                        let e = Guardado::desde(&ev, lado);
                        let r = rv.as_ref().map(|v| Guardado::desde(v, lado));
                        for hilos in [2usize, 3, 8] {
                            let d = format!("{} par h{hilos}", c.desc(isa, lado));
                            caso(d.clone());
                            let mut s = Guardado::lleno(sr.len(), lado, f32::NAN);
                            con_isa(isa, || capa.ejecutar_par(h, w, &e, &mut s, r.as_deref(), hilos)).unwrap();
                            compara_c16(&s, &sr, cin, oh, ow, 1e-4, &d);
                            n += 1;
                            en_par += par as usize;
                        }
                    }
                }
            }
        }
    }
    eprintln!("depthwise_par: {n} llamadas ({en_par} repartidas en hilos)");
    assert!(en_par > 200, "{en_par}");
}

#[test]
fn depthwise_geometria_que_desborda_es_error() {
    let g = Geom { cin: 16, cout: 16, kh: 3, kw: 3, sh: 1, sw: 1, pt: 1, pl: 1, pb: 1, pr: 1 };
    let capa = Depthwise::nueva(g, params(16, 1, 3, 3, Activacion::Ninguna, false, 1)).unwrap();
    let mut s = vec![0.0f32; 16];
    let e = vec![0.0f32; 16];
    for isa in isas_disponibles() {
        con_isa(isa, || {
            // h·w·16 da la vuelta a 0 (y la salida también): antes de `prod` el chequeo pasaba con slices vacíos.
            for (h, w) in [(1usize << 62, 4usize), (1 << 32, 1 << 32), (usize::MAX, 1), (1, usize::MAX)] {
                assert!(capa.ejecutar(h, w, &[], &mut [], None).is_err(), "{isa:?} {h}x{w}");
                assert!(capa.ejecutar_par(h, w, &[], &mut [], None, 4).is_err(), "{isa:?} {h}x{w}");
                assert!(capa.ejecutar_ventana(h, w, &[], 0, &mut [], 0, None).is_err(), "{isa:?} {h}x{w}");
            }
            // ventana: paso entre bloques menor que el plano, o que desborda con varios bloques
            assert!(capa.ejecutar_ventana(1, 1, &e, 15, &mut s, 16, None).is_err());
            assert!(capa.ejecutar_ventana(1, 1, &e, 16, &mut s, 15, None).is_err());
            assert!(capa.ejecutar_ventana(1, 1, &e, 16, &mut s, 16, Some((&e, 15))).is_err());
            assert!(capa.ejecutar_ventana(1, 1, &e[..15], 16, &mut s, 16, None).is_err());
            assert!(capa.ejecutar_ventana(1, 1, &e, 16, &mut s[..15], 16, None).is_err());
            assert!(capa.ejecutar_ventana(1, 1, &e, 16, &mut s, 16, Some((&e[..15], 16))).is_err());
            // residual corto
            assert!(capa.ejecutar(1, 1, &e, &mut s, Some(&e[..15])).is_err());
            assert!(capa.ejecutar_par(1, 1, &e, &mut s, Some(&e[..15]), 4).is_err());
        });
    }
    let g2 = Geom { cin: 33, cout: 33, ..g };
    let capa2 = Depthwise::nueva(g2, params(33, 1, 3, 3, Activacion::Ninguna, false, 2)).unwrap();
    let e3 = vec![0.0f32; 48];
    let mut s3 = vec![0.0f32; 48];
    for isa in isas_disponibles() {
        con_isa(isa, || {
            // (nb-1)·cbs desborda: con 3 bloques y paso 2^63 el producto da la vuelta.
            assert!(capa2.ejecutar_ventana(1, 1, &e3, 1 << 63, &mut s3, 16, None).is_err());
            assert!(capa2.ejecutar_ventana(1, 1, &e3, 16, &mut s3, 1 << 63, None).is_err());
            assert!(capa2.ejecutar_ventana(1, 1, &e3, 16, &mut s3, 16, Some((&e3, 1 << 63))).is_err());
        });
    }
}

/// Geometrías aleatorias (núcleos no cuadrados, pasos 1-3, rellenos hasta k+2).
#[test]
fn depthwise_aleatorio_con_guardas() {
    let (mut n, mut validos) = (0usize, 0usize);
    let mut g = 0xD1CE_u64;
    let mut rnd = |a: usize, b: usize| {
        g ^= g << 13;
        g ^= g >> 7;
        g ^= g << 17;
        a + (g % (b - a + 1) as u64) as usize
    };
    for i in 0..1500 {
        let kw = [3usize, 5, 7][rnd(0, 2)];
        let kh = if rnd(0, 2) == 0 { rnd(1, 7) } else { kw };
        let (sh, sw) = (rnd(1, 3), rnd(1, 3));
        let (pt, pl, pb, pr) = (rnd(0, kh + 2), rnd(0, kw + 2), rnd(0, kh + 2), rnd(0, kw + 2));
        let cin = rnd(1, 70);
        let g = Geom { cin, cout: cin, kh, kw, sh, sw, pt, pl, pb, pr };
        let (h, w) = (rnd(1, 20), rnd(1, 50));
        let c = CasoDw { g, act: activacion(i), res: rnd(0, 2) as u8, h, w, rapida: rnd(0, 5) != 0, semilla: 40_000 + i as u64 };
        validos += g.salida(h, w).is_ok() as usize;
        for isa in isas_simd() {
            for lado in LADOS {
                n += c.correr(isa, lado, 2, rnd(0, 20));
            }
        }
    }
    eprintln!("depthwise_aleatorio: {n} llamadas ({validos} geometrías válidas)");
}

/// Rellenos y pasos tan grandes como los admite el cargador (`i64::MAX`): las tomas dan la vuelta en `isize`, pero cada
/// fila y columna se compara contra la imagen antes de leer; la ruta SIMD debe coincidir con la escalar y no salir de
/// los búferes.
#[test]
fn depthwise_rellenos_y_pasos_absurdos_con_guardas() {
    let big = i64::MAX as usize;
    let (mut n, mut i) = (0usize, 0usize);
    for &(kh, kw) in &[(3usize, 3usize), (5, 5), (7, 7)] {
        for pt in [0usize, 1, big] {
            for pl in [0usize, 1, big] {
                for pb in [0usize, big] {
                    for pr in [0usize, big] {
                        for sh in [1usize, 2, big] {
                            for sw in [1usize, 2, big] {
                                i += 1;
                                let g = Geom { cin: 17, cout: 17, kh, kw, sh, sw, pt, pl, pb, pr };
                                let (h, w) = (9usize, 11usize);
                                let Ok((oh, ow)) = g.salida(h, w) else { continue };
                                if oh.checked_mul(ow).is_none_or(|x| x > 4096) {
                                    continue;
                                }
                                let c = CasoDw { g, act: activacion(i), res: (i % 3) as u8, h, w, rapida: true, semilla: 60_000 + i as u64 };
                                for isa in isas_simd() {
                                    for lado in LADOS {
                                        n += c.correr(isa, lado, 2, 3);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!("depthwise_absurdos: {n} llamadas");
    assert!(n > 100, "{n}");
}

// ---------------------------------------------------------------- Conv3C16::ejecutar_filas

#[test]
fn conv3_filas_con_guardas() {
    let mut n = 0usize;
    let anchos = [1usize, 2, 3, 4, 5, 6, 9, 17, 18, 19, 20, 35];
    for isa in isas_simd() {
        let mut i = 0usize;
        for &cin in &[1usize, 15, 16, 17, 33] {
            for h in [1usize, 2, 3, 6] {
                for &w in &anchos {
                    i += 1;
                    let cout = [1usize, 7, 16][i % 3];
                    let act = activacion(i);
                    let capa = Conv3C16::nueva(cin, cout, params(cout, cin, 3, 3, act, false, 7000 + i as u64)).unwrap();
                    let ncb = bloques(cin);
                    let img = datos(ncb * h * w * 16, 9000 + i as u64);
                    for y0 in 0..h {
                        for y1 in y0 + 1..=h {
                            let gap = [0usize, 5][(y0 + y1) % 2];
                            // ventana mínima que admite el chequeo: filas f0..f1 de cada bloque, salida y0..y1
                            let (f0, f1) = (y0.saturating_sub(1), (y1 + 1).min(h));
                            let plano = (f1 - f0) * w * 16;
                            let cbs = plano + gap;
                            let mut ev = vec![f32::NAN; (ncb - 1) * cbs + plano];
                            for b in 0..ncb {
                                ev[b * cbs..b * cbs + plano].copy_from_slice(&img[b * h * w * 16 + f0 * w * 16..][..plano]);
                            }
                            let ts = (y1 - y0) * w * 16;
                            let mut sr = vec![f32::NAN; ts];
                            con_isa(Isa::Escalar, || capa.ejecutar_filas(h, w, y0, y1, &ev, f0, cbs, &mut sr, y0)).unwrap();
                            for lado in LADOS {
                                let d = format!("conv3 {isa:?} cin{cin} cout{cout} {h}x{w} filas {y0}..{y1} gap{gap} {act:?} {lado:?}");
                                caso(d.clone());
                                let e = Guardado::desde(&ev, lado);
                                let mut s = Guardado::lleno(ts, lado, f32::NAN);
                                con_isa(isa, || capa.ejecutar_filas(h, w, y0, y1, &e, f0, cbs, &mut s, y0)).unwrap();
                                let valido = |v: &[f32]| v.iter().enumerate().filter(|(k, _)| k % 16 < cout).map(|(_, x)| *x).collect::<Vec<_>>();
                                cerca(&valido(&s), &valido(&sr), 1e-4, &d);
                                n += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!("conv3_filas: {n} llamadas");
}

#[test]
fn conv3_filas_fuera_de_ventana_o_que_desborda_es_error() {
    let capa = Conv3C16::nueva(33, 16, params(16, 33, 3, 3, Activacion::Ninguna, false, 3)).unwrap();
    let (h, w) = (4usize, 5usize);
    let plano = (h * w * 16, w * 16);
    let e = vec![0.0f32; 3 * plano.0];
    let mut s = vec![0.0f32; h * w * 16];
    for isa in isas_disponibles() {
        con_isa(isa, || {
            assert!(capa.ejecutar_filas(h, w, 0, h, &e, 0, plano.0, &mut s, 0).is_ok());
            assert!(capa.ejecutar_filas(h, w, 0, h + 1, &e, 0, plano.0, &mut s, 0).is_err(), "y1 > h");
            assert!(capa.ejecutar_filas(h, 0, 0, h, &e, 0, plano.0, &mut s, 0).is_err(), "w = 0");
            assert!(capa.ejecutar_filas(h, w, 2, 3, &e, 2, plano.0, &mut s, 0).is_err(), "f0 < ent_lo");
            assert!(capa.ejecutar_filas(h, w, 2, 3, &e, 0, plano.0, &mut s, 3).is_err(), "y0 < sal_lo");
            assert!(capa.ejecutar_filas(h, w, 0, h, &e, 0, plano.0 - 1, &mut s, 0).is_err(), "cbs < plano");
            assert!(capa.ejecutar_filas(h, w, 0, h, &e[..3 * plano.0 - 1], 0, plano.0, &mut s, 0).is_err(), "entrada corta");
            assert!(capa.ejecutar_filas(h, w, 0, h, &e, 0, plano.0, &mut s[..h * w * 16 - 1], 0).is_err(), "salida corta");
            // productos que desbordan
            assert!(capa.ejecutar_filas(4, 1 << 61, 0, 4, &e, 0, 0, &mut s, 0).is_err(), "w·16 desborda");
            assert!(capa.ejecutar_filas(h, w, 0, h, &e, 0, 1 << 63, &mut s, 0).is_err(), "(ncb-1)·cbs desborda");
            assert!(capa.ejecutar_filas(1 << 62, 1 << 3, 0, 1 << 62, &[], 0, 0, &mut [], 0).is_err(), "filas·w desborda");
        });
    }
}

/// `y1 + 1` con `h = usize::MAX` daba la vuelta a 0 (en release): el chequeo aceptaba una entrada vacía; y con
/// `h > isize::MAX` las rutas SIMD descartaban todas las filas (`oy as isize` < 0) y daban otro resultado que la escalar.
#[test]
fn conv3_filas_con_alto_mayor_que_isize_es_error() {
    let capa = Conv3C16::nueva(16, 16, params(16, 16, 3, 3, Activacion::Ninguna, false, 4)).unwrap();
    let w = 3usize;
    let mut fallos = Vec::new();
    for isa in isas_disponibles() {
        let mut s = vec![0.0f32; w * 16];
        let m = usize::MAX;
        let r = con_isa(isa, || std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| capa.ejecutar_filas(m, w, m - 1, m, &[], 0, 0, &mut s, m - 1))));
        if !matches!(r, Ok(Err(_))) {
            fallos.push(format!("{isa:?} h = usize::MAX con entrada vacía: {}", if let Ok(x) = &r { format!("{x:?}") } else { "pánico".into() }));
        }
        let h = (1usize << 63) + 8;
        let e = vec![0.25f32; 3 * w * 16];
        let r = con_isa(isa, || std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| capa.ejecutar_filas(h, w, h - 4, h - 3, &e, h - 5, 3 * w * 16, &mut s, h - 4))));
        if !matches!(r, Ok(Err(_))) {
            let x = if let Ok(x) = &r { format!("{x:?}") } else { "pánico".into() };
            fallos.push(format!("{isa:?} h = 2^63+8: {x}, salida[0] = {}", s[0]));
        }
    }
    assert!(fallos.is_empty(), "{fallos:#?}");
}

/// `cin = 0`: la ruta escalar lo rechaza (`Geom::salida`) y las SIMD no leían la entrada y devolvían solo el sesgo.
#[test]
fn conv3_sin_canales_de_entrada_es_error() {
    let r = Conv3C16::nueva(0, 16, params(16, 0, 3, 3, Activacion::Ninguna, false, 5));
    let Ok(capa) = r else { return };
    let (mut s, e) = (vec![0.0f32; 2 * 3 * 16], vec![0.5f32; 2 * 3 * 16]);
    let salidas: Vec<String> =
        isas_disponibles().into_iter().map(|isa| format!("{isa:?}: {:?} {}", con_isa(isa, || capa.ejecutar_filas(2, 3, 0, 2, &e, 0, 96, &mut s, 0)), s[0])).collect();
    panic!("Conv3C16::nueva(cin = 0) debía dar Err; ejecutar_filas: {salidas:?}");
}

/// Ventanas aleatorias, también holgadas (la entrada empieza antes de `f0` y la salida antes de `y0`), contra la ruta
/// escalar sobre la imagen entera.
#[test]
fn conv3_filas_aleatorias_con_guardas() {
    let mut n = 0usize;
    let mut g = 0x5EED_u64;
    let mut rnd = |a: usize, b: usize| {
        g ^= g << 13;
        g ^= g >> 7;
        g ^= g << 17;
        a + (g % (b - a + 1) as u64) as usize
    };
    for i in 0..400 {
        let (cin, cout) = (rnd(1, 70), rnd(1, 16));
        let (h, w) = (rnd(1, 12), rnd(1, 70));
        let act = activacion(i);
        let capa = Conv3C16::nueva(cin, cout, params(cout, cin, 3, 3, act, false, 20_000 + i as u64)).unwrap();
        let ncb = bloques(cin);
        let img = datos(ncb * h * w * 16, 30_000 + i as u64);
        let mut sref = vec![f32::NAN; h * w * 16];
        con_isa(Isa::Escalar, || capa.ejecutar_filas(h, w, 0, h, &img, 0, h * w * 16, &mut sref, 0)).unwrap();
        let y0 = rnd(0, h - 1);
        let y1 = rnd(y0 + 1, h);
        let (f0, f1) = (y0.saturating_sub(1), (y1 + 1).min(h));
        let (ent_lo, sal_lo) = (rnd(0, f0), rnd(0, y0));
        let plano = (f1 - ent_lo) * w * 16;
        let cbs = plano + rnd(0, 40);
        let mut ev = vec![f32::NAN; (ncb - 1) * cbs + plano];
        for b in 0..ncb {
            ev[b * cbs..b * cbs + plano].copy_from_slice(&img[b * h * w * 16 + ent_lo * w * 16..][..plano]);
        }
        let ts = (y1 - sal_lo) * w * 16;
        for isa in isas_simd() {
            for lado in LADOS {
                let d = format!("conv3 aleatoria {isa:?} cin{cin} cout{cout} {h}x{w} filas {y0}..{y1} ent_lo {ent_lo} sal_lo {sal_lo} cbs {cbs} {lado:?}");
                caso(d.clone());
                let e = Guardado::desde(&ev, lado);
                let mut s = Guardado::lleno(ts, lado, sent());
                con_isa(isa, || capa.ejecutar_filas(h, w, y0, y1, &e, ent_lo, cbs, &mut s, sal_lo)).unwrap();
                assert!(s[..(y0 - sal_lo) * w * 16].iter().all(|x| x.to_bits() == CENTINELA), "{d}: escribió antes de y0");
                let valido = |v: &[f32]| v.iter().enumerate().filter(|(k, _)| k % 16 < cout).map(|(_, x)| *x).collect::<Vec<_>>();
                cerca(&valido(&s[(y0 - sal_lo) * w * 16..]), &valido(&sref[y0 * w * 16..y1 * w * 16]), 1e-4, &d);
                n += 1;
            }
        }
    }
    eprintln!("conv3_filas_aleatorias: {n} llamadas");
}

// ---------------------------------------------------------------- ConvReplica3::sumar_filas

const RS: [usize; 3] = [8, 4, 2];

/// Referencia directa en f64: las tres ramas replicadas convolucionadas (3x3, paso 1, pad 1) sobre la imagen entera.
fn replica_ref(h4: usize, w4: usize, bajas: &[Vec<f32>; 3], pesos: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0f32; h4 * w4 * 16];
    for yy in 0..h4 {
        for x in 0..w4 {
            for co in 0..16 {
                let mut s = 0.0f64;
                for (b, &r) in RS.iter().enumerate() {
                    let wl = w4 / r;
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let (iy, ix) = (yy as isize + ky as isize - 1, x as isize + kx as isize - 1);
                            if iy < 0 || ix < 0 || iy >= h4 as isize || ix >= w4 as isize {
                                continue;
                            }
                            let celda = ((iy as usize / r) * wl + ix as usize / r) * 16;
                            for ci in 0..16 {
                                s += bajas[b][celda + ci] as f64 * pesos[((co * 48 + b * 16 + ci) * 3 + ky) * 3 + kx] as f64;
                            }
                        }
                    }
                }
                y[(yy * w4 + x) * 16 + co] = s as f32;
            }
        }
    }
    y
}

#[test]
fn replica_con_guardas() {
    let mut n = 0usize;
    let pesos = datos(16 * 48 * 9, 11);
    let formas = [(8usize, 8usize), (8, 16), (16, 8), (24, 24), (16, 72), (40, 136), (8, 200)];
    for (fi, &(h4, w4)) in formas.iter().enumerate() {
        let bajas: [Vec<f32>; 3] = std::array::from_fn(|b| datos((h4 / RS[b]) * (w4 / RS[b]) * 16, 20 + (fi * 3 + b) as u64));
        let base = datos(h4 * w4 * 16, 30 + fi as u64);
        let conv = replica_ref(h4, w4, &bajas, &pesos);
        let mut ventanas: Vec<(usize, usize)> = Vec::new();
        for y0 in [0usize, 1, 3, 7, 8, 9, h4 - 2, h4 - 1] {
            for y1 in [y0 + 1, y0 + 2, y0 + 8, h4] {
                if y0 < h4 && y1 > y0 && y1 <= h4 && !ventanas.contains(&(y0, y1)) {
                    ventanas.push((y0, y1));
                }
            }
        }
        for relu in [false, true] {
            let rep = ConvReplica3::nueva(&pesos, relu).unwrap();
            for &(y0, y1) in &ventanas {
                let fila = w4 * 16;
                let esperado: Vec<f32> = (y0 * fila..y1 * fila).map(|k| base[k] + conv[k]).map(|v| if relu { v.max(0.0) } else { v }).collect();
                for isa in isas_disponibles() {
                    for lado in LADOS {
                        let d = format!("replica {isa:?} {h4}x{w4} filas {y0}..{y1} relu {relu} {lado:?}");
                        caso(d.clone());
                        // ramas ajustadas al mínimo que admite el chequeo
                        let ents: Vec<(Guardado<f32>, usize)> = (0..3)
                            .map(|b| {
                                let sh = RS[b].trailing_zeros();
                                let (hl, wl) = (h4 >> sh, w4 >> sh);
                                let primera = (y0.saturating_sub(1) >> sh).min(hl - 1);
                                let ultima = ((y1 + 1).min(h4) - 1) >> sh;
                                (Guardado::desde(&bajas[b][primera * wl * 16..(ultima + 1) * wl * 16], lado), primera)
                            })
                            .collect();
                        let mut s = Guardado::desde(&base[y0 * fila..y1 * fila], lado);
                        let er = |b: usize| EntRep { datos: &ents[b].0, lo: ents[b].1 };
                        con_isa(isa, || rep.sumar_filas(h4, w4, y0, y1, [er(0), er(1), er(2)], &mut s, y0)).unwrap();
                        cerca(&s, &esperado, 1e-4, &d);
                        n += 1;
                    }
                }
            }
        }
    }
    eprintln!("replica: {n} llamadas");
}

#[test]
fn replica_fuera_de_ventana_o_que_desborda_es_error() {
    let rep = ConvReplica3::nueva(&datos(16 * 48 * 9, 1), false).unwrap();
    let (h4, w4) = (16usize, 16usize);
    let bajas: [Vec<f32>; 3] = std::array::from_fn(|b| vec![0.0f32; (h4 / RS[b]) * (w4 / RS[b]) * 16]);
    let e = |b: usize, lo: usize, recorte: usize| EntRep { datos: &bajas[b][..bajas[b].len() - recorte], lo };
    let mut s = vec![0.0f32; h4 * w4 * 16];
    for isa in isas_disponibles() {
        con_isa(isa, || {
            assert!(rep.sumar_filas(h4, w4, 0, h4, [e(0, 0, 0), e(1, 0, 0), e(2, 0, 0)], &mut s, 0).is_ok());
            assert!(rep.sumar_filas(h4, w4, 0, h4 + 1, [e(0, 0, 0), e(1, 0, 0), e(2, 0, 0)], &mut s, 0).is_err(), "y1 > h4");
            assert!(rep.sumar_filas(12, w4, 0, 12, [e(0, 0, 0), e(1, 0, 0), e(2, 0, 0)], &mut s, 0).is_err(), "h4 no múltiplo de 8");
            assert!(rep.sumar_filas(h4, 12, 0, h4, [e(0, 0, 0), e(1, 0, 0), e(2, 0, 0)], &mut s, 0).is_err(), "w4 no múltiplo de 8");
            assert!(rep.sumar_filas(h4, 0, 0, h4, [e(0, 0, 0), e(1, 0, 0), e(2, 0, 0)], &mut s, 0).is_err(), "w4 = 0");
            assert!(rep.sumar_filas(h4, w4, 4, 8, [e(0, 0, 0), e(1, 0, 0), e(2, 0, 0)], &mut s, 5).is_err(), "y0 < sal_lo");
            assert!(rep.sumar_filas(h4, w4, 0, h4, [e(0, 0, 0), e(1, 0, 0), e(2, 0, 0)], &mut s[..h4 * w4 * 16 - 1], 0).is_err(), "salida corta");
            for b in 0..3 {
                let mut v = [e(0, 0, 0), e(1, 0, 0), e(2, 0, 0)];
                v[b] = e(b, 0, 1);
                assert!(rep.sumar_filas(h4, w4, 0, h4, v, &mut s, 0).is_err(), "rama {b} corta");
                let mut v = [e(0, 0, 0), e(1, 0, 0), e(2, 0, 0)];
                v[b] = e(b, 1, 0);
                assert!(rep.sumar_filas(h4, w4, 0, h4, v, &mut s, 0).is_err(), "rama {b} empieza después de la primera fila");
            }
            // productos que desbordan: (filas)·wl·16 y (y1-sal_lo)·w4·16
            let g = 1usize << 62;
            assert!(rep.sumar_filas(8, g, 0, 8, [e(0, 0, 0), e(1, 0, 0), e(2, 0, 0)], &mut s, 0).is_err(), "w4·16 desborda");
            assert!(rep.sumar_filas(g, 8, 0, g, [e(0, 0, 0), e(1, 0, 0), e(2, 0, 0)], &mut s, 0).is_err(), "filas·w4 desborda");
        });
    }
}
