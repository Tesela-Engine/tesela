//! `Depthwise::ejecutar_tesela` da, columna a columna, exactamente los bits de `ejecutar` sobre la capa entera, con
//! núcleos 5x5 y 7x7, anchos de 1 a 250 (impares, menores que el núcleo, no múltiplos de la tesela), teselas de 1 a 64
//! columnas (también mayores que la capa), canales que no llenan el último bloque y las dos ISA. Lo que cae fuera de la
//! capa se rellena con NaN: si el núcleo lo leyera para un píxel válido, el resultado no sería igual.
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

/// Ventana de `n` columnas que empieza en la columna global `c0` de un tensor c16 `[nb][h][w][16]`; NaN fuera de `0..w`.
fn ventana(x: &[f32], nb: usize, h: usize, w: usize, c0: isize, n: usize) -> Vec<f32> {
    let mut v = vec![f32::NAN; nb * h * n * 16];
    for b in 0..nb {
        for r in 0..h {
            for c in 0..n {
                let g = c0 + c as isize;
                if g >= 0 && (g as usize) < w {
                    let s = ((b * h + r) * w + g as usize) * 16;
                    let d = ((b * h + r) * n + c) * 16;
                    v[d..d + 16].copy_from_slice(&x[s..s + 16]);
                }
            }
        }
    }
    v
}

fn probar(isa: Isa) {
    let mut r = Rng(0x0013_B001);
    let mut casos = 0usize;
    for (k, sh) in [(5usize, 1usize), (7, 1), (5, 2), (7, 2)] {
        for cin in [1usize, 16, 40] {
            for act in [Activacion::Ninguna, Activacion::HardSwish] {
                let p = (k - 1) / 2;
                let g = Geom { cin, cout: cin, kh: k, kw: k, sh, sw: 1, pt: p, pl: p, pb: p, pr: p };
                let prm = Params { pesos: r.vec(cin * k * k), sesgo: Some(r.vec(cin)), escala: Some(r.vec(cin)), desplazamiento: Some(r.vec(cin)), activacion: act, residual_antes: false };
                let capa = Depthwise::nueva(g, prm).unwrap();
                let nb = bloques(cin);
                for h in [1usize, 2, 5, 12] {
                    for w in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 16, 17, 31, 32, 33, 64, 100, 250] {
                        let x: Vec<f32> = (0..tam_c16(cin, h, w)).map(|_| r.f()).collect();
                        let oh = capa.forma_salida(h, w).unwrap().0;
                        let mut ref_ = vec![0.0f32; tam_c16(cin, oh, w)];
                        capa.ejecutar(h, w, &x, &mut ref_, None).unwrap();
                        for tc in [1usize, 2, 4, 5, 8, 16, 24, 32, 64, 300] {
                            let mut g0 = -(tc as isize) - p as isize;
                            while g0 < (w + 2 * p) as isize {
                                let win = ventana(&x, nb, h, w, g0 - p as isize, tc + k - 1);
                                let mut sal = vec![f32::NAN; tam_c16(cin, oh, tc)];
                                capa.ejecutar_tesela(h, tc, g0, w, &win, &mut sal).unwrap();
                                for b in 0..nb {
                                    for fila in 0..oh {
                                        for c in 0..tc {
                                            let gc = g0 + c as isize;
                                            if gc < 0 || gc as usize >= w {
                                                continue;
                                            }
                                            let a = &sal[((b * oh + fila) * tc + c) * 16..][..16];
                                            let e = &ref_[((b * oh + fila) * w + gc as usize) * 16..][..16];
                                            assert!(a.iter().zip(e).all(|(p, q)| p.to_bits() == q.to_bits()), "{isa:?} k={k} sh={sh} cin={cin} {act:?} h={h} w={w} tc={tc} g0={g0} col={gc}");
                                            casos += 1;
                                        }
                                    }
                                }
                                g0 += tc as isize;
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(casos > 200_000);
}

#[test]
fn tesela_igual_a_capa_entera() {
    for isa in isas_disponibles() {
        con_isa(isa, || {
            if Depthwise::tesela_disponible() {
                probar(isa)
            }
        });
    }
}

#[test]
fn tesela_rechaza_lo_que_no_soporta() {
    let g3 = Geom { cin: 16, cout: 16, kh: 3, kw: 3, sh: 1, sw: 1, pt: 1, pl: 1, pb: 1, pr: 1 };
    let c3 = Depthwise::nueva(g3, Params { pesos: vec![0.1; 16 * 9], sesgo: None, escala: None, desplazamiento: None, activacion: Activacion::Ninguna, residual_antes: false }).unwrap();
    assert!(c3.ejecutar_tesela(4, 8, 0, 16, &vec![0.0; tam_c16(16, 4, 10)], &mut vec![0.0; tam_c16(16, 4, 8)]).is_err());
    let g5 = Geom { cin: 16, cout: 16, kh: 5, kw: 5, sh: 1, sw: 1, pt: 2, pl: 2, pb: 2, pr: 2 };
    let c5 = Depthwise::nueva(g5, Params { pesos: vec![0.1; 16 * 25], sesgo: None, escala: None, desplazamiento: None, activacion: Activacion::Ninguna, residual_antes: false }).unwrap();
    let mut s = vec![0.0; tam_c16(16, 4, 8)];
    let gsw = Geom { sw: 2, ..g5 };
    let csw = Depthwise::nueva(gsw, Params { pesos: vec![0.1; 16 * 25], sesgo: None, escala: None, desplazamiento: None, activacion: Activacion::Ninguna, residual_antes: false }).unwrap();
    assert!(csw.ejecutar_tesela(4, 8, 0, 16, &vec![0.0; tam_c16(16, 4, 12)], &mut s).is_err()); // paso horizontal 2: fase, no soportado
    let gs3 = Geom { sh: 3, ..g5 };
    let cs3 = Depthwise::nueva(gs3, Params { pesos: vec![0.1; 16 * 25], sesgo: None, escala: None, desplazamiento: None, activacion: Activacion::Ninguna, residual_antes: false }).unwrap();
    assert!(cs3.ejecutar_tesela(4, 8, 0, 16, &vec![0.0; tam_c16(16, 4, 12)], &mut s).is_err());
    assert!(c5.ejecutar_tesela(4, 8, 0, 16, &vec![0.0; 5], &mut s).is_err()); // entrada de tamaño equivocado
    assert!(c5.ejecutar_tesela(4, 0, 0, 16, &[], &mut []).is_err());
    assert!(c5.ejecutar_tesela(4, 8, i64::MAX as isize, 16, &vec![0.0; tam_c16(16, 4, 12)], &mut s).is_err());
    assert!(c5.ejecutar_tesela(4, 8, 0, usize::MAX, &vec![0.0; tam_c16(16, 4, 12)], &mut s).is_err());
}
