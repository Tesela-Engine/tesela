//! rutinas con `unsafe` nuevo desde 79dab57 fuera de los grupos grandes (conversiones NCHW <-> NCHWc16,
//! ventanas, Pw16, cabeza, conversión bf16 de bancos) con entradas y salidas en búferes con página de guarda, en cada
//! ISA SIMD, contra el camino escalar de la misma función.
mod guarda;
use guarda::*;
use rutinas::copia::{Modo, copiar};
use rutinas::*;

fn escalar<R>(f: impl FnOnce() -> R) -> R {
    con_isa(Isa::Escalar, f)
}

#[test]
fn conversiones_c16_con_guardas() {
    let formas = [(1usize, 1usize, 1usize), (15, 1, 15), (16, 1, 16), (17, 1, 17), (33, 3, 7), (16, 45, 47), (17, 45, 47), (33, 128, 128)];
    for isa in isas_simd() {
        for &(c, h, w) in &formas {
            for hilos in [1usize, 3] {
                for lado in LADOS {
                    caso(format!("nchw_a_c16_par {isa:?} c{c} h{h} w{w} h{hilos} {lado:?}"));
                    let src = aleatorio(c * h * w, 1, lado);
                    let mut r = vec![f32::NAN; tam_c16(c, h, w)];
                    escalar(|| nchw_a_c16(&src, c, h, w, &mut r)).unwrap();
                    let mut d = Guardado::lleno(tam_c16(c, h, w), lado, f32::NAN);
                    con_isa(isa, || nchw_a_c16_par(&src, c, h, w, &mut d, hilos)).unwrap();
                    cerca(&d, &r, 0.0, "nchw_a_c16");
                    caso(format!("c16_a_nchw_par {isa:?} c{c} h{h} w{w} h{hilos} {lado:?}"));
                    let s16 = Guardado::desde(&r, lado);
                    let mut back = Guardado::lleno(c * h * w, lado, f32::NAN);
                    con_isa(isa, || c16_a_nchw_par(&s16, c, h, w, &mut back, hilos)).unwrap();
                    cerca(&back, &src, 0.0, "c16_a_nchw");
                }
            }
        }
    }
}

#[test]
fn ventanas_con_guardas() {
    for isa in isas_simd() {
        for nb in [1usize, 3] {
            for h in [1usize, 2, 3, 5] {
                for w in [1usize, 2, 3, 7] {
                    for extra in [0usize, 16] {
                        for lado in LADOS {
                            for con_pie in [true, false] {
                                if !con_pie && h < 2 {
                                    continue;
                                }
                                let oh = if con_pie { h } else { h - 1 };
                                let (ecbs, scbs) = (h * w * 16 + extra, oh * w * 16 + extra);
                                caso(format!("maxpool2x2 {isa:?} nb{nb} h{h} w{w} +{extra} pie{con_pie} {lado:?}"));
                                let e = aleatorio((nb - 1) * ecbs + h * w * 16, 2, lado);
                                let mut r = vec![0.0f32; (nb - 1) * scbs + oh * w * 16];
                                escalar(|| maxpool2x2(nb, h, w, &e, ecbs, &mut r, scbs, con_pie)).unwrap();
                                let mut s = Guardado::lleno(r.len(), lado, 0.0f32);
                                con_isa(isa, || maxpool2x2(nb, h, w, &e, ecbs, &mut s, scbs, con_pie)).unwrap();
                                cerca(&s, &r, 0.0, "maxpool2x2");
                            }
                            let cbs = h * w * 16 + extra;
                            caso(format!("mul_canal {isa:?} nb{nb} filas{h} w{w} +{extra} {lado:?}"));
                            let e = aleatorio((nb - 1) * cbs + h * w * 16, 3, lado);
                            let g = aleatorio(nb * 16, 4, lado);
                            let mut r = vec![0.0f32; e.len()];
                            escalar(|| mul_canal(nb, h, w, &e, cbs, &mut r, cbs, &g)).unwrap();
                            let mut s = Guardado::lleno(e.len(), lado, 0.0f32);
                            con_isa(isa, || mul_canal(nb, h, w, &e, cbs, &mut s, cbs, &g)).unwrap();
                            for b in 0..nb {
                                cerca(&s[b * cbs..b * cbs + h * w * 16], &r[b * cbs..b * cbs + h * w * 16], 0.0, "mul_canal");
                            }
                            caso(format!("sumar_canal {isa:?} nb{nb} filas{h} w{w} +{extra} {lado:?}"));
                            let mut ra = vec![0.0f64; nb * 16];
                            escalar(|| sumar_canal(nb, h, w, &e, cbs, &mut ra)).unwrap();
                            let mut sa = Guardado::lleno(nb * 16, lado, 0.0f64);
                            con_isa(isa, || sumar_canal(nb, h, w, &e, cbs, &mut sa)).unwrap();
                            for (x, y) in sa.iter().zip(&ra) {
                                assert!((x - y).abs() <= 1e-4 * (1.0 + y.abs()), "sumar_canal {x} vs {y}");
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn conv1x1_c16_con_guardas() {
    for isa in isas_simd() {
        for cin in [1usize, 15, 16, 17, 40] {
            let nbi = cin.div_ceil(16);
            let pesos = datos(16 * cin, 5);
            let sesgo = datos(16, 6);
            let escala = datos(16, 7);
            for (con_sesgo, relu) in [(false, false), (true, true)] {
                let pw = Pw16::nueva(cin, &pesos, con_sesgo.then_some(&sesgo[..]), con_sesgo.then_some(&escala[..]), relu).unwrap();
                for n in [1usize, 2, 3, 5, 6, 7, 8, 13] {
                    for extra in [0usize, 32] {
                        for lado in LADOS {
                            caso(format!("conv1x1_c16 {isa:?} cin{cin} n{n} +{extra} {lado:?}"));
                            let cbs = n * 16 + extra;
                            let e = aleatorio((nbi - 1) * cbs + n * 16, 8, lado);
                            let mut r = vec![0.0f32; n * 16];
                            escalar(|| pw.ejecutar_ventana(n, &e, cbs, &mut r)).unwrap();
                            let mut s = Guardado::lleno(n * 16, lado, f32::NAN);
                            con_isa(isa, || pw.ejecutar_ventana(n, &e, cbs, &mut s)).unwrap();
                            cerca(&s, &r, 1e-5, "conv1x1_c16");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn cabeza_con_guardas() {
    let w2 = datos(64, 9);
    for isa in isas_simd() {
        for nf in [1usize, 2, 3] {
            for w4 in [1usize, 2, 3, 5] {
                for lado in LADOS {
                    let plano = nf * w4 * 16;
                    caso(format!("sigmoide_reparto {isa:?} nf{nf} w4{w4} {lado:?}"));
                    let t: Vec<Guardado<f32>> = (0..4).map(|i| aleatorio(plano, 10 + i, lado)).collect();
                    let t2 = [&t[0][..], &t[1][..], &t[2][..], &t[3][..]];
                    let mut r = vec![0.0f32; nf * 16 * w4];
                    escalar(|| sigmoide_reparto(t2, 0.1, nf, w4, &mut r)).unwrap();
                    let mut m = Guardado::lleno(r.len(), lado, f32::NAN);
                    con_isa(isa, || sigmoide_reparto(t2, 0.1, nf, w4, &mut m)).unwrap();
                    cerca(&m, &r, 1e-5, "sigmoide_reparto");
                    for extra in [0usize, 16] {
                        caso(format!("t2_sigmoide {isa:?} nf{nf} w4{w4} +{extra} {lado:?}"));
                        let cbs1 = plano + extra;
                        let t1 = aleatorio(3 * cbs1 + plano, 14, lado);
                        let mut r = vec![0.0f32; nf * 16 * w4];
                        escalar(|| t2_sigmoide(&t1, cbs1, &w2, 0.1, nf, w4, &mut r)).unwrap();
                        let mut m = Guardado::lleno(r.len(), lado, f32::NAN);
                        con_isa(isa, || t2_sigmoide(&t1, cbs1, &w2, 0.1, nf, w4, &mut m)).unwrap();
                        cerca(&m, &r, 1e-5, "t2_sigmoide");
                    }
                }
            }
        }
    }
}

#[test]
fn conversion_bf16_de_bancos_con_guardas() {
    if !con_isa(Isa::Avx512, hay_bf16) {
        return;
    }
    for plano in [16usize, 32, 48, 4096 + 16] {
        for nci in [1usize, 3] {
            for lado in LADOS {
                caso(format!("convierte_entrada_banco plano{plano} nci{nci} {lado:?}"));
                let e = aleatorio(nci * plano, 15, lado);
                con_isa(Isa::Avx512, || convierte_entrada_banco(&e, nci, plano));
            }
        }
    }
}

#[test]
fn conversion_bf16_de_bancos_rechaza_plano_que_no_es_multiplo_de_16() {
    // Antes la cola cargaba 16 floats y guardaba 16 bf16 aunque quedaran menos: con `plano = 1` leía 15 floats más
    // allá de `inp` (violación de acceso con página de guarda). Ahora es un pánico antes del `unsafe`.
    if !con_isa(Isa::Avx512, hay_bf16) {
        return;
    }
    for (plano, nci) in [(1usize, 1usize), (17, 2), (1 << 62, 4)] {
        let e = Guardado::lleno(nci.saturating_mul(plano).min(64), Lado::Final, 1.0f32);
        caso(format!("convierte_entrada_banco plano{plano} nci{nci} (debe ser pánico)"));
        let r = std::panic::catch_unwind(|| con_isa(Isa::Avx512, || convierte_entrada_banco(&e, nci, plano)));
        assert!(r.is_err(), "plano {plano} nci {nci} debía rechazarse");
    }
}

#[test]
fn conv1x1_c16_con_canales_que_desbordan_es_error() {
    // 16·cin envolvía a 16: los pesos de 16 floats pasaban el chequeo y el empaquetado entraba en pánico por índice.
    assert!(Pw16::nueva((1 << 60) + 1, &[0.0; 16], None, None, false).is_err());
}

#[test]
fn geom_con_relleno_paso_o_dilatacion_enormes_es_error() {
    // El cargador admite rellenos y pasos de hasta `i64::MAX`; `salida_dil` saturaba y los aceptaba, y los núcleos
    // rehacían `w + pl` o `(oy·sh + ky) as isize − pt` sin comprobar (pánico con `overflow-checks`, como en el fuzz).
    let base = Geom { cin: 16, cout: 16, kh: 3, kw: 3, sh: 1, sw: 1, pt: 1, pl: 1, pb: 1, pr: 1 };
    assert_eq!(base.salida(8, 8), Ok((8, 8)));
    let m = i64::MAX as usize;
    for g in [Geom { pt: m, ..base }, Geom { pr: m, ..base }, Geom { sh: m, ..base }, Geom { sw: m, ..base }] {
        assert!(g.salida(8, 8).is_err(), "{g:?}");
    }
    assert!(base.salida_dil(8, 8, (m, 1)).is_err());
    assert!(base.salida(usize::MAX, 8).is_err());
}

/// ASan no ve `_mm512_stream_si512` (es `asm!`), así que el acceso real a memoria de la copia no temporal
/// solo se comprueba aquí, en hardware. Con la guarda al final el destino queda alineado a 64 solo si su largo es múltiplo
/// de 64; un largo sin múltiplo va con la guarda al inicio y recorre la cola.
#[test]
fn copia_no_temporal_con_guardas() {
    const MIB: usize = 1 << 20;
    let casos = [(MIB, Lado::Final), (4 * MIB, Lado::Final), (4 * MIB + 64, Lado::Final), (5 * MIB + 4096, Lado::Final)];
    let casos = casos.into_iter().chain([(MIB, Lado::Inicio), (4 * MIB, Lado::Inicio), (4 * MIB + 7, Lado::Inicio)]);
    for (n, lado) in casos {
        let src: Vec<u8> = (0..n).map(|i| ((i >> 6) ^ i) as u8).collect();
        let s = Guardado::desde(&src, lado);
        for isa in isas_simd() {
            for hilos in [1usize, 4] {
                for modo in [Modo::ParaleloNt, Modo::Auto] {
                    caso(format!("copiar {isa:?} {n} bytes {lado:?} {hilos} hilos {modo:?}"));
                    let mut d = Guardado::lleno(n, lado, 0u8);
                    assert_eq!(d.as_ptr() as usize % 64, 0, "el destino debe entrar por el camino no temporal");
                    con_isa(isa, || copiar(&mut d, &s, hilos, modo));
                    assert!(d[..] == src[..], "copia distinta: {n} bytes {lado:?}");
                }
            }
        }
    }
}
