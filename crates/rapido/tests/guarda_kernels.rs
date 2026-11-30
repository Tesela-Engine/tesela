//! los núcleos del rec (`rapido::kernels`, rutas AVX-512 y AVX2) con entradas, salidas, pesos y
//! `aux` en búferes con página de guarda del largo exacto, en geometrías de borde (1, 15, 16, 17, colas de canal de 1 a
//! 16, ventanas iguales a la imagen, pasos mayores que la imagen) y en cada ISA SIMD, contra la ruta escalar.
// El mismo arnés de guardas que `rutinas` (un solo archivo para que no diverjan).
#[path = "../../rutinas/tests/guarda/mod.rs"]
mod guarda;
use guarda::*;
use rapido::kernels::*;
use rutinas::{Isa, con_isa};

const B: usize = 16;

fn g(n: usize, semilla: u64, lado: Lado) -> Guardado<f32> {
    aleatorio(n, semilla, lado)
}

#[test]
fn afin_swish_gap_con_guardas() {
    for isa in isas_simd() {
        let mut casos = 0;
        for nb in [1usize, 2, 3] {
            for hw in [1usize, 2, 3, 4, 5, 7, 8, 9, 17] {
                for lado in LADOS {
                    caso(format!("afin {isa:?} nb{nb} hw{hw} {lado:?}"));
                    let (a, bb) = (g(nb * B, 1, lado), g(nb * B, 2, lado));
                    let mut buf = g(nb * hw * B, 3, lado);
                    let mut r = buf.to_vec();
                    con_isa(isa, || afin(&mut buf, nb, hw, &a, &bb));
                    afin_esc(&mut r, nb, hw, &a, &bb);
                    cerca(&buf, &r, 1e-6, &format!("afin {isa:?} nb{nb} hw{hw}"));

                    caso(format!("gap {isa:?} nb{nb} hw{hw} {lado:?}"));
                    let e = g(nb * hw * B, 4, lado);
                    let mut s = Guardado::lleno(nb * B, lado, f32::NAN);
                    con_isa(isa, || gap(&e, nb, hw, &mut s));
                    let mut r = vec![f32::NAN; nb * B];
                    con_isa(Isa::Escalar, || gap(&e, nb, hw, &mut r));
                    cerca(&s, &r, 1e-6, &format!("gap {isa:?} nb{nb} hw{hw}"));
                    casos += 2;
                }
            }
        }
        for n in [0usize, 1, 2, 7, 15, 16, 17, 31, 32, 33, 100] {
            for lado in LADOS {
                caso(format!("swish {isa:?} n{n} {lado:?}"));
                let mut buf: Guardado<f32> = Guardado::desde(&datos(n, 5).iter().map(|v| v * 30.0).collect::<Vec<_>>(), lado);
                let mut r = buf.to_vec();
                con_isa(isa, || swish(&mut buf));
                swish_esc(&mut r);
                cerca(&buf, &r, 1e-6, &format!("swish {isa:?} n{n}"));
                casos += 1;
            }
        }
        eprintln!("afin_swish_gap_con_guardas {isa:?}: {casos} casos");
    }
}

#[test]
fn avgpool_con_guardas() {
    for isa in isas_simd() {
        let mut casos = 0;
        for nb in [1usize, 2] {
            for h in [1usize, 2, 3, 5] {
                for w in [1usize, 2, 3, 8] {
                    for kh in [1, 2, h].into_iter().filter(|&k| k <= h) {
                        for kw in [1, 3, w].into_iter().filter(|&k| k <= w) {
                            for (sh, sw) in [(1usize, 1usize), (2, 3), (h + 1, w + 1)] {
                                for lado in LADOS {
                                    let (oh, ow) = ((h - kh) / sh + 1, (w - kw) / sw + 1);
                                    caso(format!("avgpool {isa:?} nb{nb} {h}x{w} k{kh}x{kw} s{sh}x{sw} {lado:?}"));
                                    let e = g(nb * h * w * B, 6, lado);
                                    let mut s = Guardado::lleno(nb * oh * ow * B, lado, f32::NAN);
                                    con_isa(isa, || avgpool(&e, nb, h, w, kh, kw, sh, sw, &mut s));
                                    let mut r = vec![f32::NAN; s.len()];
                                    con_isa(Isa::Escalar, || avgpool(&e, nb, h, w, kh, kw, sh, sw, &mut r));
                                    cerca(&s, &r, 1e-6, &format!("avgpool {isa:?} {h}x{w} k{kh}x{kw} s{sh}x{sw}"));
                                    casos += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        eprintln!("avgpool_con_guardas {isa:?}: {casos} casos");
    }
}

#[test]
fn layernorm_y_softmax_salida_con_guardas() {
    for isa in isas_simd() {
        let mut casos = 0;
        for nb in [1usize, 2, 3] {
            for t in [1usize, 2, 5, 17] {
                for c in [(nb - 1) * B + 1, (nb - 1) * B + 7, nb * B - 1, nb * B] {
                    for lado in LADOS {
                        caso(format!("layernorm {isa:?} nb{nb} t{t} c{c} {lado:?}"));
                        let e = g(nb * t * B, 7, lado);
                        let (ga, be) = (g(nb * B, 8, lado), g(nb * B, 9, lado));
                        let mut s = Guardado::lleno(nb * t * B, lado, f32::NAN);
                        con_isa(isa, || layernorm(&e, &mut s, nb, t, c, &ga, &be, 1e-5));
                        let mut r = vec![f32::NAN; s.len()];
                        layernorm_esc(&e, &mut r, nb, t, c, &ga, &be, 1e-5);
                        cerca(&s, &r, 1e-5, &format!("layernorm {isa:?} nb{nb} t{t} c{c}"));

                        caso(format!("softmax_salida {isa:?} nb{nb} t{t} v{c} {lado:?}"));
                        let mut aux = Guardado::lleno(nb * B, lado, f32::NAN);
                        let mut s = Guardado::lleno(t * c, lado, f32::NAN);
                        con_isa(isa, || softmax_salida(&e, &mut s, nb, t, c, &mut aux));
                        let (mut r, mut aux2) = (vec![f32::NAN; t * c], vec![0.0f32; nb * B]);
                        con_isa(Isa::Escalar, || softmax_salida(&e, &mut r, nb, t, c, &mut aux2));
                        cerca(&s, &r, 1e-6, &format!("softmax_salida {isa:?} nb{nb} t{t} v{c}"));
                        casos += 2;
                    }
                }
            }
        }
        eprintln!("layernorm_y_softmax_salida_con_guardas {isa:?}: {casos} casos");
    }
}

#[test]
fn atencion_con_guardas() {
    for isa in isas_simd() {
        let mut casos = 0;
        for t in [1usize, 2, 3, 4, 5, 15, 16, 17, 33] {
            for heads in [1usize, 2] {
                for dim in [1usize, 7, 16] {
                    for lado in LADOS {
                        caso(format!("atencion {isa:?} t{t} heads{heads} dim{dim} {lado:?}"));
                        let qkv = g(3 * heads * t * B, 10, lado);
                        let mut s = Guardado::lleno(heads * t * B, lado, f32::NAN);
                        let mut aux = Guardado::lleno(aux_atencion(t), lado, f32::NAN);
                        con_isa(isa, || atencion(&qkv, &mut s, t, heads, dim, 0.3, &mut aux));
                        let mut r = vec![f32::NAN; s.len()];
                        atencion_esc(&qkv, &mut r, t, heads, dim, 0.3);
                        cerca(&s, &r, 1e-5, &format!("atencion {isa:?} t{t} heads{heads} dim{dim}"));
                        casos += 1;
                    }
                }
            }
        }
        eprintln!("atencion_con_guardas {isa:?}: {casos} casos");
    }
}

/// H2 repetido en `softmax_salida`: `aux.len() >= nb * B` y `nb * B - B` sin comprobar (con t = 0 pasaba un `nb`
/// absurdo). Ahora el chequeo usa `prod` y falla antes del núcleo.
#[test]
#[should_panic]
fn softmax_salida_nb_que_desborda() {
    softmax_salida(&[], &mut [], (1 << 60) + 1, 0, 1, &mut [0.0; 16]);
}
