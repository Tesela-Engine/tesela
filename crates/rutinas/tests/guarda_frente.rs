//! el frente del det (`Frente::filas_fuente` con las tres `Fuente`) con la imagen y cada destino
//! en búferes con página de guarda, en geometrías de borde (W/4 de 2 a 50, alto de 8 a 36, bandas en los bordes, de una
//! fila y vacías) y en cada ISA SIMD, contra la referencia escalar (`referencia::conv_nchw`). También `unaria_f32`,
//! `softmax_filas_f32_h` y `argmax_filas_f32` contra la ruta escalar, y los chequeos de tamaño que desbordaban.
mod guarda;
use guarda::*;
use rutinas::referencia::conv_nchw;
use rutinas::*;
use std::sync::atomic::{AtomicUsize, Ordering};

const HS: [usize; 5] = [8, 12, 16, 28, 36];
const WS: [usize; 13] = [8, 16, 24, 32, 40, 56, 64, 72, 96, 128, 136, 184, 200];
const MEDIA: [f32; 3] = [0.485, 0.456, 0.406];
const DESV: [f32; 3] = [0.229, 0.224, 0.225];

fn pesos() -> Vec<Vec<f32>> {
    [(16 * 27, 0.6), (16, 0.4), (8 * 64, 0.3), (8, 0.4), (16 * 32, 0.4), (16, 0.4), (16 * 288, 0.16), (16, 0.4)]
        .iter()
        .enumerate()
        .map(|(i, &(n, e))| datos(n, 100 + i as u64).iter().map(|v| v * e).collect())
        .collect()
}

fn frente(h: usize, w: usize, p: &[Vec<f32>]) -> Result<Frente, ErrorRutinas> {
    Frente::nuevo(h, w, &p[0], &p[1], &p[2], &p[3], &p[4], &p[5], &p[6], &p[7])
}

/// relu.3 en NCHWc16 (filas de `W/4·16`) por la referencia escalar NCHW.
fn referencia(h: usize, w: usize, x: &[f32], p: &[Vec<f32>]) -> Vec<f32> {
    let par = |w: &Vec<f32>, b: &Vec<f32>| Params { pesos: w.clone(), sesgo: Some(b.clone()), escala: None, desplazamiento: None, activacion: Activacion::Relu, residual_antes: false };
    let g = |cin, cout, k, s, pt, pl, pb, pr| Geom { cin, cout, kh: k, kw: k, sh: s, sw: s, pt, pl, pb, pr };
    let r0 = conv_nchw(&g(3, 16, 3, 2, 1, 1, 1, 1), 1, &par(&p[0], &p[1]), h, w, x, None).unwrap();
    let (h2, w2) = (h / 2, w / 2);
    let r1 = conv_nchw(&g(16, 8, 2, 1, 0, 0, 1, 1), 1, &par(&p[2], &p[3]), h2, w2, &r0, None).unwrap();
    let r2 = conv_nchw(&g(8, 16, 2, 1, 0, 0, 1, 1), 1, &par(&p[4], &p[5]), h2, w2, &r1, None).unwrap();
    let mut cat = vec![0.0f32; 32 * h2 * w2];
    for c in 0..16 {
        for y in 0..h2 {
            for xx in 0..w2 {
                let mut v = f32::NEG_INFINITY;
                for dy in 0..2 {
                    for dx in 0..2 {
                        if y + dy < h2 && xx + dx < w2 {
                            v = v.max(r0[(c * h2 + y + dy) * w2 + xx + dx]);
                        }
                    }
                }
                cat[(c * h2 + y) * w2 + xx] = v;
            }
        }
    }
    cat[16 * h2 * w2..].copy_from_slice(&r2);
    let r3 = conv_nchw(&g(32, 16, 3, 2, 1, 1, 1, 1), 1, &par(&p[6], &p[7]), h2, w2, &cat, None).unwrap();
    let (h4, w4) = (h / 4, w / 4);
    let mut c16 = vec![0.0f32; h4 * w4 * 16];
    for co in 0..16 {
        for y in 0..h4 {
            for xx in 0..w4 {
                c16[(y * w4 + xx) * 16 + co] = r3[(co * h4 + y) * w4 + xx];
            }
        }
    }
    c16
}

fn compara(x: &[f32], r: &[f32], que: &str) {
    assert_eq!(x.len(), r.len(), "{que}: largo");
    let rms = (r.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / r.len().max(1) as f64).sqrt();
    for (i, (a, b)) in x.iter().zip(r).enumerate() {
        let e = (*a as f64 - *b as f64).abs() / (b.abs() as f64 + rms);
        assert!(e < 1e-5, "{que}: i={i}: {a} vs {b} (error relativo {e:e})");
    }
}

/// Filas `o0..o1` con el destino en su propio búfer guardado (del largo exacto).
fn banda(f: &Frente, st: &mut EstadoFrente, x: Fuente<'_>, o0: usize, o1: usize, lado: Lado, que: &str) -> Vec<f32> {
    let mut d = Guardado::lleno((o1 - o0) * f.ancho_s4() * 16, lado, f32::NAN);
    caso(format!("{que} filas {o0}..{o1} destino {lado:?}"));
    f.filas_fuente(st, x, o0, o1, &mut d).expect("filas_fuente");
    d.to_vec()
}

/// Por trozos irregulares con un solo estado, como las franjas.
fn por_trozos(f: &Frente, x: Fuente<'_>, h4: usize, lado: Lado, que: &str) -> Vec<f32> {
    let mut st = f.estado();
    let (mut r, mut i, mut todo) = (0, 0, Vec::new());
    while r < h4 {
        let r1 = (r + [1usize, 3, 2, 5, 7][i % 5]).min(h4);
        todo.extend(banda(f, &mut st, x, r, r1, lado, que));
        r = r1;
        i += 1;
    }
    todo
}

fn img_u8(n: usize, semilla: u64) -> Vec<u8> {
    datos(n, semilla).iter().map(|v| ((v + 0.5) * 256.0) as u8).collect()
}

/// La imagen u8 (BGR HWC o gris) normalizada a NCHW f32 con las mismas operaciones que el frente.
fn normaliza(img: &[u8], gris: bool, h: usize, w: usize) -> Vec<f32> {
    let mut x = vec![0.0f32; 3 * h * w];
    for c in 0..3 {
        for p in 0..h * w {
            let v = if gris { img[p] } else { img[3 * p + c] } as f32;
            x[c * h * w + p] = ((v / 255.0f32) - MEDIA[c]) / DESV[c];
        }
    }
    x
}

fn caso_frente(isa: Isa, h: usize, w: usize, lado: Lado, p: &[Vec<f32>]) -> usize {
    let f = frente(h, w, p).expect("frente");
    let (h4, que) = (h / 4, format!("frente {isa:?} {h}x{w} imagen {lado:?}"));
    let x = aleatorio(3 * h * w, (h * 1000 + w) as u64, lado);
    let refe = referencia(h, w, &x, p);
    let fx = Fuente::F32(&x);
    let todo = por_trozos(&f, fx, h4, lado, &que);
    compara(&todo, &refe, &que);
    let fila = f.ancho_s4() * 16;
    let mut st = f.estado();
    // bandas que arrancan a mitad, la última fila sola y una banda vacía, con estado sucio reiniciado
    for (a, b) in [(h4 / 2, h4), (h4 - 1, h4), (0, 1), (h4 / 2, h4 / 2), (h4, h4)] {
        st.reiniciar();
        let d = banda(&f, &mut st, fx, a, b, lado, &que);
        assert_eq!(d, todo[a * fila..b * fila], "{que}: banda {a}..{b}");
    }
    // u8 BGR y gris: mismos bits que su imagen normalizada en f32
    for gris in [false, true] {
        let raw = img_u8(if gris { h * w } else { 3 * h * w }, (h * 7 + w) as u64);
        let img = Guardado::desde(&raw, lado);
        let fu = if gris { Fuente::Gris { img: &img, media: MEDIA, desv: DESV } } else { Fuente::U8 { img: &img, media: MEDIA, desv: DESV } };
        let xn = normaliza(&raw, gris, h, w);
        let que = format!("{que} {}", if gris { "gris" } else { "u8" });
        let du = por_trozos(&f, fu, h4, lado, &que);
        let df = por_trozos(&f, Fuente::F32(&xn), h4, lado, &que);
        assert!(du.iter().zip(&df).all(|(a, b)| a.to_bits() == b.to_bits()), "{que}: u8 distinto de f32");
        st.reiniciar();
        let d = banda(&f, &mut st, fu, h4 - 1, h4, lado, &que);
        assert_eq!(d, du[(h4 - 1) * fila..], "{que}: última fila");
    }
    1
}

#[test]
fn frente_con_guardas() {
    let p = pesos();
    for isa in isas_simd() {
        let mut n = 0;
        for &h in &HS {
            for &w in &WS {
                for lado in LADOS {
                    n += con_isa(isa, || caso_frente(isa, h, w, lado, &p));
                }
            }
        }
        eprintln!("frente_con_guardas {isa:?}: {n} casos");
    }
}

#[test]
fn frente_varios_hilos_con_guardas() {
    let p = pesos();
    for isa in isas_simd() {
        for (h, w) in [(36usize, 200usize), (28, 56), (16, 8)] {
            let f = frente(h, w, &p).unwrap();
            let h4 = h / 4;
            let x = datos(3 * h * w, 9);
            let refe = referencia(h, w, &x, &p);
            let fila = f.ancho_s4() * 16;
            let hechos = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for t in 0..3 {
                    let (f, x, refe, hechos) = (&f, &x, &refe, &hechos);
                    s.spawn(move || {
                        con_isa(isa, || {
                            let mut st = f.estado();
                            let (a, b) = (t * h4 / 3, (t + 1) * h4 / 3);
                            let lado = LADOS[t % 2];
                            let xg = Guardado::desde(x, lado);
                            let d = banda(f, &mut st, Fuente::F32(&xg), a, b, lado, &format!("frente hilos {isa:?} {h}x{w} t{t}"));
                            compara(&d, &refe[a * fila..b * fila], &format!("hilos {isa:?} {h}x{w} t{t}"));
                            hechos.fetch_add(1, Ordering::Relaxed);
                        })
                    });
                }
            });
            assert_eq!(hechos.load(Ordering::Relaxed), 3);
        }
    }
}

/// H2 repetido: `3·h·w` y `(o1 - o0)·M·16` envolvían. Con h = 2^61 + 64 y w = 8, la imagen «mide» 1536 floats y el
/// destino de 2^59 + 1 filas, 32: el núcleo escribía la fila 1 más allá del destino.
#[test]
fn frente_dimensiones_que_desbordan() {
    let p = pesos();
    let (h, w, o1) = ((1usize << 61) + 64, 8usize, (1usize << 59) + 1);
    for isa in isas_simd() {
        for gris in [false, true] {
            caso(format!("frente desborde {isa:?} gris={gris}"));
            match frente(h, w, &p) {
                Err(_) => {}
                Ok(f) => {
                    let mut dst = Guardado::lleno(32, Lado::Final, 0.0f32);
                    let mut st = f.estado();
                    let r = if gris {
                        let img = Guardado::lleno(512, Lado::Final, 7u8);
                        con_isa(isa, || f.filas_fuente(&mut st, Fuente::Gris { img: &img, media: MEDIA, desv: DESV }, 0, o1, &mut dst))
                    } else {
                        let x = aleatorio(1536, 3, Lado::Final);
                        con_isa(isa, || f.filas(&mut st, &x, 0, o1, &mut dst))
                    };
                    assert!(r.is_err(), "{isa:?} gris={gris}: aceptó una geometría que desborda");
                }
            }
        }
    }
}

/// Un `EstadoFrente` de un frente angosto usado con uno ancho: los anillos no alcanzan.
#[test]
fn frente_estado_de_otro_ancho() {
    let p = pesos();
    let (chico, grande) = (frente(8, 8, &p).unwrap(), frente(8, 1 << 16, &p).unwrap());
    let x = aleatorio(3 * 8 * (1 << 16), 4, Lado::Final);
    for isa in isas_simd() {
        let mut st = chico.estado();
        let mut dst = Guardado::lleno(grande.ancho_s4() * 16, Lado::Final, 0.0f32);
        caso(format!("frente estado ajeno {isa:?}"));
        let r = con_isa(isa, || grande.filas(&mut st, &x, 0, 1, &mut dst));
        assert!(r.is_err(), "{isa:?}: aceptó un estado de otro ancho");
    }
}

/// Los índices de las lecturas u8 (gather) son i32: un ancho de más de (2^31 - 1)/3 los envolvería.
#[test]
fn frente_ancho_fuera_de_i32() {
    let p = pesos();
    assert!(frente(8, 1 << 30, &p).is_err());
    assert!(frente(8, 715_827_880, &p).is_ok());
}

#[test]
fn frente_filas_invertidas_o_fuera() {
    let p = pesos();
    let f = frente(16, 16, &p).unwrap();
    let x = aleatorio(3 * 16 * 16, 5, Lado::Final);
    for isa in isas_simd() {
        let mut st = f.estado();
        let mut d = Guardado::lleno(4 * 16, Lado::Final, 0.0f32);
        caso(format!("frente filas invertidas {isa:?}"));
        assert!(con_isa(isa, || f.filas(&mut st, &x, 3, 2, &mut d)).is_err());
        assert!(con_isa(isa, || f.filas(&mut st, &x, 4, 5, &mut d)).is_err());
        let mut vacio = Guardado::lleno(0, Lado::Final, 0.0f32);
        assert!(con_isa(isa, || f.filas(&mut st, &x[..10], 0, 0, &mut vacio)).is_err());
    }
}

const NS: [usize; 23] = [0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 127, 128, 129, 1000];

#[test]
fn unaria_con_guardas() {
    for isa in isas_simd() {
        let mut casos = 0;
        for u in [Unaria::Sigmoide, Unaria::Tanh, Unaria::Erf] {
            for &n in &NS {
                for (ns, nd) in [(n, n), (n, n + 3), (n + 3, n)] {
                    for lado in LADOS {
                        let src: Vec<f32> = datos(ns, n as u64).iter().map(|v| v * 16.0).collect();
                        let s = Guardado::desde(&src, lado);
                        let mut d = Guardado::lleno(nd, lado, f32::NAN);
                        caso(format!("unaria {isa:?} {u:?} src{ns} dst{nd} {lado:?}"));
                        con_isa(isa, || unaria_f32(u, &s, &mut d));
                        let mut r = vec![f32::NAN; nd];
                        con_isa(Isa::Escalar, || unaria_f32(u, &src, &mut r));
                        cerca(&d, &r, 2e-7, &format!("unaria {isa:?} {u:?} {ns}/{nd}"));
                        casos += 1;
                    }
                }
            }
        }
        eprintln!("unaria_con_guardas {isa:?}: {casos} casos");
    }
}

#[test]
fn softmax_y_argmax_con_guardas() {
    for isa in isas_simd() {
        let mut casos = 0;
        for &n in &NS[1..] {
            for filas in [1usize, 2, 5] {
                for (cola, hilos) in [(0usize, 1usize), (3, 3), (0, 3)] {
                    for lado in LADOS {
                        let src: Vec<f32> = datos(filas * n + cola, (n * 31 + filas) as u64).iter().map(|v| v * 40.0).collect();
                        let s = Guardado::desde(&src, lado);
                        let mut d = Guardado::lleno(filas * n + cola, lado, f32::NAN);
                        caso(format!("softmax {isa:?} n{n} filas{filas} cola{cola} h{hilos} {lado:?}"));
                        con_isa(isa, || softmax_filas_f32_h(&s, &mut d, n, hilos, 0));
                        let mut r = vec![f32::NAN; filas * n + cola];
                        con_isa(Isa::Escalar, || softmax_filas_f32_h(&src, &mut r, n, 1, 0));
                        cerca(&d, &r, 1e-6, &format!("softmax {isa:?} n{n} filas{filas}"));
                        for ultimo in [false, true] {
                            let ent: Vec<f32> = src.iter().map(|v| v.round()).collect();
                            let e = Guardado::desde(&ent, lado);
                            let mut o = Guardado::lleno(filas, lado, -1i64);
                            caso(format!("argmax {isa:?} n{n} filas{filas} cola{cola} ultimo={ultimo} {lado:?}"));
                            con_isa(isa, || argmax_filas_f32(&e, n, ultimo, &mut o));
                            let mut r = vec![-1i64; filas];
                            con_isa(Isa::Escalar, || argmax_filas_f32(&ent, n, ultimo, &mut r));
                            assert_eq!(&o[..], &r[..], "argmax {isa:?} n{n} filas{filas} ultimo={ultimo}");
                            let mut corto = Guardado::lleno(filas - 1, lado, -1i64);
                            con_isa(isa, || argmax_filas_f32(&e, n, ultimo, &mut corto));
                            assert_eq!(&corto[..], &r[..filas - 1]);
                        }
                        casos += 1;
                    }
                }
            }
        }
        eprintln!("softmax_y_argmax_con_guardas {isa:?}: {casos} casos");
    }
}

/// `hilos·4` envolvía a 0 y el reparto dividía por cero.
#[test]
fn softmax_hilos_enormes() {
    let src = datos(4 * 33, 8);
    let mut r = vec![0.0f32; src.len()];
    con_isa(Isa::Escalar, || softmax_filas_f32_h(&src, &mut r, 33, 1, 0));
    for isa in isas_simd() {
        for hilos in [1usize << 62, usize::MAX] {
            let mut d = Guardado::lleno(src.len(), Lado::Final, f32::NAN);
            con_isa(isa, || softmax_filas_f32_h(&src, &mut d, 33, hilos, 0));
            cerca(&d, &r, 1e-6, &format!("softmax hilos {hilos} {isa:?}"));
        }
    }
}
