//! prototipo de ejecución en profundidad de un tramo del rec (4 x [dw 5x5 -> 1x1 240->240], pasos 13-20) por
//! teselas de columnas con acarreo por capa, contra capa por capa. Pesos sintéticos (el tiempo no depende de los valores).
//!   prototipo_tramo_en_profundidad <hilos> <ancho_columnas> <rondas> <lineas_por_hilo> <tc>...   (tc = 0: capa por capa)
//! Los pesos están compartidos entre hilos (como en el plan); cada hilo tiene sus propios búferes.
use rutinas::{Activacion, ConvDensa, Depthwise, Formato, Geom, Params, tam_c16};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const C: usize = 240;
const H: usize = 12;
const ETAPAS: usize = 4;
const NB: usize = C.div_ceil(16);

fn alea(s: &mut u64) -> f32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    ((*s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

struct Etapa {
    dw_cc: Depthwise,
    dw_t: Depthwise,
    conv: ConvDensa,
}

fn crear(bf16: bool) -> Vec<Etapa> {
    let mut s = 0x1234_5678_9ABC_DEF1u64;
    (0..ETAPAS)
        .map(|_| {
            let pdw = Params {
                pesos: (0..C * 25).map(|_| alea(&mut s) * 0.08).collect(),
                sesgo: Some((0..C).map(|_| alea(&mut s) * 0.1).collect()),
                escala: None,
                desplazamiento: None,
                activacion: Activacion::Ninguna,
                residual_antes: false,
            };
            let g = |pl: usize| Geom { cin: C, cout: C, kh: 5, kw: 5, sh: 1, sw: 1, pt: 2, pl, pb: 2, pr: pl };
            let g1 = Geom { cin: C, cout: C, kh: 1, kw: 1, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 };
            let p1 = Params {
                pesos: (0..C * C).map(|_| alea(&mut s) * 0.06).collect(),
                sesgo: Some((0..C).map(|_| alea(&mut s) * 0.1).collect()),
                escala: None,
                desplazamiento: None,
                activacion: Activacion::HardSwish,
                residual_antes: false,
            };
            let mut conv = ConvDensa::nueva(g1, Formato::Nchwc16, p1).unwrap();
            if bf16 {
                conv = conv.con_bf16().unwrap();
            }
            Etapa { dw_cc: Depthwise::nueva(g(2), pdw.clone()).unwrap(), dw_t: Depthwise::nueva(g(0), pdw).unwrap(), conv }
        })
        .collect()
}

fn copiar_cols(dst: &mut [f32], dw: usize, d0: usize, src: &[f32], sw: usize, s0: usize, n: usize) {
    for b in 0..NB {
        for r in 0..H {
            let d = ((b * H + r) * dw + d0) * 16;
            let s = ((b * H + r) * sw + s0) * 16;
            dst[d..d + n * 16].copy_from_slice(&src[s..s + n * 16]);
        }
    }
}

fn poner_cero(buf: &mut [f32], w: usize, k0: usize, k1: usize) {
    if k1 <= k0 {
        return;
    }
    for b in 0..NB {
        for r in 0..H {
            let d = ((b * H + r) * w) * 16;
            buf[d + k0 * 16..d + k1 * 16].fill(0.0);
        }
    }
}

struct Hilo {
    a: Vec<f32>,
    b: Vec<f32>,
    ventana: Vec<f32>,
    dwo: Vec<f32>,
    cvo: Vec<f32>,
    cur: Vec<f32>,
    acarreo: Vec<Vec<f32>>,
}

impl Hilo {
    fn nuevo(wc: usize, tc: usize) -> Hilo {
        let n = tam_c16(C, H, wc);
        let t = |w: usize| vec![0.0f32; tam_c16(C, H, w)];
        Hilo { a: vec![0.0; n], b: vec![0.0; n], ventana: t(tc + 4), dwo: t(tc), cvo: t(tc), cur: t(tc), acarreo: (0..ETAPAS).map(|_| t(4)).collect() }
    }
}

/// Capa por capa: el resultado queda en `h.b`.
fn capa_por_capa(et: &[Etapa], x: &[f32], wc: usize, h: &mut Hilo) {
    for (i, e) in et.iter().enumerate() {
        if i == 0 {
            e.dw_cc.ejecutar(H, wc, x, &mut h.a, None).unwrap();
        } else {
            e.dw_cc.ejecutar(H, wc, &h.b, &mut h.a, None).unwrap();
        }
        e.conv.ejecutar(H, wc, &h.a, &mut h.b, None).unwrap();
    }
}

/// En profundidad por teselas de `tc` columnas; el resultado queda en `h.b`.
fn profundidad(et: &[Etapa], x: &[f32], wc: usize, tc: usize, h: &mut Hilo) {
    let ntiles = (wc + 2 * ETAPAS).div_ceil(tc);
    for a in h.acarreo.iter_mut() {
        a.fill(0.0);
    }
    for j in 0..ntiles {
        let m0 = j * tc;
        let n = wc.saturating_sub(m0).min(tc);
        if n > 0 {
            copiar_cols(&mut h.cur, tc, 0, x, wc, m0, n);
        }
        poner_cero(&mut h.cur, tc, n, tc);
        for (s, e) in et.iter().enumerate() {
            copiar_cols(&mut h.ventana, tc + 4, 0, &h.acarreo[s], 4, 0, 4);
            copiar_cols(&mut h.ventana, tc + 4, 4, &h.cur, tc, 0, tc);
            copiar_cols(&mut h.acarreo[s], 4, 0, &h.ventana, tc + 4, tc, 4);
            e.dw_t.ejecutar(H, tc + 4, &h.ventana, &mut h.dwo, None).unwrap();
            let desp = 2 * (s + 1);
            enmascarar(&mut h.dwo, tc, m0, desp, wc);
            e.conv.ejecutar(H, tc, &h.dwo, &mut h.cvo, None).unwrap();
            enmascarar(&mut h.cvo, tc, m0, desp, wc);
            std::mem::swap(&mut h.cur, &mut h.cvo);
        }
        let off = 2 * ETAPAS;
        for k in 0..tc {
            let c = (m0 + k) as isize - off as isize;
            if c >= 0 && (c as usize) < wc {
                copiar_cols(&mut h.b, wc, c as usize, &h.cur, tc, k, 1);
            }
        }
    }
}

/// Columna verdadera de la posición k: m0 + k - desp; lo que cae fuera de 0..wc se pone a cero (es relleno, no dato).
fn enmascarar(buf: &mut [f32], tc: usize, m0: usize, desp: usize, wc: usize) {
    let ini = desp.saturating_sub(m0).min(tc);
    let fin = (wc + desp).saturating_sub(m0).min(tc);
    poner_cero(buf, tc, 0, ini);
    poner_cero(buf, tc, fin, tc);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (nh, wc, rondas, lineas): (usize, usize, usize, usize) = (a[1].parse().unwrap(), a[2].parse().unwrap(), a[3].parse().unwrap(), a[4].parse().unwrap());
    let tcs: Vec<usize> = a[5..].iter().map(|s| s.parse().unwrap()).collect();
    let bf16 = entorno::var("PRECISION").map(|v| v == "bf16").unwrap_or(false);
    let et = crear(bf16);
    let mut s = 99u64;
    let x: Vec<f32> = (0..tam_c16(C, H, wc)).map(|_| alea(&mut s)).collect();
    for &tc in tcs.iter().filter(|&&t| t > 0) {
        let (mut h1, mut h2) = (Hilo::nuevo(wc, tc), Hilo::nuevo(wc, tc));
        capa_por_capa(&et, &x, wc, &mut h1);
        profundidad(&et, &x, wc, tc, &mut h2);
        let (mut dmax, mut vmax) = (0f32, 0f32);
        for (p, q) in h1.b.iter().zip(&h2.b) {
            dmax = dmax.max((p - q).abs());
            vmax = vmax.max(p.abs());
        }
        println!("VERIF tc={tc}: max|dif|={dmax:.3e} max|ref|={vmax:.3e} relativo={:.2e}", dmax / vmax.max(1e-30));
    }
    let mut res: Vec<Vec<f64>> = vec![Vec::new(); tcs.len()];
    for _ in 0..=rondas {
        for (ci, &tc) in tcs.iter().enumerate() {
            let listo = AtomicUsize::new(0);
            let t0 = std::sync::OnceLock::new();
            let fines: Vec<Instant> = std::thread::scope(|sc| {
                let hs: Vec<_> = (0..nh)
                    .map(|_| {
                        let (et, x, listo, t0) = (&et, &x, &listo, &t0);
                        sc.spawn(move || {
                            let mut h = Hilo::nuevo(wc, tc.max(1));
                            let correr = |h: &mut Hilo| {
                                if tc == 0 {
                                    capa_por_capa(et, x, wc, h)
                                } else {
                                    profundidad(et, x, wc, tc, h)
                                }
                            };
                            correr(&mut h);
                            listo.fetch_add(1, Ordering::AcqRel);
                            while listo.load(Ordering::Acquire) < nh {
                                std::hint::spin_loop();
                            }
                            let _ = t0.get_or_init(Instant::now);
                            for _ in 0..lineas {
                                correr(&mut h);
                            }
                            Instant::now()
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let dur = fines.iter().max().unwrap().duration_since(*t0.get().unwrap()).as_secs_f64();
            res[ci].push(dur / lineas as f64 * 1e3);
        }
    }
    for (ci, &tc) in tcs.iter().enumerate() {
        let mut v = res[ci][1..].to_vec();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = v[v.len() / 2];
        let gf = 2.0 * (C * C * H * wc * ETAPAS) as f64 / (med * 1e-3) / 1e9;
        println!("RES hilos={nh} wc={wc} tc={tc}: mediana {med:.3} ms/linea por hilo ({gf:.0} GFLOP/s de 1x1 por hilo)  min {:.3}", v[0]);
    }
}
