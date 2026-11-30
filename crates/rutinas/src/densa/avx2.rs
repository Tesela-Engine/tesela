//! Camino AVX2+FMA de la convolución densa: mismo empaquetado y mismos epílogos, mosaicos de 12 acumuladores ymm.
#![allow(unsafe_op_in_unsafe_fn, clippy::too_many_arguments, clippy::needless_range_loop)]
use super::*;

/// Dos bloques de salida por mosaico (3 píxeles) en vez de uno (6 píxeles): se decide midiendo.
const NB2: bool = false;
use crate::avx2::*;

impl ConvDensa {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn ejecutar_avx2_r(&self, h: usize, w: usize, oh: usize, ow: usize, inp: *const f32, cbs_in: usize, out: *mut f32, cbs_out: usize, res: *const f32, cbs_res: usize, rg: &Rango) {
        // INT8 solo llega con Rango::TODO: `ejecutar_par` no reparte capas con `q8`.
        if self.q8.is_some() {
            return self.ejecutar_int8_avx2(h, w, inp, cbs_in, out, cbs_out, res, cbs_res);
        }
        let (dh, dw) = self.dil;
        let ekw = dw * (self.g.kw - 1) + 1;
        let g = &self.g;
        let bf = false;
        let plano_1x1 = g.kh == 1 && g.kw == 1 && g.sh == 1 && g.sw == 1 && g.pt + g.pl + g.pb + g.pr == 0;
        // 1x1 liso: una sola "fila" de h*w píxeles.
        let (hh, ww, oh, ow) = if plano_1x1 { (1, h * w, 1, h * w) } else { (h, w, oh, ow) };
        let (pu, k) = match self.fmt {
            Formato::Nchwc16 => (16usize, K { act: self.p.activacion, antes: self.p.residual_antes, ncb: bloques(g.cin), nj: 16, cbs: cbs_in, cls: 1, ps: g.sw * 16, post: self.posoff(), bf }),
            Formato::Nchw => (1usize, K { act: self.p.activacion, antes: self.p.residual_antes, ncb: g.cin, nj: 1, cbs: cbs_in, cls: 0, ps: g.sw, post: self.posoff(), bf: false }),
        };
        let ncob = bloques(g.cout);
        let panel = g.kh * g.kw * self.cieff * BLOQUE;
        let lo = g.pl.div_ceil(g.sw).min(ow);
        let hi = if ww + g.pl >= ekw { ((ww + g.pl - ekw) / g.sw + 1).min(ow) } else { 0 };
        let (lo, hi) = if lo < hi { (lo, hi) } else { (ow, ow) };
        let mut taps: Vec<Tap> = Vec::with_capacity(g.kh * g.kw);
        // tomas de UN píxel de borde (a lo sumo kh*kw, acotado por los pesos); se generan por píxel, no por fila
        let mut bt: Vec<Tap> = Vec::with_capacity(g.kh * g.kw);
        for oy in rg.oy0..rg.oy1.min(oh) {
            taps.clear();
            for ky in 0..g.kh {
                let iy = (oy * g.sh + ky * dh) as isize - g.pt as isize;
                if iy < 0 || iy >= hh as isize {
                    continue;
                }
                for kx in 0..g.kw {
                    // sin `- pl`: va en la base del mosaico, como en AVX-512
                    taps.push(Tap { in_off: (iy * ww as isize + (kx * dw) as isize) * pu as isize, w_off: (ky * g.kw + kx) * self.cieff * BLOQUE });
                }
            }
            let mut ob = 0;
            while ob < ncob {
                let nb = if ncob - ob >= 2 && NB2 { 2 } else { 1 };
                if ob < rg.ob0 || ob >= rg.ob1 {
                    ob += nb;
                    continue;
                }
                let ptr = |base: *const f32, paso: usize, n: usize| base.add((ob + n) * paso);
                let pesos = self.pk.como_ref().as_ptr();
                let wp: [*const f32; 4] = core::array::from_fn(|n| if n < nb { pesos.add((ob + n) * panel) } else { std::ptr::null() });
                let ap: [*const f32; 4] = core::array::from_fn(|n| if n < nb { ptr(self.a16.como_ref().as_ptr(), BLOQUE, n) } else { std::ptr::null() });
                let bp: [*const f32; 4] = core::array::from_fn(|n| if n < nb { ptr(self.b16.como_ref().as_ptr(), BLOQUE, n) } else { std::ptr::null() });
                let op = |x: usize| -> [*mut f32; 4] { core::array::from_fn(|n| if n < nb { out.add((ob + n) * cbs_out + (oy * ow + x) * BLOQUE) } else { std::ptr::null_mut() }) };
                let rp = |x: usize| -> [*const f32; 4] {
                    core::array::from_fn(|n| if n < nb && !res.is_null() { res.add((ob + n) * cbs_res + (oy * ow + x) * BLOQUE) } else { std::ptr::null() })
                };
                // trozos en K: el panel de pesos de un trozo (todas las tomas × nb bloques) cabe en L1
                let ncb = k.ncb;
                let cbc = if self.fmt == Formato::Nchw { ncb } else { (PRESUPUESTO_PESOS / (g.kh * g.kw * nb * 1024)).clamp(1, ncb) };
                let nchunks = ncb.div_ceil(cbc);
                let cbc = ncb.div_ceil(nchunks);
                // interior, por segmentos de píxeles para que la entrada del segmento resida en L2
                let mut seg = lo.max(rg.x0);
                while seg < hi.min(rg.x1) {
                    let seg_fin = (seg + MC_PIXELES).min(hi.min(rg.x1));
                    for c in 0..nchunks {
                        let (cb0, cb1) = (c * cbc, ((c + 1) * cbc).min(ncb));
                        let fase = Fase { cb0, cb1, ini: c > 0, fin: c + 1 == nchunks };
                        let mut x = seg;
                        while x < seg_fin {
                            let rest = seg_fin - x;
                            let base = inp.add((x * g.sw - g.pl) * pu);
                            let usado = if nb == 2 {
                                let m = [3, 2, 1].into_iter().find(|&m| m <= rest).unwrap_or(1);
                                match m {
                                    3 => micro::<3, 2>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                    2 => micro::<2, 2>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                    _ => micro::<1, 2>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                }
                                m
                            } else {
                                let m = [6, 4, 2, 1].into_iter().find(|&m| m <= rest).unwrap_or(1);
                                match m {
                                    6 => micro::<6, 1>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                    4 => micro::<4, 1>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                    2 => micro::<2, 1>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                    _ => micro::<1, 1>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                }
                                m
                            };
                            x += usado;
                        }
                    }
                    seg = seg_fin;
                }
                // bordes: de uno en uno, con solo las tomas válidas
                for x in (0..lo).chain(hi..ow).filter(|&x| x >= rg.x0 && x < rg.x1) {
                    bt.clear();
                    for ky in 0..g.kh {
                        let iy = (oy * g.sh + ky * dh) as isize - g.pt as isize;
                        if iy < 0 || iy >= hh as isize {
                            continue;
                        }
                        for kx in 0..g.kw {
                            let ix = (x * g.sw + kx * dw) as isize - g.pl as isize;
                            if ix < 0 || ix >= ww as isize {
                                continue;
                            }
                            bt.push(Tap { in_off: (iy * ww as isize + ix) * pu as isize, w_off: (ky * g.kw + kx) * self.cieff * BLOQUE });
                        }
                    }
                    let t = &bt[..];
                    for c in 0..nchunks {
                        let (cb0, cb1) = (c * cbc, ((c + 1) * cbc).min(ncb));
                        let fase = Fase { cb0, cb1, ini: c > 0, fin: c + 1 == nchunks };
                        match nb {
                            2 => micro::<1, 2>(&k, &fase, inp, t, wp, ap, bp, op(x), rp(x)),
                            _ => micro::<1, 1>(&k, &fase, inp, t, wp, ap, bp, op(x), rp(x)),
                        }
                    }
                }
                ob += nb;
            }
        }
    }
}

/// Microkernel: MR píxeles × NB (1, 2 o 4) bloques de 16 canales de salida, sobre el trozo de K `fase`. Los
/// acumuladores van en arreglos separados con índices constantes para que LLVM los mantenga en registros.
/// SAFETY: `inp + tap.in_off + (m*ps + canal*..)` y `wp[n] + tap.w_off + ci*16` deben ser legibles para todo tap,
/// píxel m < MR y canal del trozo; `out[n]`/`res[n]` (n < NB) deben admitir MR vectores de 16 f32 consecutivos.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
unsafe fn micro<const MR: usize, const NB: usize>(
    k: &K,
    fase: &Fase,
    inp: *const f32,
    taps: &[Tap],
    wp: [*const f32; 4],
    a: [*const f32; 4],
    b: [*const f32; 4],
    out: [*mut f32; 4],
    res: [*const f32; 4],
) {
    let z = v_setzero_ps();
    let mut acc0 = [z; MR];
    let mut acc1 = [z; MR];
    let mut acc2 = [z; MR];
    let mut acc3 = [z; MR];
    for t in taps {
        let ibase = inp.offset(t.in_off);
        let mut w0 = wp[0].add(t.w_off + fase.cb0 * 256);
        let mut w1 = if NB >= 2 { wp[1].add(t.w_off + fase.cb0 * 256) } else { w0 };
        let mut w2 = if NB >= 3 { wp[2].add(t.w_off + fase.cb0 * 256) } else { w0 };
        let mut w3 = if NB == 4 { wp[3].add(t.w_off + fase.cb0 * 256) } else { w0 };
        for cb in fase.cb0..fase.cb1 {
            let ib = ibase.add(cb * k.cbs);
            for j in 0..k.nj {
                let ip = ib.add(j * k.cls);
                let wv0 = v_loadu_ps(w0);
                w0 = w0.add(BLOQUE);
                if NB == 3 {
                    let wv1 = v_loadu_ps(w1);
                    let wv2 = v_loadu_ps(w2);
                    w1 = w1.add(BLOQUE);
                    w2 = w2.add(BLOQUE);
                    for m in 0..MR {
                        let bc = v_set1_ps(*ip.add(m * k.ps));
                        acc0[m] = v_fmadd_ps(bc, wv0, acc0[m]);
                        acc1[m] = v_fmadd_ps(bc, wv1, acc1[m]);
                        acc2[m] = v_fmadd_ps(bc, wv2, acc2[m]);
                    }
                } else if NB == 4 {
                    let wv1 = v_loadu_ps(w1);
                    let wv2 = v_loadu_ps(w2);
                    let wv3 = v_loadu_ps(w3);
                    w1 = w1.add(BLOQUE);
                    w2 = w2.add(BLOQUE);
                    w3 = w3.add(BLOQUE);
                    for m in 0..MR {
                        let bc = v_set1_ps(*ip.add(m * k.ps));
                        acc0[m] = v_fmadd_ps(bc, wv0, acc0[m]);
                        acc1[m] = v_fmadd_ps(bc, wv1, acc1[m]);
                        acc2[m] = v_fmadd_ps(bc, wv2, acc2[m]);
                        acc3[m] = v_fmadd_ps(bc, wv3, acc3[m]);
                    }
                } else if NB == 2 {
                    let wv1 = v_loadu_ps(w1);
                    w1 = w1.add(BLOQUE);
                    for m in 0..MR {
                        let bc = v_set1_ps(*ip.add(m * k.ps));
                        acc0[m] = v_fmadd_ps(bc, wv0, acc0[m]);
                        acc1[m] = v_fmadd_ps(bc, wv1, acc1[m]);
                    }
                } else {
                    for m in 0..MR {
                        let bc = v_set1_ps(*ip.add(m * k.ps));
                        acc0[m] = v_fmadd_ps(bc, wv0, acc0[m]);
                    }
                }
            }
        }
    }
    cola_micro2!(fase, k, out, res, a, b, MR, NB, acc0, acc1, acc2, acc3);
}

