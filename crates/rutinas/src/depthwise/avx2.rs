//! Camino AVX2+FMA del depthwise 3x3/5x5 (V = 2 ymm; mosaicos de hasta 6 píxeles = 12 acumuladores).
#![allow(unsafe_op_in_unsafe_fn, clippy::too_many_arguments, clippy::needless_range_loop)]
use super::*;
use crate::avx2::*;

impl Depthwise {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn ejecutar_avx2<const KW: usize>(&self, h: usize, w: usize, oh: usize, ow: usize, inp: *const f32, cbs_in: usize, out: *mut f32, cbs_out: usize, res: *const f32, cbs_res: usize, bd: &super::Banda) {
        let g = &self.g;
        let (act, antes) = (self.p.activacion, self.p.residual_antes);
        let (lo, hi, pl, i0, i1) = match bd.cols {
            Some(c) => (c.lo, c.hi, c.pl, c.i0, c.i1),
            None => {
                let lo = g.pl.div_ceil(g.sw).min(ow);
                let hi = if w + g.pl >= KW { ((w + g.pl - KW) / g.sw + 1).min(ow) } else { 0 };
                let (lo, hi) = if lo < hi { (lo, hi) } else { (ow, ow) };
                (lo, hi, g.pl, 0, w as isize)
            }
        };
        let mut filas: Vec<(isize, usize)> = Vec::with_capacity(g.kh);
        for cb in bd.cb0..bd.cb1 {
            let ib = inp.add(cb * cbs_in);
            let ob = out.add(cb * cbs_out);
            let rb = if res.is_null() { std::ptr::null() } else { res.add(cb * cbs_res) };
            let wp = self.pk.como_ref().as_ptr().add(cb * g.kh * KW * BLOQUE);
            let (av, bv) = (v_loadu_ps(self.a16.como_ref().as_ptr().add(cb * BLOQUE)), v_loadu_ps(self.b16.como_ref().as_ptr().add(cb * BLOQUE)));
            for oy in bd.y0..bd.y1 {
                filas.clear();
                for ky in 0..g.kh {
                    let iy = (oy * g.sh + ky) as isize - g.pt as isize;
                    if iy >= 0 && iy < h as isize {
                        filas.push((iy * w as isize, ky));
                    }
                }
                let orow = ob.add(oy * ow * BLOQUE);
                let rrow = if rb.is_null() { std::ptr::null() } else { rb.add(oy * ow * BLOQUE) };
                let mut x = lo;
                while x < hi {
                    let m = [6, 4, 2, 1].into_iter().find(|&m| m <= hi - x).unwrap_or(1);
                    let (o, r) = (orow.add(x * BLOQUE), if rrow.is_null() { rrow } else { rrow.add(x * BLOQUE) });
                    let args = (ib, &filas[..], wp, g.sw, pl, x, av, bv, act, antes, o, r);
                    match m {
                        6 => tile::<KW, 6>(args),
                        4 => tile::<KW, 4>(args),
                        2 => tile::<KW, 2>(args),
                        _ => tile::<KW, 1>(args),
                    }
                    x += m;
                }
                for (ini, fin) in [(0, lo), (hi, ow)] {
                    let mut x = ini;
                    while x < fin {
                        let m = (fin - x).min(2);
                        let (o, r) = (orow.add(x * BLOQUE), if rrow.is_null() { rrow } else { rrow.add(x * BLOQUE) });
                        let args = (ib, &filas[..], wp, g.sw, pl, x, (i0, i1), av, bv, act, antes, o, r);
                        match m {
                            2 => borde::<KW, 2>(args),
                            _ => borde::<KW, 1>(args),
                        }
                        x += m;
                    }
                }
            }
        }
    }
}

/// Mosaico interior de MR píxeles consecutivos desde `x`, sin comprobar bordes.
/// SAFETY: el llamador garantiza que todas las tomas (fila válida, columna x*sw+kx-pl) caen dentro de la imagen y que
/// `o`/`r` admiten MR vectores de 16 f32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn tile<const KW: usize, const MR: usize>(a: (*const f32, &[(isize, usize)], *const f32, usize, usize, usize, V, V, Activacion, bool, *mut f32, *const f32)) {
    let (ib, filas, wp, sw, pl, x, av, bv, act, antes, o, r) = a;
    let mut acc = [v_setzero_ps(); MR];
    for &(roff, ky) in filas {
        let rp = ib.offset((roff + (x * sw) as isize - pl as isize) * BLOQUE as isize);
        for kx in 0..KW {
            let wv = v_loadu_ps(wp.add((ky * KW + kx) * BLOQUE));
            for m in 0..MR {
                acc[m] = v_fmadd_ps(v_loadu_ps(rp.offset(((m * sw + kx) * BLOQUE) as isize)), wv, acc[m]);
            }
        }
    }
    cerrar_n2!(MR, acc, av, bv, act, r, antes, o);
}

/// Hasta MR píxeles de borde contiguos desde `x`, con solo las columnas válidas y dos juegos de acumuladores
/// (según la paridad de la toma) para cortar la cadena de latencia.
/// SAFETY: las filas de `filas` son válidas; las columnas se filtran aquí contra `w`; `o`/`r` admiten MR vectores.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn borde<const KW: usize, const MR: usize>(a: (*const f32, &[(isize, usize)], *const f32, usize, usize, usize, (isize, isize), V, V, Activacion, bool, *mut f32, *const f32)) {
    let (ib, filas, wp, sw, pl, x, (i0, i1), av, bv, act, antes, o, r) = a;
    let mut acc = [v_setzero_ps(); MR];
    let mut acc2 = [v_setzero_ps(); MR];
    for &(roff, ky) in filas {
        for kx in 0..KW {
            let wv = v_loadu_ps(wp.add((ky * KW + kx) * BLOQUE));
            for m in 0..MR {
                let ix = ((x + m) * sw + kx) as isize - pl as isize;
                if ix >= i0 && ix < i1 {
                    let v = v_loadu_ps(ib.offset((roff + ix) * BLOQUE as isize));
                    if kx & 1 == 0 {
                        acc[m] = v_fmadd_ps(v, wv, acc[m]);
                    } else {
                        acc2[m] = v_fmadd_ps(v, wv, acc2[m]);
                    }
                }
            }
        }
    }
    for m in 0..MR {
        acc[m] = v_add_ps(acc[m], acc2[m]);
    }
    cerrar_n2!(MR, acc, av, bv, act, r, antes, o);
}

