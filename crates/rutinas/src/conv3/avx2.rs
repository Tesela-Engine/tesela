//! Camino AVX2+FMA de `Conv3C16`: mosaicos de 4 salidas (8 acumuladores ymm + 3 vectores de pesos).
#![allow(unsafe_op_in_unsafe_fn, clippy::too_many_arguments, clippy::needless_range_loop)]
use super::*;
use crate::avx2::*;

impl Conv3C16 {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn filas_avx2(&self, h: usize, w: usize, y0: usize, y1: usize, ent: *const f32, ent_lo: usize, cbs_in: usize, sal: *mut f32, sal_lo: usize) {
        let ncb = bloques(self.cin);
        let (lo, hi) = if w >= 3 { (1usize, w - 1) } else { (w, w) };
        let (a, b) = (self.a16.como_ref().as_ptr(), self.b16.como_ref().as_ptr());
        let pk = self.pk.como_ref().as_ptr();
        let plano = self.cieff * BLOQUE;
        for oy in y0..y1 {
            // (fila de entrada, pesos de ese ky)
            let mut filas: [(*const f32, *const f32); 3] = [(std::ptr::null(), std::ptr::null()); 3];
            let mut nf = 0;
            for ky in 0..3 {
                let iy = oy as isize + ky as isize - 1;
                if iy < 0 || iy >= h as isize {
                    continue;
                }
                filas[nf] = (ent.add((iy as usize - ent_lo) * w * BLOQUE), pk.add(ky * 3 * plano));
                nf += 1;
            }
            let filas = &filas[..nf];
            let orow = sal.add((oy - sal_lo) * w * BLOQUE);
            let mut x = lo;
            while x < hi {
                let rest = hi - x;
                // mosaico de MR salidas desde x; la entrada empieza en el píxel x-1
                let usado = if rest >= 4 {
                    micro::<4>(filas, ncb, cbs_in, plano, x, a, b, self.act, orow);
                    4
                } else if rest >= 2 {
                    micro::<2>(filas, ncb, cbs_in, plano, x, a, b, self.act, orow);
                    2
                } else {
                    micro::<1>(filas, ncb, cbs_in, plano, x, a, b, self.act, orow);
                    1
                };
                x += usado;
            }
            for xb in (0..lo).chain(hi..w) {
                borde(filas, ncb, cbs_in, plano, w, xb, a, b, self.act, orow);
            }
        }
    }
}

/// Mosaico interior de MR salidas `x0..x0+MR` (todas con sus tres columnas dentro de la imagen): el escalar del píxel
/// `t` aporta a las salidas `t`, `t-1` y `t-2` con los pesos de kx = 0, 1, 2.
/// SAFETY: para cada fila, `fila.0 + (x0-1+t)*16 + cb*cbs + j` con t < MR+2 legible; `fila.1 + kx*plano + ci*16` legible
/// para ci < ncb*16; `a`, `b` 16 floats; `orow + (x0+m)*16` escribible para m < MR.
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
unsafe fn micro<const MR: usize>(filas: &[(*const f32, *const f32)], ncb: usize, cbs: usize, plano: usize, x0: usize, a: *const f32, b: *const f32, act: Activacion, orow: *mut f32) {
    let mut acc = [v_setzero_ps(); MR];
    for &(fp, wp) in filas {
        let base = fp.add((x0 - 1) * BLOQUE);
        for cb in 0..ncb {
            let ib = base.add(cb * cbs);
            for j in 0..BLOQUE {
                let ci = cb * BLOQUE + j;
                let w = [v_loadu_ps(wp.add(ci * BLOQUE)), v_loadu_ps(wp.add(plano + ci * BLOQUE)), v_loadu_ps(wp.add(2 * plano + ci * BLOQUE))];
                for t in 0..MR + 2 {
                    let bc = v_set1_ps(*ib.add(t * BLOQUE + j));
                    for kx in 0..3 {
                        if t >= kx && t - kx < MR {
                            acc[t - kx] = v_fmadd_ps(bc, w[kx], acc[t - kx]);
                        }
                    }
                }
            }
        }
    }
    cerrar_n2!(MR, acc, v_loadu_ps(a), v_loadu_ps(b), act, std::ptr::null::<f32>(), false, orow.add(x0 * BLOQUE));
}

/// Una salida de borde (columna `xb`), con solo las tomas válidas y 4 acumuladores para no depender de la latencia.
/// SAFETY: como `micro`, restringido a las columnas válidas.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn borde(filas: &[(*const f32, *const f32)], ncb: usize, cbs: usize, plano: usize, w: usize, xb: usize, a: *const f32, b: *const f32, act: Activacion, orow: *mut f32) {
    let mut acc = [v_setzero_ps(); 4];
    for &(fp, wp) in filas {
        for kx in 0..3usize {
            let ix = xb as isize + kx as isize - 1;
            if ix < 0 || ix >= w as isize {
                continue;
            }
            for cb in 0..ncb {
                let ib = fp.add(ix as usize * BLOQUE + cb * cbs);
                for j in 0..BLOQUE {
                    let ci = cb * BLOQUE + j;
                    let wv = v_loadu_ps(wp.add(kx * plano + ci * BLOQUE));
                    acc[j & 3] = v_fmadd_ps(v_set1_ps(*ib.add(j)), wv, acc[j & 3]);
                }
            }
        }
    }
    let mut s = [v_add_ps(v_add_ps(acc[0], acc[1]), v_add_ps(acc[2], acc[3]))];
    cerrar_n2!(1, s, v_loadu_ps(a), v_loadu_ps(b), act, std::ptr::null::<f32>(), false, orow.add(xb * BLOQUE));
}
