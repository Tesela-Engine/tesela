//! Convolución 3x3, paso 1, pad 1, con 16 canales de salida (un solo bloque), entrada NCHWc16.
//!
//! Con un solo bloque de salida el microkernel BLIS estándar carga un escalar difundido por FMA. Aquí cada escalar de
//! entrada difundido sirve a las TRES tomas horizontales: el píxel de entrada `t` aporta a las salidas `t`, `t-1` y `t-2`
//! con los pesos de kx = 0, 1, 2, que se cargan una vez por canal y se reutilizan a lo largo de todo el mosaico. Un
//! mosaico de MR salidas (MR acumuladores) lee MR+2 escalares y hace 3·MR FMA por canal y fila.
#![allow(unsafe_op_in_unsafe_fn)]
use crate::epilogo::Activacion;
use crate::densa::{plegar_afin, valida_params};
use crate::{BLOQUE, Buf64, ErrorRutinas, Geom, Params, bloques};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
#[cfg(target_arch = "x86_64")]
mod avx2;

/// Pesos empaquetados `[ky][kx][ci][16]`, epílogo afín plegado y activación.
pub struct Conv3C16 {
    cin: usize,
    cieff: usize,
    pk: Buf64,
    a16: Buf64,
    b16: Buf64,
    act: Activacion,
    g: Geom,
    p: Params,
}

impl Conv3C16 {
    /// `pesos` OIHW `[cout <= 16][cin][3][3]`. Sin residual.
    pub fn nueva(cin: usize, cout: usize, p: Params) -> Result<Self, ErrorRutinas> {
        if cout == 0 || cout > BLOQUE {
            return Err(ErrorRutinas::Forma(format!("Conv3C16 admite hasta 16 canales de salida y llegaron {cout}")));
        }
        if cin == 0 {
            return Err(ErrorRutinas::Forma("Conv3C16 sin canales de entrada".into()));
        }
        let g = Geom { cin, cout, kh: 3, kw: 3, sh: 1, sw: 1, pt: 1, pl: 1, pb: 1, pr: 1 };
        valida_params(&g, cin, &p)?;
        let cieff = bloques(cin) * BLOQUE;
        let mut pk = vec![0.0f32; 9 * cieff * BLOQUE];
        for oc in 0..cout {
            for ci in 0..cin {
                for ky in 0..3 {
                    for kx in 0..3 {
                        pk[(((ky * 3 + kx) * cieff) + ci) * BLOQUE + oc] = p.pesos[((oc * cin + ci) * 3 + ky) * 3 + kx];
                    }
                }
            }
        }
        let (a, b) = plegar_afin(cout, &p);
        Ok(Conv3C16 { cin, cieff, pk: Buf64::desde(&pk), a16: Buf64::desde(&a), b16: Buf64::desde(&b), act: p.activacion, g, p })
    }

    /// Calcula las filas de salida `[y0, y1)` de una imagen de `h` filas y `w` columnas. `ent` empieza en la fila
    /// `ent_lo` del bloque de canales 0 y los bloques siguientes están a `cbs_in` floats; `sal` empieza en la fila
    /// `sal_lo` (un solo bloque de salida).
    pub fn ejecutar_filas(&self, h: usize, w: usize, y0: usize, y1: usize, ent: &[f32], ent_lo: usize, cbs_in: usize, sal: &mut [f32], sal_lo: usize) -> Result<(), ErrorRutinas> {
        if y1 <= y0 {
            return Ok(());
        }
        // `h <= isize::MAX`: los núcleos SIMD calculan la fila de entrada en `isize` (con un alto mayor descartaban todas
        // las filas y divergían de la escalar) y así `y1 + 1` no da la vuelta.
        if y1 > h || w == 0 || h > isize::MAX as usize {
            return Err(ErrorRutinas::Forma("filas de salida fuera de la imagen".into()));
        }
        let ncb = bloques(self.cin);
        let (f0, f1) = (y0.saturating_sub(1), (y1 + 1).min(h));
        if f0 < ent_lo || y0 < sal_lo {
            return Err(ErrorRutinas::Forma("filas fuera de la ventana".into()));
        }
        let plano_ent = crate::prod(&[f1 - ent_lo, w, BLOQUE]);
        if cbs_in < plano_ent {
            return Err(ErrorRutinas::Forma("filas de entrada fuera de la ventana".into()));
        }
        let necesita = crate::prod(&[ncb.saturating_sub(1), cbs_in]).saturating_add(plano_ent);
        if ent.len() < necesita {
            return Err(ErrorRutinas::Longitud { que: "entrada", esperada: necesita, recibida: ent.len() });
        }
        if sal.len() < crate::prod(&[y1 - sal_lo, w, BLOQUE]) {
            return Err(ErrorRutinas::Forma("filas de salida fuera de la ventana".into()));
        }
        #[cfg(target_arch = "x86_64")]
        if crate::hay_avx512() {
            // SAFETY: AVX-512F confirmado; arriba se comprobó que las filas de entrada f0..f1 de cada bloque y las
            // de salida y0..y1 caben en sus rebanadas (las filas que el kernel toca están en esos rangos).
            unsafe { self.filas_avx(h, w, y0, y1, ent.as_ptr(), ent_lo, cbs_in, sal.as_mut_ptr(), sal_lo) };
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        if crate::hay_avx2() {
            // SAFETY: AVX2+FMA confirmados; mismas comprobaciones de rango que arriba.
            unsafe { self.filas_avx2(h, w, y0, y1, ent.as_ptr(), ent_lo, cbs_in, sal.as_mut_ptr(), sal_lo) };
            return Ok(());
        }
        self.filas_escalar(h, w, y0, y1, ent, ent_lo, cbs_in, sal, sal_lo)
    }

    fn filas_escalar(&self, h: usize, w: usize, y0: usize, y1: usize, ent: &[f32], ent_lo: usize, cbs_in: usize, sal: &mut [f32], sal_lo: usize) -> Result<(), ErrorRutinas> {
        let (f0, f1) = (y0.saturating_sub(1), (y1 + 1).min(h));
        let ncb = bloques(self.cin);
        let (hv, nf) = (f1 - f0, f1 - f0);
        let mut x = vec![0.0f32; self.cin * hv * w];
        for c in 0..self.cin {
            for r in 0..nf {
                for xx in 0..w {
                    x[(c * hv + r) * w + xx] = ent[(c / BLOQUE) * cbs_in + ((f0 + r - ent_lo) * w + xx) * BLOQUE + c % BLOQUE];
                }
            }
        }
        let _ = ncb;
        let g = Geom { pt: if y0 == 0 { 1 } else { 0 }, pb: if y1 == h { 1 } else { 0 }, ..self.g };
        let y = crate::referencia::conv_nchw(&g, 1, &self.p, hv, w, &x, None)?;
        let oh = y1 - y0;
        for c in 0..self.g.cout {
            for r in 0..oh {
                for xx in 0..w {
                    sal[(y0 - sal_lo + r) * w * BLOQUE + xx * BLOQUE + c] = y[(c * oh + r) * w + xx];
                }
            }
        }
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn filas_avx(&self, h: usize, w: usize, y0: usize, y1: usize, ent: *const f32, ent_lo: usize, cbs_in: usize, sal: *mut f32, sal_lo: usize) {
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
                let usado = if rest >= 16 {
                    micro16(filas, ncb, cbs_in, plano, x, a, b, self.act, orow);
                    16
                } else if rest >= 8 {
                    micro8(filas, ncb, cbs_in, plano, x, a, b, self.act, orow);
                    8
                } else if rest >= 4 {
                    micro4(filas, ncb, cbs_in, plano, x, a, b, self.act, orow);
                    4
                } else if rest >= 2 {
                    micro2(filas, ncb, cbs_in, plano, x, a, b, self.act, orow);
                    2
                } else {
                    micro1(filas, ncb, cbs_in, plano, x, a, b, self.act, orow);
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

/// Mosaico interior de 16 salidas `x0..x0+16` (todas con sus tres columnas dentro de la imagen). Acumuladores en
/// variables sueltas (código generado: un arreglo hacía que LLVM los volcara a la pila en cada FMA).
/// SAFETY: para cada fila, `fila.0 + (x0-1+t)*16 + cb*cbs + j` con t < 18 debe ser legible; `fila.1 + kx*plano + ci*16`
/// legible para ci < ncb*16; `a`, `b` 16 floats; `orow + (x0+m)*16` escribible para m < 16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline(never)]
unsafe fn micro16(filas: &[(*const f32, *const f32)], ncb: usize, cbs: usize, plano: usize, x0: usize, a: *const f32, b: *const f32, act: Activacion, orow: *mut f32) {
    let z = _mm512_setzero_ps();
    let mut c0 = z; let mut c1 = z; let mut c2 = z; let mut c3 = z; let mut c4 = z; let mut c5 = z; let mut c6 = z; let mut c7 = z; let mut c8 = z; let mut c9 = z; let mut c10 = z; let mut c11 = z; let mut c12 = z; let mut c13 = z; let mut c14 = z; let mut c15 = z;
    for &(fp, wp) in filas {
        let base = fp.add((x0 - 1) * BLOQUE);
        for cb in 0..ncb {
            let ib = base.add(cb * cbs);
            for j in 0..BLOQUE {
                let ci = cb * BLOQUE + j;
                let w0 = _mm512_loadu_ps(wp.add(ci * BLOQUE));
                let w1 = _mm512_loadu_ps(wp.add(plano + ci * BLOQUE));
                let w2 = _mm512_loadu_ps(wp.add(2 * plano + ci * BLOQUE));
                let bc = _mm512_set1_ps(*ib.add(0 + j));
                c0 = _mm512_fmadd_ps(bc, w0, c0);
                let bc = _mm512_set1_ps(*ib.add(16 + j));
                c1 = _mm512_fmadd_ps(bc, w0, c1);
                c0 = _mm512_fmadd_ps(bc, w1, c0);
                let bc = _mm512_set1_ps(*ib.add(32 + j));
                c2 = _mm512_fmadd_ps(bc, w0, c2);
                c1 = _mm512_fmadd_ps(bc, w1, c1);
                c0 = _mm512_fmadd_ps(bc, w2, c0);
                let bc = _mm512_set1_ps(*ib.add(48 + j));
                c3 = _mm512_fmadd_ps(bc, w0, c3);
                c2 = _mm512_fmadd_ps(bc, w1, c2);
                c1 = _mm512_fmadd_ps(bc, w2, c1);
                let bc = _mm512_set1_ps(*ib.add(64 + j));
                c4 = _mm512_fmadd_ps(bc, w0, c4);
                c3 = _mm512_fmadd_ps(bc, w1, c3);
                c2 = _mm512_fmadd_ps(bc, w2, c2);
                let bc = _mm512_set1_ps(*ib.add(80 + j));
                c5 = _mm512_fmadd_ps(bc, w0, c5);
                c4 = _mm512_fmadd_ps(bc, w1, c4);
                c3 = _mm512_fmadd_ps(bc, w2, c3);
                let bc = _mm512_set1_ps(*ib.add(96 + j));
                c6 = _mm512_fmadd_ps(bc, w0, c6);
                c5 = _mm512_fmadd_ps(bc, w1, c5);
                c4 = _mm512_fmadd_ps(bc, w2, c4);
                let bc = _mm512_set1_ps(*ib.add(112 + j));
                c7 = _mm512_fmadd_ps(bc, w0, c7);
                c6 = _mm512_fmadd_ps(bc, w1, c6);
                c5 = _mm512_fmadd_ps(bc, w2, c5);
                let bc = _mm512_set1_ps(*ib.add(128 + j));
                c8 = _mm512_fmadd_ps(bc, w0, c8);
                c7 = _mm512_fmadd_ps(bc, w1, c7);
                c6 = _mm512_fmadd_ps(bc, w2, c6);
                let bc = _mm512_set1_ps(*ib.add(144 + j));
                c9 = _mm512_fmadd_ps(bc, w0, c9);
                c8 = _mm512_fmadd_ps(bc, w1, c8);
                c7 = _mm512_fmadd_ps(bc, w2, c7);
                let bc = _mm512_set1_ps(*ib.add(160 + j));
                c10 = _mm512_fmadd_ps(bc, w0, c10);
                c9 = _mm512_fmadd_ps(bc, w1, c9);
                c8 = _mm512_fmadd_ps(bc, w2, c8);
                let bc = _mm512_set1_ps(*ib.add(176 + j));
                c11 = _mm512_fmadd_ps(bc, w0, c11);
                c10 = _mm512_fmadd_ps(bc, w1, c10);
                c9 = _mm512_fmadd_ps(bc, w2, c9);
                let bc = _mm512_set1_ps(*ib.add(192 + j));
                c12 = _mm512_fmadd_ps(bc, w0, c12);
                c11 = _mm512_fmadd_ps(bc, w1, c11);
                c10 = _mm512_fmadd_ps(bc, w2, c10);
                let bc = _mm512_set1_ps(*ib.add(208 + j));
                c13 = _mm512_fmadd_ps(bc, w0, c13);
                c12 = _mm512_fmadd_ps(bc, w1, c12);
                c11 = _mm512_fmadd_ps(bc, w2, c11);
                let bc = _mm512_set1_ps(*ib.add(224 + j));
                c14 = _mm512_fmadd_ps(bc, w0, c14);
                c13 = _mm512_fmadd_ps(bc, w1, c13);
                c12 = _mm512_fmadd_ps(bc, w2, c12);
                let bc = _mm512_set1_ps(*ib.add(240 + j));
                c15 = _mm512_fmadd_ps(bc, w0, c15);
                c14 = _mm512_fmadd_ps(bc, w1, c14);
                c13 = _mm512_fmadd_ps(bc, w2, c13);
                let bc = _mm512_set1_ps(*ib.add(256 + j));
                c15 = _mm512_fmadd_ps(bc, w1, c15);
                c14 = _mm512_fmadd_ps(bc, w2, c14);
                let bc = _mm512_set1_ps(*ib.add(272 + j));
                c15 = _mm512_fmadd_ps(bc, w2, c15);
            }
        }
    }
    let mut acc = [c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15];
    cerrar_n!(16, acc, _mm512_loadu_ps(a), _mm512_loadu_ps(b), act, std::ptr::null::<f32>(), false, orow.add(x0 * BLOQUE));
}

/// Mosaico interior de 8 salidas `x0..x0+8` (todas con sus tres columnas dentro de la imagen). Acumuladores en
/// variables sueltas (código generado: un arreglo hacía que LLVM los volcara a la pila en cada FMA).
/// SAFETY: para cada fila, `fila.0 + (x0-1+t)*16 + cb*cbs + j` con t < 10 debe ser legible; `fila.1 + kx*plano + ci*16`
/// legible para ci < ncb*16; `a`, `b` 16 floats; `orow + (x0+m)*16` escribible para m < 8.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline(never)]
unsafe fn micro8(filas: &[(*const f32, *const f32)], ncb: usize, cbs: usize, plano: usize, x0: usize, a: *const f32, b: *const f32, act: Activacion, orow: *mut f32) {
    let z = _mm512_setzero_ps();
    let mut c0 = z; let mut c1 = z; let mut c2 = z; let mut c3 = z; let mut c4 = z; let mut c5 = z; let mut c6 = z; let mut c7 = z;
    for &(fp, wp) in filas {
        let base = fp.add((x0 - 1) * BLOQUE);
        for cb in 0..ncb {
            let ib = base.add(cb * cbs);
            for j in 0..BLOQUE {
                let ci = cb * BLOQUE + j;
                let w0 = _mm512_loadu_ps(wp.add(ci * BLOQUE));
                let w1 = _mm512_loadu_ps(wp.add(plano + ci * BLOQUE));
                let w2 = _mm512_loadu_ps(wp.add(2 * plano + ci * BLOQUE));
                let bc = _mm512_set1_ps(*ib.add(0 + j));
                c0 = _mm512_fmadd_ps(bc, w0, c0);
                let bc = _mm512_set1_ps(*ib.add(16 + j));
                c1 = _mm512_fmadd_ps(bc, w0, c1);
                c0 = _mm512_fmadd_ps(bc, w1, c0);
                let bc = _mm512_set1_ps(*ib.add(32 + j));
                c2 = _mm512_fmadd_ps(bc, w0, c2);
                c1 = _mm512_fmadd_ps(bc, w1, c1);
                c0 = _mm512_fmadd_ps(bc, w2, c0);
                let bc = _mm512_set1_ps(*ib.add(48 + j));
                c3 = _mm512_fmadd_ps(bc, w0, c3);
                c2 = _mm512_fmadd_ps(bc, w1, c2);
                c1 = _mm512_fmadd_ps(bc, w2, c1);
                let bc = _mm512_set1_ps(*ib.add(64 + j));
                c4 = _mm512_fmadd_ps(bc, w0, c4);
                c3 = _mm512_fmadd_ps(bc, w1, c3);
                c2 = _mm512_fmadd_ps(bc, w2, c2);
                let bc = _mm512_set1_ps(*ib.add(80 + j));
                c5 = _mm512_fmadd_ps(bc, w0, c5);
                c4 = _mm512_fmadd_ps(bc, w1, c4);
                c3 = _mm512_fmadd_ps(bc, w2, c3);
                let bc = _mm512_set1_ps(*ib.add(96 + j));
                c6 = _mm512_fmadd_ps(bc, w0, c6);
                c5 = _mm512_fmadd_ps(bc, w1, c5);
                c4 = _mm512_fmadd_ps(bc, w2, c4);
                let bc = _mm512_set1_ps(*ib.add(112 + j));
                c7 = _mm512_fmadd_ps(bc, w0, c7);
                c6 = _mm512_fmadd_ps(bc, w1, c6);
                c5 = _mm512_fmadd_ps(bc, w2, c5);
                let bc = _mm512_set1_ps(*ib.add(128 + j));
                c7 = _mm512_fmadd_ps(bc, w1, c7);
                c6 = _mm512_fmadd_ps(bc, w2, c6);
                let bc = _mm512_set1_ps(*ib.add(144 + j));
                c7 = _mm512_fmadd_ps(bc, w2, c7);
            }
        }
    }
    let mut acc = [c0, c1, c2, c3, c4, c5, c6, c7];
    cerrar_n!(8, acc, _mm512_loadu_ps(a), _mm512_loadu_ps(b), act, std::ptr::null::<f32>(), false, orow.add(x0 * BLOQUE));
}

/// Mosaico interior de 4 salidas `x0..x0+4` (todas con sus tres columnas dentro de la imagen). Acumuladores en
/// variables sueltas (código generado: un arreglo hacía que LLVM los volcara a la pila en cada FMA).
/// SAFETY: para cada fila, `fila.0 + (x0-1+t)*16 + cb*cbs + j` con t < 6 debe ser legible; `fila.1 + kx*plano + ci*16`
/// legible para ci < ncb*16; `a`, `b` 16 floats; `orow + (x0+m)*16` escribible para m < 4.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline(never)]
unsafe fn micro4(filas: &[(*const f32, *const f32)], ncb: usize, cbs: usize, plano: usize, x0: usize, a: *const f32, b: *const f32, act: Activacion, orow: *mut f32) {
    let z = _mm512_setzero_ps();
    let mut c0 = z; let mut c1 = z; let mut c2 = z; let mut c3 = z;
    for &(fp, wp) in filas {
        let base = fp.add((x0 - 1) * BLOQUE);
        for cb in 0..ncb {
            let ib = base.add(cb * cbs);
            for j in 0..BLOQUE {
                let ci = cb * BLOQUE + j;
                let w0 = _mm512_loadu_ps(wp.add(ci * BLOQUE));
                let w1 = _mm512_loadu_ps(wp.add(plano + ci * BLOQUE));
                let w2 = _mm512_loadu_ps(wp.add(2 * plano + ci * BLOQUE));
                let bc = _mm512_set1_ps(*ib.add(0 + j));
                c0 = _mm512_fmadd_ps(bc, w0, c0);
                let bc = _mm512_set1_ps(*ib.add(16 + j));
                c1 = _mm512_fmadd_ps(bc, w0, c1);
                c0 = _mm512_fmadd_ps(bc, w1, c0);
                let bc = _mm512_set1_ps(*ib.add(32 + j));
                c2 = _mm512_fmadd_ps(bc, w0, c2);
                c1 = _mm512_fmadd_ps(bc, w1, c1);
                c0 = _mm512_fmadd_ps(bc, w2, c0);
                let bc = _mm512_set1_ps(*ib.add(48 + j));
                c3 = _mm512_fmadd_ps(bc, w0, c3);
                c2 = _mm512_fmadd_ps(bc, w1, c2);
                c1 = _mm512_fmadd_ps(bc, w2, c1);
                let bc = _mm512_set1_ps(*ib.add(64 + j));
                c3 = _mm512_fmadd_ps(bc, w1, c3);
                c2 = _mm512_fmadd_ps(bc, w2, c2);
                let bc = _mm512_set1_ps(*ib.add(80 + j));
                c3 = _mm512_fmadd_ps(bc, w2, c3);
            }
        }
    }
    let mut acc = [c0, c1, c2, c3];
    cerrar_n!(4, acc, _mm512_loadu_ps(a), _mm512_loadu_ps(b), act, std::ptr::null::<f32>(), false, orow.add(x0 * BLOQUE));
}

/// Mosaico interior de 2 salidas `x0..x0+2` (todas con sus tres columnas dentro de la imagen). Acumuladores en
/// variables sueltas (código generado: un arreglo hacía que LLVM los volcara a la pila en cada FMA).
/// SAFETY: para cada fila, `fila.0 + (x0-1+t)*16 + cb*cbs + j` con t < 4 debe ser legible; `fila.1 + kx*plano + ci*16`
/// legible para ci < ncb*16; `a`, `b` 16 floats; `orow + (x0+m)*16` escribible para m < 2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline(never)]
unsafe fn micro2(filas: &[(*const f32, *const f32)], ncb: usize, cbs: usize, plano: usize, x0: usize, a: *const f32, b: *const f32, act: Activacion, orow: *mut f32) {
    let z = _mm512_setzero_ps();
    let mut c0 = z; let mut c1 = z;
    for &(fp, wp) in filas {
        let base = fp.add((x0 - 1) * BLOQUE);
        for cb in 0..ncb {
            let ib = base.add(cb * cbs);
            for j in 0..BLOQUE {
                let ci = cb * BLOQUE + j;
                let w0 = _mm512_loadu_ps(wp.add(ci * BLOQUE));
                let w1 = _mm512_loadu_ps(wp.add(plano + ci * BLOQUE));
                let w2 = _mm512_loadu_ps(wp.add(2 * plano + ci * BLOQUE));
                let bc = _mm512_set1_ps(*ib.add(0 + j));
                c0 = _mm512_fmadd_ps(bc, w0, c0);
                let bc = _mm512_set1_ps(*ib.add(16 + j));
                c1 = _mm512_fmadd_ps(bc, w0, c1);
                c0 = _mm512_fmadd_ps(bc, w1, c0);
                let bc = _mm512_set1_ps(*ib.add(32 + j));
                c1 = _mm512_fmadd_ps(bc, w1, c1);
                c0 = _mm512_fmadd_ps(bc, w2, c0);
                let bc = _mm512_set1_ps(*ib.add(48 + j));
                c1 = _mm512_fmadd_ps(bc, w2, c1);
            }
        }
    }
    let mut acc = [c0, c1];
    cerrar_n!(2, acc, _mm512_loadu_ps(a), _mm512_loadu_ps(b), act, std::ptr::null::<f32>(), false, orow.add(x0 * BLOQUE));
}

/// Mosaico interior de 1 salidas `x0..x0+1` (todas con sus tres columnas dentro de la imagen). Acumuladores en
/// variables sueltas (código generado: un arreglo hacía que LLVM los volcara a la pila en cada FMA).
/// SAFETY: para cada fila, `fila.0 + (x0-1+t)*16 + cb*cbs + j` con t < 3 debe ser legible; `fila.1 + kx*plano + ci*16`
/// legible para ci < ncb*16; `a`, `b` 16 floats; `orow + (x0+m)*16` escribible para m < 1.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline(never)]
unsafe fn micro1(filas: &[(*const f32, *const f32)], ncb: usize, cbs: usize, plano: usize, x0: usize, a: *const f32, b: *const f32, act: Activacion, orow: *mut f32) {
    let z = _mm512_setzero_ps();
    let mut c0 = z;
    for &(fp, wp) in filas {
        let base = fp.add((x0 - 1) * BLOQUE);
        for cb in 0..ncb {
            let ib = base.add(cb * cbs);
            for j in 0..BLOQUE {
                let ci = cb * BLOQUE + j;
                let w0 = _mm512_loadu_ps(wp.add(ci * BLOQUE));
                let w1 = _mm512_loadu_ps(wp.add(plano + ci * BLOQUE));
                let w2 = _mm512_loadu_ps(wp.add(2 * plano + ci * BLOQUE));
                let bc = _mm512_set1_ps(*ib.add(0 + j));
                c0 = _mm512_fmadd_ps(bc, w0, c0);
                let bc = _mm512_set1_ps(*ib.add(16 + j));
                c0 = _mm512_fmadd_ps(bc, w1, c0);
                let bc = _mm512_set1_ps(*ib.add(32 + j));
                c0 = _mm512_fmadd_ps(bc, w2, c0);
            }
        }
    }
    let mut acc = [c0];
    cerrar_n!(1, acc, _mm512_loadu_ps(a), _mm512_loadu_ps(b), act, std::ptr::null::<f32>(), false, orow.add(x0 * BLOQUE));
}

/// Una salida de borde (columna `xb`), con solo las tomas válidas y 4 acumuladores para no depender de la latencia.
/// SAFETY: como `micro`, restringido a las columnas válidas.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn borde(filas: &[(*const f32, *const f32)], ncb: usize, cbs: usize, plano: usize, w: usize, xb: usize, a: *const f32, b: *const f32, act: Activacion, orow: *mut f32) {
    let mut acc = [_mm512_setzero_ps(); 4];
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
                    let wv = _mm512_loadu_ps(wp.add(kx * plano + ci * BLOQUE));
                    acc[j & 3] = _mm512_fmadd_ps(_mm512_set1_ps(*ib.add(j)), wv, acc[j & 3]);
                }
            }
        }
    }
    let mut s = [_mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3]))];
    cerrar_n!(1, s, _mm512_loadu_ps(a), _mm512_loadu_ps(b), act, std::ptr::null::<f32>(), false, orow.add(xb * BLOQUE));
}
