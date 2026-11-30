//! Convolucion 3x3 (paso 1, pad 1) de un bloque de 16 canales cuya entrada es un mapa de menor resolucion REPLICADO
//! `f = 2^sh` veces por eje (el `concat` de las ramas p de la cabeza del det):.
//!
//! Dentro de una celda `f x f` todos los pixeles ven el mismo valor, asi que las tomas del 3x3 que caen en la misma celda
//! se funden en una sola con la SUMA de sus pesos. Por eje hay tres clases de fase: primera (la toma -1 cae en la celda
//! anterior, las tomas 0 y 1 en la propia), interior (las tres tomas en la propia) y ultima (la toma +1 cae en la siguiente).
//! Una celda produce, por clase, un unico vector de 16 canales que se suma a todos los pixeles de esa clase de la fila.
//! Eso evita copiar la replica y baja las tomas por pixel de 9 a 4 (f=2), 2.25 (f=4) y 1.56 (f=8); el resultado es el
//! mismo calculo con otro orden de sumas (los pesos fundidos se suman en f64).
#![allow(unsafe_op_in_unsafe_fn)]
use crate::{BLOQUE, Buf64, ErrorRutinas, hay_avx2, hay_avx512};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Por clase de fase de un eje: (desplazamiento de celda, tomas del nucleo que caen en ella).
const EJE: [&[(isize, &[usize])]; 3] = [&[(-1, &[0]), (0, &[1, 2])], &[(0, &[0, 1, 2])], &[(0, &[0, 1]), (1, &[2])]];

/// Operaciones de un vector de 16 f32 (una ISA por implementacion).
trait Op {
    type T: Copy;
    unsafe fn cero() -> Self::T;
    unsafe fn carga(p: *const f32) -> Self::T;
    unsafe fn guarda(p: *mut f32, v: Self::T);
    /// `acc + difundir(*x) * w`
    unsafe fn fma_bw(x: *const f32, w: Self::T, acc: Self::T) -> Self::T;
    unsafe fn suma(a: Self::T, b: Self::T) -> Self::T;
    unsafe fn relu(a: Self::T) -> Self::T;
}

#[cfg(target_arch = "x86_64")]
struct Z512;
#[cfg(target_arch = "x86_64")]
impl Op for Z512 {
    type T = __m512;
    #[inline(always)]
    unsafe fn cero() -> __m512 {
        _mm512_setzero_ps()
    }
    #[inline(always)]
    unsafe fn carga(p: *const f32) -> __m512 {
        _mm512_loadu_ps(p)
    }
    #[inline(always)]
    unsafe fn guarda(p: *mut f32, v: __m512) {
        _mm512_storeu_ps(p, v)
    }
    #[inline(always)]
    unsafe fn fma_bw(x: *const f32, w: __m512, acc: __m512) -> __m512 {
        _mm512_fmadd_ps(_mm512_set1_ps(*x), w, acc)
    }
    #[inline(always)]
    unsafe fn suma(a: __m512, b: __m512) -> __m512 {
        _mm512_add_ps(a, b)
    }
    #[inline(always)]
    unsafe fn relu(a: __m512) -> __m512 {
        _mm512_max_ps(a, _mm512_setzero_ps())
    }
}

#[cfg(target_arch = "x86_64")]
struct Y256;
#[cfg(target_arch = "x86_64")]
impl Op for Y256 {
    type T = crate::avx2::V;
    #[inline(always)]
    unsafe fn cero() -> Self::T {
        crate::avx2::v_setzero_ps()
    }
    #[inline(always)]
    unsafe fn carga(p: *const f32) -> Self::T {
        crate::avx2::v_loadu_ps(p)
    }
    #[inline(always)]
    unsafe fn guarda(p: *mut f32, v: Self::T) {
        crate::avx2::v_storeu_ps(p, v)
    }
    #[inline(always)]
    unsafe fn fma_bw(x: *const f32, w: Self::T, acc: Self::T) -> Self::T {
        crate::avx2::v_fmadd_ps(crate::avx2::v_set1_ps(*x), w, acc)
    }
    #[inline(always)]
    unsafe fn suma(a: Self::T, b: Self::T) -> Self::T {
        crate::avx2::v_add_ps(a, b)
    }
    #[inline(always)]
    unsafe fn relu(a: Self::T) -> Self::T {
        crate::avx2::v_max_ps(a, crate::avx2::v_setzero_ps())
    }
}

/// Respaldo escalar (los mismos pasos en 16 carriles f32; la ISA escalar solo existe para pruebas).
struct Esc;
impl Op for Esc {
    type T = [f32; BLOQUE];
    #[inline(always)]
    unsafe fn cero() -> Self::T {
        [0.0; BLOQUE]
    }
    #[inline(always)]
    unsafe fn carga(p: *const f32) -> Self::T {
        let mut v = [0.0; BLOQUE];
        for (j, e) in v.iter_mut().enumerate() {
            *e = *p.add(j);
        }
        v
    }
    #[inline(always)]
    unsafe fn guarda(p: *mut f32, v: Self::T) {
        for (j, e) in v.iter().enumerate() {
            *p.add(j) = *e;
        }
    }
    #[inline(always)]
    unsafe fn fma_bw(x: *const f32, w: Self::T, mut acc: Self::T) -> Self::T {
        for (j, e) in acc.iter_mut().enumerate() {
            *e = (*x).mul_add(w[j], *e);
        }
        acc
    }
    #[inline(always)]
    unsafe fn suma(a: Self::T, b: Self::T) -> Self::T {
        let mut r = a;
        for (j, e) in r.iter_mut().enumerate() {
            *e += b[j];
        }
        r
    }
    #[inline(always)]
    unsafe fn relu(a: Self::T) -> Self::T {
        let mut r = a;
        for e in r.iter_mut() {
            *e = e.max(0.0);
        }
        r
    }
}

/// Un bloque de 16 canales de entrada replicado `2^sh` veces: pesos fundidos `[clase_y*3+clase_x][ty][tx][ci][co]`.
struct Rep {
    sh: usize,
    w: Buf64,
}

impl Rep {
    fn nueva(sh: usize, pesos: &[f32]) -> Result<Rep, ErrorRutinas> {
        if !(1..=3).contains(&sh) {
            return Err(ErrorRutinas::Forma(format!("replica 2^{sh} no admitida (1..=3)")));
        }
        if pesos.len() != BLOQUE * BLOQUE * 9 {
            return Err(ErrorRutinas::Longitud { que: "pesos de la replica", esperada: BLOQUE * BLOQUE * 9, recibida: pesos.len() });
        }
        let mut w = vec![0.0f32; 9 * 4 * BLOQUE * BLOQUE];
        for cy in 0..3 {
            for cx in 0..3 {
                for (ty, (_, kys)) in EJE[cy].iter().enumerate() {
                    for (tx, (_, kxs)) in EJE[cx].iter().enumerate() {
                        let base = (((cy * 3 + cx) * 2 + ty) * 2 + tx) * BLOQUE * BLOQUE;
                        for ci in 0..BLOQUE {
                            for co in 0..BLOQUE {
                                let mut s = 0.0f64;
                                for &ky in kys.iter() {
                                    for &kx in kxs.iter() {
                                        s += pesos[((co * BLOQUE + ci) * 3 + ky) * 3 + kx] as f64;
                                    }
                                }
                                w[base + ci * BLOQUE + co] = s as f32;
                            }
                        }
                    }
                }
            }
        }
        Ok(Rep { sh, w: Buf64::desde(&w) })
    }

    /// Suma en la fila de salida `y` (a ancho completo, 16 canales por pixel) la contribucion de este bloque. Las celdas
    /// interiores (con las tres columnas vecinas validas) van en mosaicos de `MR` celdas que comparten cada vector de pesos.
    /// SAFETY: `ent` debe poder leerse en las celdas `(r + dy - ent_lo) * wl + c + dx` validas de cada toma con 16 floats,
    /// y `fila` admitir `wl * 2^sh * 16` floats.
    #[inline(always)]
    unsafe fn fila<O: Op, const MR: usize>(&self, y: usize, hl: usize, wl: usize, ent: *const f32, ent_lo: usize, fila: *mut f32) {
        let sh = self.sh;
        let f = 1usize << sh;
        let (r, py) = (y >> sh, y & (f - 1));
        let cy = if py == 0 {
            0
        } else if py == f - 1 {
            2
        } else {
            1
        };
        let w = self.w.como_ref().as_ptr();
        // filas de celdas validas de este renglon: (indice de toma en y, fila de celdas)
        let mut filas = [(0usize, 0usize); 2];
        let mut nfi = 0;
        for (ty, &(dy, _)) in EJE[cy].iter().enumerate() {
            let rr = r as isize + dy;
            if rr >= 0 && rr < hl as isize {
                filas[nfi] = (ty, rr as usize);
                nfi += 1;
            }
        }
        let filas = &filas[..nfi];
        let salida = |cx: usize, c: usize, acc: O::T| {
            let (x0, x1) = match cx {
                0 => (c * f, c * f + 1),
                2 => (c * f + f - 1, c * f + f),
                _ => (c * f + 1, c * f + f - 1),
            };
            for x in x0..x1 {
                let p = fila.add(x * BLOQUE);
                O::guarda(p, O::suma(O::carga(p), acc));
            }
        };
        for cx in 0..3usize {
            if cx == 1 && f == 2 {
                continue;
            }
            let ejex = EJE[cx];
            // celdas interiores: c en [1, wl-1) y mosaicos completos
            let mut c = 1usize;
            while MR > 1 && c + MR < wl {
                let mut acc = [O::cero(); MR];
                for &(ty, rr) in filas {
                    for (tx, &(dx, _)) in ejex.iter().enumerate() {
                        let wt = w.add((((cy * 3 + cx) * 2 + ty) * 2 + tx) * BLOQUE * BLOQUE);
                        let src = ent.add(((rr - ent_lo) * wl + (c as isize + dx) as usize) * BLOQUE);
                        for ci in 0..BLOQUE {
                            let wv = O::carga(wt.add(ci * BLOQUE));
                            for m in 0..MR {
                                acc[m] = O::fma_bw(src.add(m * BLOQUE + ci), wv, acc[m]);
                            }
                        }
                    }
                }
                for m in 0..MR {
                    salida(cx, c + m, acc[m]);
                }
                c += MR;
            }
            // bordes y resto, de uno en uno
            let mut resto = (0..1).chain(c..wl);
            if MR == 1 {
                resto = (0..1).chain(1..wl);
            }
            for c in resto {
                let mut acc = O::cero();
                for &(ty, rr) in filas {
                    for (tx, &(dx, _)) in ejex.iter().enumerate() {
                        let cc = c as isize + dx;
                        if cc < 0 || cc >= wl as isize {
                            continue;
                        }
                        let wt = w.add((((cy * 3 + cx) * 2 + ty) * 2 + tx) * BLOQUE * BLOQUE);
                        let src = ent.add(((rr - ent_lo) * wl + cc as usize) * BLOQUE);
                        for ci in 0..BLOQUE {
                            acc = O::fma_bw(src.add(ci), O::carga(wt.add(ci * BLOQUE)), acc);
                        }
                    }
                }
                salida(cx, c, acc);
            }
        }
    }
}

/// Las tres ramas replicadas de la cabeza (p0 a r=8, p1 a r=4, p2 a r=2) de una 3x3 de 16 canales de salida. Esta rutina SUMA a lo
/// que ya hay en la salida (el sesgo y la rama sin replica los pone quien llama) y, si `relu`, rectifica la fila al terminar.
pub struct ConvReplica3 {
    reps: [Rep; 3],
    relu: bool,
}

/// Una rama: celdas de `w4 / r` columnas; las filas guardadas empiezan en la fila de celdas `lo`.
pub struct EntRep<'a> {
    pub datos: &'a [f32],
    pub lo: usize,
}

impl ConvReplica3 {
    /// `pesos`: OIHW `[16][48][3][3]` de los canales de entrada 0..48 (orden: p0 r=8, p1 r=4, p2 r=2).
    pub fn nueva(pesos: &[f32], relu: bool) -> Result<ConvReplica3, ErrorRutinas> {
        if pesos.len() != BLOQUE * 48 * 9 {
            return Err(ErrorRutinas::Longitud { que: "pesos de la replica", esperada: BLOQUE * 48 * 9, recibida: pesos.len() });
        }
        let bloque = |b: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; BLOQUE * BLOQUE * 9];
            for co in 0..BLOQUE {
                for ci in 0..BLOQUE {
                    for t in 0..9 {
                        v[(co * BLOQUE + ci) * 9 + t] = pesos[(co * 48 + b * BLOQUE + ci) * 9 + t];
                    }
                }
            }
            v
        };
        Ok(ConvReplica3 { reps: [Rep::nueva(3, &bloque(0))?, Rep::nueva(2, &bloque(1))?, Rep::nueva(1, &bloque(2))?], relu })
    }

    /// Suma a las filas `[y0, y1)` de `sal` (arranca en la fila `sal_lo`; ancho `w4`, alto total `h4`) las tres ramas, y rectifica si
    /// se pidio. `h4` y `w4` deben ser multiplos de 8.
    #[allow(clippy::too_many_arguments)]
    pub fn sumar_filas(&self, h4: usize, w4: usize, y0: usize, y1: usize, ents: [EntRep; 3], sal: &mut [f32], sal_lo: usize) -> Result<(), ErrorRutinas> {
        if y1 <= y0 {
            return Ok(());
        }
        if y1 > h4 || h4 % 8 != 0 || w4 % 8 != 0 || w4 == 0 {
            return Err(ErrorRutinas::Forma(format!("replica: alto {h4} o ancho {w4} no son multiplos de 8 o las filas salen de la imagen")));
        }
        if y0 < sal_lo || sal.len() < crate::prod(&[y1 - sal_lo, w4, BLOQUE]) {
            return Err(ErrorRutinas::Forma("replica: filas de salida fuera de la ventana".into()));
        }
        for (rep, e) in self.reps.iter().zip(ents.iter()) {
            let (hl, wl) = (h4 >> rep.sh, w4 >> rep.sh);
            let primera = (y0.saturating_sub(1) >> rep.sh).min(hl - 1);
            let ultima = ((y1 + 1).min(h4) - 1) >> rep.sh;
            if primera < e.lo {
                return Err(ErrorRutinas::Forma(format!("replica: filas de celdas desde {primera} y la ventana empieza en {}", e.lo)));
            }
            let necesita = crate::prod(&[ultima + 1 - e.lo, wl, BLOQUE]);
            if e.datos.len() < necesita {
                return Err(ErrorRutinas::Longitud { que: "entrada de la replica", esperada: necesita, recibida: e.datos.len() });
            }
        }
        #[cfg(target_arch = "x86_64")]
        if hay_avx512() {
            // SAFETY: AVX-512F confirmado; arriba se comprobo que las celdas de cada rama que tocan las filas pedidas estan en
            // `datos` y que la salida cubre las filas `y0..y1` completas.
            unsafe { self.filas_avx512(h4, w4, y0, y1, &ents, sal.as_mut_ptr(), sal_lo) };
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        if hay_avx2() {
            // SAFETY: AVX2+FMA confirmados; mismas comprobaciones de rango.
            unsafe { self.filas_avx2(h4, w4, y0, y1, &ents, sal.as_mut_ptr(), sal_lo) };
            return Ok(());
        }
        // SAFETY: mismas comprobaciones de rango; el respaldo no usa instrucciones especiales.
        unsafe { self.filas_gen::<Esc, 1>(h4, w4, y0, y1, &ents, sal.as_mut_ptr(), sal_lo) };
        Ok(())
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn filas_gen<O: Op, const MR: usize>(&self, h4: usize, w4: usize, y0: usize, y1: usize, ents: &[EntRep; 3], sal: *mut f32, sal_lo: usize) {
        for y in y0..y1 {
            let fila = sal.add((y - sal_lo) * w4 * BLOQUE);
            for (rep, e) in self.reps.iter().zip(ents.iter()) {
                rep.fila::<O, MR>(y, h4 >> rep.sh, w4 >> rep.sh, e.datos.as_ptr(), e.lo, fila);
            }
            if self.relu {
                for x in 0..w4 {
                    let p = fila.add(x * BLOQUE);
                    O::guarda(p, O::relu(O::carga(p)));
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn filas_avx512(&self, h4: usize, w4: usize, y0: usize, y1: usize, ents: &[EntRep; 3], sal: *mut f32, sal_lo: usize) {
        self.filas_gen::<Z512, 8>(h4, w4, y0, y1, ents, sal, sal_lo)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn filas_avx2(&self, h4: usize, w4: usize, y0: usize, y1: usize, ents: &[EntRep; 3], sal: *mut f32, sal_lo: usize) {
        self.filas_gen::<Y256, 4>(h4, w4, y0, y1, ents, sal, sal_lo)
    }
}
