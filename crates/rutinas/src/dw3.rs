//! Depthwise 3x3 de paso vertical 1, pad izquierdo 1 y pads superior/inferior/derecho 0 o 1 (el del reconocedor; los
//! pads verticales de 0 son los de las franjas interiores del det, que así dan los mismos bits que la imagen entera), sin residual y con epílogo ninguna/ReLU/HardSwish:
//! dos filas de salida por mosaico comparten sus filas de entrada (4 filas de entrada para 2 de salida) y las filas
//! fuera de la imagen se sustituyen por una fila de ceros, de modo que el mosaico no tiene casos de borde verticales.
//! Salió de la búsqueda: 0.68-0.72× el tiempo de la ruta general en
//! las formas reales del rec. Admite paso horizontal 1 y 2.
//!
//! Orden de suma por elemento fijo (ky mayor, kx menor) y sin dependencia de nada externo: determinista bit a bit.
#![allow(unsafe_op_in_unsafe_fn)]
use crate::epilogo::Activacion;
use crate::{BLOQUE, Geom};
use core::arch::x86_64::*;

/// Ancho máximo de entrada de esta ruta.: la fila de ceros era un búfer POR HILO que crecía con el ancho de la
/// entrada (w·16 f32) con `resize` (aborto si no cabía) y no se soltaba nunca: tras una entrada ancha, cada hilo del
/// pool que corrió una banda retenía una fila del tamaño de la entrada. Ahora es una sola fila de solo lectura para todo
/// el proceso, de tamaño fijo (512 KiB); las entradas más anchas van por la ruta general de la depthwise.
pub(crate) const ANCHO_MAX: usize = 8192;

/// La fila de ceros compartida (`ANCHO_MAX`·16 f32; nunca se escribe).: un `static` en `.bss` y no una reserva
/// perezosa: un `vec!` en el primer uso del proceso abortaba si esos 512 KiB no cabían.
fn fila_ceros() -> &'static [f32] {
    static CERO: [f32; ANCHO_MAX * BLOQUE] = [0.0; ANCHO_MAX * BLOQUE];
    &CERO
}

/// ¿Esta capa cabe en la ruta de dos filas?
pub(crate) fn elegible(g: &Geom, act: Activacion, hay_residual: bool) -> bool {
    g.kh == 3
        && g.kw == 3
        && g.sh == 1
        && (g.sw == 1 || g.sw == 2)
        && g.pt <= 1
        && g.pl == 1
        && g.pb <= 1
        && g.pr <= 1
        && !hay_residual
        && matches!(act, Activacion::Ninguna | Activacion::Relu | Activacion::HardSwish)
}

/// Dimensiones y pasos de bloque de una llamada.
pub(crate) struct Forma {
    pub h: usize,
    pub w: usize,
    pub oh: usize,
    pub ow: usize,
    pub sw: usize,
    pub pt: usize,
    pub bloques: usize,
    pub cbs_in: usize,
    pub cbs_out: usize,
    pub cb0: usize,
    pub cb1: usize,
    pub y0: usize,
    pub y1: usize,
}

/// SAFETY: AVX-512F confirmado; `ent` admite `bloques` planos de `h*w*16` f32 con paso `cbs_in`, `sal` lo mismo con
/// `oh*ow*16` y `cbs_out`; `pk` admite `bloques*144` f32 y `a16`/`b16` `bloques*16` (los comprobó el llamador).
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn ejecutar(f: &Forma, act: Activacion, ent: *const f32, sal: *mut f32, pk: *const f32, a16: *const f32, b16: *const f32) {
    let c = fila_ceros();
    // El llamador solo entra con `w <= ANCHO_MAX` (`depthwise.rs`): la fila cubre una fila de entrada entera.
    assert!(f.w * BLOQUE <= c.len(), "dw3: ancho {} sobre el máximo {ANCHO_MAX}", f.w);
    let cero = c.as_ptr();
    match act {
        Activacion::Relu => todo::<1>(f, cero, ent, sal, pk, a16, b16),
        Activacion::HardSwish => todo::<2>(f, cero, ent, sal, pk, a16, b16),
        _ => todo::<0>(f, cero, ent, sal, pk, a16, b16),
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn todo<const ACT: u8>(f: &Forma, cero: *const f32, ent: *const f32, sal: *mut f32, pk: *const f32, a16: *const f32, b16: *const f32) {
    for cb in f.cb0..f.cb1 {
        let ib = ent.add(cb * f.cbs_in);
        let ob = sal.add(cb * f.cbs_out);
        let wp = pk.add(cb * 144);
        let (a, b) = (_mm512_loadu_ps(a16.add(cb * BLOQUE)), _mm512_loadu_ps(b16.add(cb * BLOQUE)));
        if f.sw == 1 {
            plano::<ACT, 6, 1>(f, cero, ib, ob, wp, a, b);
        } else {
            plano::<ACT, 6, 2>(f, cero, ib, ob, wp, a, b);
        }
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn cierra<const ACT: u8>(acc: __m512, a: __m512, b: __m512) -> __m512 {
    let v = _mm512_fmadd_ps(acc, a, b);
    match ACT {
        1 => _mm512_max_ps(v, _mm512_setzero_ps()),
        2 => {
            let t = _mm512_min_ps(_mm512_max_ps(_mm512_fmadd_ps(v, _mm512_set1_ps(1.0 / 6.0), _mm512_set1_ps(0.5)), _mm512_setzero_ps()), _mm512_set1_ps(1.0));
            _mm512_mul_ps(v, t)
        }
        _ => v,
    }
}

/// Columnas de salida interiores `[lo, hi)`: todas sus tomas horizontales caen dentro de la imagen.
fn interior(w: usize, sw: usize, ow: usize) -> (usize, usize) {
    if w < 2 {
        return (ow, ow);
    }
    let lo = 1.min(ow);
    let hi = ((w - 2) / sw + 1).min(ow);
    if lo < hi { (lo, hi) } else { (ow, ow) }
}

/// Punteros a las tres filas de entrada de la fila de salida `oy` (fuera de la imagen: la fila de ceros).
#[inline]
unsafe fn filas3(f: &Forma, cero: *const f32, ib: *const f32, oy: usize) -> [*const f32; 3] {
    let mut r = [cero; 3];
    for ky in 0..3 {
        let iy = (oy + ky) as isize - f.pt as isize;
        if iy >= 0 && (iy as usize) < f.h {
            r[ky] = ib.add(iy as usize * f.w * BLOQUE);
        }
    }
    r
}

/// Un píxel de salida con comprobación de columnas.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn px<const ACT: u8>(filas: &[*const f32; 3], w: usize, x: usize, sw: usize, wp: *const f32, a: __m512, b: __m512) -> __m512 {
    let mut acc = _mm512_setzero_ps();
    for ky in 0..3 {
        for kx in 0..3 {
            let ix = (x * sw + kx) as isize - 1;
            if ix >= 0 && (ix as usize) < w {
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(filas[ky].add(ix as usize * BLOQUE)), _mm512_loadu_ps(wp.add((ky * 3 + kx) * BLOQUE)), acc);
            }
        }
    }
    cierra::<ACT>(acc, a, b)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn columnas<const ACT: u8>(f: &Forma, filas: &[*const f32; 3], x0: usize, x1: usize, wp: *const f32, a: __m512, b: __m512, orow: *mut f32) {
    for x in x0..x1 {
        _mm512_storeu_ps(orow.add(x * BLOQUE), px::<ACT>(filas, f.w, x, f.sw, wp, a, b));
    }
}

/// Mosaico interior de MR píxeles de UNA fila, una carga por toma (paso horizontal cualquiera).
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn tile_gen<const ACT: u8, const MR: usize, const SW: usize>(filas: &[*const f32; 3], x: usize, wp: *const f32, a: __m512, b: __m512, o: *mut f32) {
    let mut acc = [_mm512_setzero_ps(); MR];
    for ky in 0..3 {
        for kx in 0..3 {
            let wv = _mm512_loadu_ps(wp.add((ky * 3 + kx) * BLOQUE));
            for m in 0..MR {
                acc[m] = _mm512_fmadd_ps(_mm512_loadu_ps(filas[ky].offset((((x + m) * SW + kx) as isize - 1) * BLOQUE as isize)), wv, acc[m]);
            }
        }
    }
    for m in 0..MR {
        _mm512_storeu_ps(o.add(m * BLOQUE), cierra::<ACT>(acc[m], a, b));
    }
}

/// Mosaico interior de DOS filas de salida (`f0` y `f1` = fila siguiente) y MR píxeles: 4 filas de entrada distintas,
/// cada vector de entrada cargado una vez por fila.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn tile2<const ACT: u8, const MR: usize, const SW: usize>(f0: &[*const f32; 3], f1: &[*const f32; 3], x: usize, wp: *const f32, a: __m512, b: __m512, o0: *mut f32, o1: *mut f32) {
    let z = _mm512_setzero_ps();
    let (mut s0, mut s1) = ([z; MR], [z; MR]);
    let filas = [f0[0], f0[1], f0[2], f1[2]];
    for i in 0..4 {
        let rp = filas[i].add((x * SW - 1) * BLOQUE);
        let mut v = [z; 16];
        for j in 0..SW * (MR - 1) + 3 {
            v[j] = _mm512_loadu_ps(rp.add(j * BLOQUE));
        }
        for kx in 0..3 {
            if i <= 2 {
                let w = _mm512_loadu_ps(wp.add((i * 3 + kx) * BLOQUE));
                for m in 0..MR {
                    s0[m] = _mm512_fmadd_ps(v[SW * m + kx], w, s0[m]);
                }
            }
            if i >= 1 {
                let w = _mm512_loadu_ps(wp.add(((i - 1) * 3 + kx) * BLOQUE));
                for m in 0..MR {
                    s1[m] = _mm512_fmadd_ps(v[SW * m + kx], w, s1[m]);
                }
            }
        }
    }
    for m in 0..MR {
        _mm512_storeu_ps(o0.add(m * BLOQUE), cierra::<ACT>(s0[m], a, b));
        _mm512_storeu_ps(o1.add(m * BLOQUE), cierra::<ACT>(s1[m], a, b));
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn plano<const ACT: u8, const MR: usize, const SW: usize>(f: &Forma, cero: *const f32, ib: *const f32, ob: *mut f32, wp: *const f32, a: __m512, b: __m512) {
    let (lo, hi) = interior(f.w, SW, f.ow);
    let mut oy = f.y0;
    while oy < f.y1 {
        let f0 = filas3(f, cero, ib, oy);
        let o0 = ob.add(oy * f.ow * BLOQUE);
        if oy + 1 < f.y1 {
            let f1 = filas3(f, cero, ib, oy + 1);
            let o1 = o0.add(f.ow * BLOQUE);
            columnas::<ACT>(f, &f0, 0, lo, wp, a, b, o0);
            columnas::<ACT>(f, &f1, 0, lo, wp, a, b, o1);
            let mut x = lo;
            while x + MR <= hi {
                tile2::<ACT, MR, SW>(&f0, &f1, x, wp, a, b, o0.add(x * BLOQUE), o1.add(x * BLOQUE));
                x += MR;
            }
            columnas::<ACT>(f, &f0, x, f.ow, wp, a, b, o0);
            columnas::<ACT>(f, &f1, x, f.ow, wp, a, b, o1);
            oy += 2;
        } else {
            columnas::<ACT>(f, &f0, 0, lo, wp, a, b, o0);
            let mut x = lo;
            while x + MR <= hi {
                tile_gen::<ACT, MR, SW>(&f0, x, wp, a, b, o0.add(x * BLOQUE));
                x += MR;
            }
            columnas::<ACT>(f, &f0, x, f.ow, wp, a, b, o0);
            oy += 1;
        }
    }
}
