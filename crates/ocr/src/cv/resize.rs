//! `cv2.resize(img, (ancho, alto))` con INTER_LINEAR sobre uint8, bit a bit como OpenCV 4.11.
//!
//! Punto fijo de 11 bits. Horizontal: se anula la fracción fuera del borde (`sx < 0` o `sx >= ancho - 1`).
//! Vertical: la fracción NO se anula; solo se recortan los índices de fila (por eso las filas de borde de una
//! ampliación salen distintas). La pasada vertical es la de SIMD: `((b0*(S0>>4))>>16 + (b1*(S1>>4))>>16 + 2) >> 2`.
use crate::{Error, Imagen};

const BITS: i32 = 11;
const ESCALA: f32 = (1 << BITS) as f32;

#[derive(Clone, Copy)]
struct Tap {
    i0: usize,
    i1: usize,
    a0: i32,
    a1: i32,
}

#[inline]
fn redondear(v: f32) -> i32 {
    // saturate_cast<short>(float) = cvRound (mitad al par) acotado a i16
    (v.round_ties_even() as i32).clamp(-32768, 32767)
}

fn taps(n_src: usize, n_dst: usize, vertical: bool) -> Vec<Tap> {
    let escala = n_src as f64 / n_dst as f64;
    (0..n_dst)
        .map(|d| {
            let fx = ((d as f64 + 0.5) * escala - 0.5) as f32;
            let mut s = fx.floor() as i64;
            let mut f = fx - s as f32;
            if !vertical {
                if s < 0 {
                    f = 0.0;
                    s = 0;
                }
                if s >= n_src as i64 - 1 {
                    f = 0.0;
                    s = n_src as i64 - 1;
                }
            }
            let max = n_src as i64 - 1;
            Tap {
                i0: s.clamp(0, max) as usize,
                i1: (s + 1).clamp(0, max) as usize,
                a0: redondear((1.0 - f) * ESCALA),
                a1: redondear(f * ESCALA),
            }
        })
        .collect()
}

/// Calcula las filas `rango` del destino en `salida` (`rango.len() * ancho * canales` bytes).
fn filas(src: &Imagen, tx: &[Tap], ty: &[Tap], rango: std::ops::Range<usize>, salida: &mut [u8]) {
    let c = src.canales;
    let fila_n = tx.len() * c;
    // caché de dos filas horizontales (i32) por índice de fila de origen
    let mut cache: [(usize, Vec<i32>); 2] = [(usize::MAX, vec![0; fila_n]), (usize::MAX, vec![0; fila_n])];
    let horizontal = |fila: usize, out: &mut [i32]| {
        let s = src.fila(fila);
        if c == 3 {
            for (o, t) in out.chunks_exact_mut(3).zip(tx) {
                let (p0, p1) = (&s[t.i0 * 3..t.i0 * 3 + 3], &s[t.i1 * 3..t.i1 * 3 + 3]);
                o[0] = p0[0] as i32 * t.a0 + p1[0] as i32 * t.a1;
                o[1] = p0[1] as i32 * t.a0 + p1[1] as i32 * t.a1;
                o[2] = p0[2] as i32 * t.a0 + p1[2] as i32 * t.a1;
            }
        } else {
            for (dx, t) in tx.iter().enumerate() {
                for k in 0..c {
                    out[dx * c + k] = s[t.i0 * c + k] as i32 * t.a0 + s[t.i1 * c + k] as i32 * t.a1;
                }
            }
        }
    };
    for (n, dy) in rango.enumerate() {
        let t = ty[dy];
        let necesarias = [t.i0, t.i1];
        for &fila in &necesarias {
            if cache[0].0 != fila && cache[1].0 != fila {
                // si la casilla 0 guarda la otra fila necesaria, se usa la 1
                let v = if necesarias.contains(&cache[0].0) { 1 } else { 0 };
                horizontal(fila, &mut cache[v].1);
                cache[v].0 = fila;
            }
        }
        let s0 = if cache[0].0 == t.i0 { &cache[0].1 } else { &cache[1].1 };
        let s1 = if cache[0].0 == t.i1 { &cache[0].1 } else { &cache[1].1 };
        let fila_dst = &mut salida[n * fila_n..(n + 1) * fila_n];
        for ((d, &a), &b) in fila_dst.iter_mut().zip(s0.iter()).zip(s1.iter()) {
            let v = ((t.a0 * (a >> 4)) >> 16) + ((t.a1 * (b >> 4)) >> 16);
            *d = ((v + 2) >> 2).clamp(0, 255) as u8;
        }
    }
}

/// Redimensiona con interpolación lineal. `ancho`/`alto` > 0.
pub fn redimensionar_lineal(src: &Imagen, ancho: usize, alto: usize) -> Result<Imagen, Error> {
    redimensionar_lineal_par(src, ancho, alto, 1)
}

/// Igual, repartiendo bloques de filas del destino entre `hilos` hilos (el resultado no depende del reparto).
pub fn redimensionar_lineal_par(src: &Imagen, ancho: usize, alto: usize, hilos: usize) -> Result<Imagen, Error> {
    if src.alto == 0 || src.ancho == 0 || ancho == 0 || alto == 0 {
        return Err(Error::Formato("redimensionar con dimensión cero".into()));
    }
    let mut dst = Imagen::nueva(alto, ancho, src.canales)?;
    let tx = taps(src.ancho, ancho, false);
    let ty = taps(src.alto, alto, true);
    let fila_n = ancho * src.canales;
    if hilos <= 1 || alto < 4 * hilos {
        filas(src, &tx, &ty, 0..alto, &mut dst.datos);
    } else {
        let por = alto.div_ceil(hilos);
        std::thread::scope(|s| {
            for (i, trozo) in dst.datos.chunks_mut(por * fila_n).enumerate() {
                let (tx, ty) = (&tx, &ty);
                s.spawn(move || filas(src, tx, ty, i * por..i * por + trozo.len() / fila_n, trozo));
            }
        });
    }
    Ok(dst)
}
