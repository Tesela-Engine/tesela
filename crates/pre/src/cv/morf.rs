//! Morfología u8 de un canal con el borde por defecto de OpenCV (dilate: 0, erode: 255).
use ocr::Imagen;

/// Dilate (`max`) o erode (min) con un rectángulo `kx` x `ky` anclado en el centro (`k/2`).
pub fn rect(g: &Imagen, kx: usize, ky: usize, max: bool) -> Imagen {
    if kx == 3 && ky == 3 && g.ancho >= 2 && g.alto >= 2 {
        return if max { rect3::<true>(g) } else { rect3::<false>(g) };
    }
    let (h, w) = (g.alto, g.ancho);
    let borde = if max { 0u8 } else { 255u8 };
    let comb = |a: u8, b: u8| if max { a.max(b) } else { a.min(b) };
    // horizontal
    let ax = (kx / 2) as isize;
    let mut tmp = rutinas::memoria::ceros_o_panico::<u8>(h * w);
    if kx == 1 {
        tmp.copy_from_slice(&g.datos);
    } else if kx > 3 {
        // van Herk / Gil-Werman: máximos (o mínimos) por bloques de kx hacia delante y hacia atrás, 3 comparaciones por píxel
        let n = w + kx - 1;
        let mut linea = vec![borde; n];
        let (mut pre, mut suf) = (vec![0u8; n], vec![0u8; n]);
        for y in 0..h {
            linea.fill(borde);
            // posición p de `linea` = columna p - ax de la fila: la ventana de x (columnas x-ax..x-ax+kx-1) empieza en la posición x
            let desde = ax as usize;
            linea[desde..desde + w].copy_from_slice(&g.datos[y * w..(y + 1) * w]);
            for b in (0..n).step_by(kx) {
                let fin = (b + kx).min(n);
                pre[b] = linea[b];
                for i in b + 1..fin {
                    pre[i] = comb(pre[i - 1], linea[i]);
                }
                suf[fin - 1] = linea[fin - 1];
                for i in (b..fin - 1).rev() {
                    suf[i] = comb(suf[i + 1], linea[i]);
                }
            }
            for x in 0..w {
                tmp[y * w + x] = comb(suf[x], pre[x + kx - 1]);
            }
        }
    } else {
        for y in 0..h {
            let fila = &g.datos[y * w..(y + 1) * w];
            for x in 0..w {
                let a = x as isize - ax;
                let mut m = borde;
                for i in a.max(0)..(a + kx as isize).min(w as isize) {
                    m = comb(m, fila[i as usize]);
                }
                tmp[y * w + x] = m;
            }
        }
    }
    if ky == 1 {
        return Imagen { alto: h, ancho: w, canales: 1, datos: tmp };
    }
    let ay = (ky / 2) as isize;
    let mut sal = rutinas::memoria::ceros_o_panico::<u8>(h * w);
    for y in 0..h {
        let a = y as isize - ay;
        let (lo, hi) = (a.max(0) as usize, (a + ky as isize).min(h as isize) as usize);
        let dst = &mut sal[y * w..(y + 1) * w];
        dst.fill(borde);
        for yy in lo..hi {
            let f = &tmp[yy * w..(yy + 1) * w];
            for (d, &v) in dst.iter_mut().zip(f) {
                *d = comb(*d, v);
            }
        }
    }
    Imagen { alto: h, ancho: w, canales: 1, datos: sal }
}

/// 3x3 de un solo recorrido por filas (mismo resultado que la ruta general; borde = elemento neutro del operador).
fn rect3<const MAX: bool>(g: &Imagen) -> Imagen {
    #[inline(always)]
    fn comb<const MAX: bool>(a: u8, b: u8) -> u8 {
        if MAX { a.max(b) } else { a.min(b) }
    }
    let (h, w) = (g.alto, g.ancho);
    let mut sal = rutinas::memoria::ceros_o_panico::<u8>(h * w);
    let mut v = vec![0u8; w];
    for y in 0..h {
        let r1 = &g.datos[y * w..(y + 1) * w];
        v.copy_from_slice(r1);
        if y > 0 {
            for (d, &a) in v.iter_mut().zip(&g.datos[(y - 1) * w..y * w]) {
                *d = comb::<MAX>(*d, a);
            }
        }
        if y + 1 < h {
            for (d, &a) in v.iter_mut().zip(&g.datos[(y + 1) * w..(y + 2) * w]) {
                *d = comb::<MAX>(*d, a);
            }
        }
        let fila = &mut sal[y * w..(y + 1) * w];
        fila[0] = comb::<MAX>(v[0], v[1]);
        fila[w - 1] = comb::<MAX>(v[w - 2], v[w - 1]);
        for (((d, &a), &b), &c) in fila[1..w - 1].iter_mut().zip(&v[..w - 2]).zip(&v[1..w - 1]).zip(&v[2..]) {
            *d = comb::<MAX>(comb::<MAX>(a, b), c);
        }
    }
    Imagen { alto: h, ancho: w, canales: 1, datos: sal }
}

pub fn dilatar(g: &Imagen, kx: usize, ky: usize) -> Imagen {
    rect(g, kx, ky, true)
}

pub fn erosionar(g: &Imagen, kx: usize, ky: usize) -> Imagen {
    rect(g, kx, ky, false)
}

/// `cv2.morphologyEx(MORPH_CLOSE)` con rectángulo: dilate y luego erode.
pub fn cierre(g: &Imagen, kx: usize, ky: usize) -> Imagen {
    erosionar(&dilatar(g, kx, ky), kx, ky)
}
