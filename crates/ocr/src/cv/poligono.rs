//! `cv2.fillPoly(mascara, [poligono], 1)` (LINE_8, sin desplazamiento) con el mismo recorrido de aristas de
//! OpenCV: bordes con Bresenham de `LineIterator` y relleno por tramos entre cruces (coma fija 16 bits).

const XY_SHIFT: i32 = 16;
const XY_ONE: i64 = 1 << XY_SHIFT;

struct Arista {
    y0: i32,
    y1: i32,
    x: i64,
    dx: i64,
    sig: usize,
}

const NADA: usize = usize::MAX;

/// Traza de `Line` (8-conexa, de izquierda a derecha) sobre `mascara` de `ancho` x `alto`.
fn linea(mascara: &mut [u8], ancho: usize, alto: usize, mut p1: [i64; 2], mut p2: [i64; 2]) {
    if p1[0] > p2[0] {
        std::mem::swap(&mut p1, &mut p2);
    }
    let dx = p2[0] - p1[0];
    let dy_con_signo = p2[1] - p1[1];
    let dy = dy_con_signo.abs();
    let paso_y = if dy_con_signo < 0 { -1 } else { 1 };
    let empinada = dy > dx;
    let (mayor, menor) = if empinada { (dy, dx) } else { (dx, dy) };
    let mut err = mayor - 2 * menor;
    let mas = 2 * mayor;
    let menos = -2 * menor;
    let (mut x, mut y) = (p1[0], p1[1]);
    for _ in 0..=mayor {
        if x >= 0 && y >= 0 && (x as usize) < ancho && (y as usize) < alto {
            mascara[y as usize * ancho + x as usize] = 1;
        }
        let menor_ahora = err < 0;
        err += menos + if menor_ahora { mas } else { 0 };
        if empinada {
            y += paso_y;
            if menor_ahora {
                x += 1;
            }
        } else {
            x += 1;
            if menor_ahora {
                y += paso_y;
            }
        }
    }
}

/// Rellena con 1 el polígono (vértices enteros) en `mascara` (`alto` x `ancho`).
pub fn rellenar_poligono(mascara: &mut [u8], alto: usize, ancho: usize, pts: &[[i32; 2]]) {
    let n = pts.len();
    if n < 3 {
        // cv2.fillPoly con 1-2 puntos solo dibuja la línea
        if n == 2 {
            linea(mascara, ancho, alto, [pts[0][0] as i64, pts[0][1] as i64], [pts[1][0] as i64, pts[1][1] as i64]);
        } else if n == 1 && pts[0][0] >= 0 && pts[0][1] >= 0 && (pts[0][0] as usize) < ancho && (pts[0][1] as usize) < alto {
            mascara[pts[0][1] as usize * ancho + pts[0][0] as usize] = 1;
        }
        return;
    }
    let mut aristas: Vec<Arista> = Vec::with_capacity(n + 2);
    let mut p0 = [(pts[n - 1][0] as i64) << XY_SHIFT, pts[n - 1][1] as i64];
    for p in pts {
        let p1 = [(p[0] as i64) << XY_SHIFT, p[1] as i64];
        let t0 = [(p0[0] + (XY_ONE >> 1)) >> XY_SHIFT, p0[1]];
        let t1 = [(p1[0] + (XY_ONE >> 1)) >> XY_SHIFT, p1[1]];
        linea(mascara, ancho, alto, t0, t1);
        if p0[1] != p1[1] {
            let (y0, y1, x) = if p0[1] < p1[1] { (p0[1], p1[1], p0[0]) } else { (p1[1], p0[1], p1[0]) };
            aristas.push(Arista { y0: y0 as i32, y1: y1 as i32, x, dx: (p1[0] - p0[0]) / (p1[1] - p0[1]), sig: NADA });
        }
        p0 = p1;
    }
    let total = aristas.len();
    if total < 2 {
        return;
    }
    let (mut y_min, mut y_max) = (i32::MAX, i32::MIN);
    for a in &aristas {
        y_min = y_min.min(a.y0);
        y_max = y_max.max(a.y1);
    }
    let _ = y_min;
    aristas.sort_by(|a, b| a.y0.cmp(&b.y0).then(a.x.cmp(&b.x)).then(a.dx.cmp(&b.dx)));
    // centinela (y0 = MAX) y nodo cabeza `tmp`
    aristas.push(Arista { y0: i32::MAX, y1: 0, x: 0, dx: 0, sig: NADA });
    aristas.push(Arista { y0: 0, y1: 0, x: 0, dx: 0, sig: NADA });
    let tmp = total + 1;
    let mut i = 0usize;
    let mut e = i;
    y_max = y_max.min(alto as i32);
    let mut y = aristas[e].y0;
    while y < y_max {
        let mut prelast = tmp;
        let mut last = aristas[tmp].sig;
        let mut dibujar = false;
        let cortar = y < 0;
        while last != NADA || aristas[e].y0 == y {
            if last != NADA && aristas[last].y1 == y {
                // la arista termina: se saca de la lista activa
                let sig = aristas[last].sig;
                aristas[prelast].sig = sig;
                last = sig;
                continue;
            }
            let keep_prelast = prelast;
            if last != NADA && (aristas[e].y0 > y || aristas[last].x < aristas[e].x) {
                prelast = last;
                last = aristas[last].sig;
            } else if i < total {
                aristas[prelast].sig = e;
                aristas[e].sig = last;
                prelast = e;
                i += 1;
                e = i;
            } else {
                break;
            }
            if dibujar {
                if !cortar {
                    let (xk, xp) = (aristas[keep_prelast].x, aristas[prelast].x);
                    let (x1, x2) = if xk > xp {
                        (((xp + XY_ONE - 1) >> XY_SHIFT) as i64, (xk >> XY_SHIFT) as i64)
                    } else {
                        (((xk + XY_ONE - 1) >> XY_SHIFT) as i64, (xp >> XY_SHIFT) as i64)
                    };
                    if x1 < ancho as i64 && x2 >= 0 {
                        let a = x1.max(0) as usize;
                        let b = x2.min(ancho as i64 - 1);
                        if b >= a as i64 {
                            for px in a..=b as usize {
                                mascara[y as usize * ancho + px] = 1;
                            }
                        }
                    }
                }
                let dk = aristas[keep_prelast].dx;
                aristas[keep_prelast].x += dk;
                let dp = aristas[prelast].dx;
                aristas[prelast].x += dp;
            }
            dibujar = !dibujar;
        }
        // ordenamiento burbuja de la lista activa por x
        let mut keep_prelast = NADA;
        let mut sort_flag = false;
        loop {
            let mut prelast = tmp;
            let mut last = aristas[tmp].sig;
            while last != keep_prelast && last != NADA && aristas[last].sig != NADA {
                let te = aristas[last].sig;
                if aristas[last].x > aristas[te].x {
                    aristas[prelast].sig = te;
                    aristas[last].sig = aristas[te].sig;
                    aristas[te].sig = last;
                    prelast = te;
                    sort_flag = true;
                } else {
                    prelast = last;
                    last = te;
                }
            }
            keep_prelast = prelast;
            if !(sort_flag && keep_prelast != aristas[tmp].sig && keep_prelast != tmp) {
                break;
            }
        }
        y += 1;
    }
}
