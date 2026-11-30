//! `cv2.resize(INTER_AREA)` u8 para reducir: tablas de pesos de `computeResizeAreaTab` y acumulación en f32 como
//! `ResizeArea_Invoker`; los factores enteros siguen `ResizeAreaFast`.
use ocr::Imagen;

struct Peso {
    si: usize,
    di: usize,
    alpha: f32,
}

fn tabla(ssize: usize, dsize: usize, escala: f64) -> Vec<Peso> {
    // a lo sumo un peso por píxel de origen más dos por píxel de destino; reservado de una vez, falible (pánico
    // con mensaje, que la página atrapa) y sin crecer a saltos.
    let mut tab = rutinas::memoria::con_capacidad_o_panico(ssize.saturating_add(dsize.saturating_mul(2)));
    for dx in 0..dsize {
        let fsx1 = dx as f64 * escala;
        let fsx2 = fsx1 + escala;
        let ancho_celda = escala.min(ssize as f64 - fsx1);
        let mut sx1 = fsx1.ceil() as i64;
        let mut sx2 = fsx2.floor() as i64;
        sx2 = sx2.min(ssize as i64 - 1);
        sx1 = sx1.min(sx2);
        if sx1 as f64 - fsx1 > 1e-3 {
            tab.push(Peso { si: (sx1 - 1) as usize, di: dx, alpha: ((sx1 as f64 - fsx1) / ancho_celda) as f32 });
        }
        for sx in sx1..sx2 {
            tab.push(Peso { si: sx as usize, di: dx, alpha: (1.0 / ancho_celda) as f32 });
        }
        if fsx2 - sx2 as f64 > 1e-3 {
            tab.push(Peso { si: sx2 as usize, di: dx, alpha: ((fsx2 - sx2 as f64).min(1.0).min(ancho_celda) / ancho_celda) as f32 });
        }
    }
    tab
}

/// Redondeo a par de un f32 con |v| < 2^22 sin llamar a libm (número mágico 1.5·2^23).
#[inline]
pub fn redondear_f32(v: f32) -> f32 {
    const M: f32 = 12582912.0;
    (v + M) - M
}

#[inline]
fn a_u8(v: f32) -> u8 {
    (redondear_f32(v.clamp(-1.0, 256.0)) as i32).clamp(0, 255) as u8
}

/// Camino de un canal: la pasada horizontal con hasta `K` tomas por columna destino en arreglos separados (las que sobran
/// llevan peso 0, que no cambia la suma en f32) y el reparto de filas destino entre hilos.
fn plano_no_entero(src: &Imagen, xtab: &[Peso], ytab: &[Peso], dst: &mut Imagen) {
    let (sw, ancho, alto) = (src.ancho, dst.ancho, dst.alto);
    let mut cuenta = vec![0usize; ancho];
    for t in xtab {
        cuenta[t.di] += 1;
    }
    let k = cuenta.iter().copied().max().unwrap_or(1).max(1);
    let mut idx = rutinas::memoria::ceros_o_panico::<u32>(k * ancho);
    let mut alfa = rutinas::memoria::ceros_o_panico::<f32>(k * ancho);
    let mut lleno = vec![0usize; ancho];
    for t in xtab {
        let j = lleno[t.di];
        lleno[t.di] += 1;
        idx[j * ancho + t.di] = t.si as u32;
        alfa[j * ancho + t.di] = t.alpha;
    }
    // entradas de la tabla vertical por fila destino
    let mut desde = vec![0usize; alto + 1];
    for p in ytab {
        desde[p.di + 1] += 1;
    }
    for d in 0..alto {
        desde[d + 1] += desde[d];
    }
    let (idx, alfa, desde) = (&idx, &alfa, &desde);
    crate::par::franjas_mut(&mut dst.datos, ancho, 32, |d0, trozo| {
        let mut buf = vec![0f32; ancho];
        let mut suma = vec![0f32; ancho];
        let mut ultima = usize::MAX;
        for (n, fila_dst) in trozo.chunks_exact_mut(ancho).enumerate() {
            let d = d0 + n;
            let mut primera = true;
            for p in &ytab[desde[d]..desde[d + 1]] {
                if ultima != p.si {
                    let fila = &src.datos[p.si * sw..(p.si + 1) * sw];
                    horizontal_k(fila, idx, alfa, k, &mut buf);
                    ultima = p.si;
                }
                if primera {
                    for (s, &b) in suma.iter_mut().zip(&buf) {
                        *s = p.alpha * b;
                    }
                    primera = false;
                } else {
                    for (s, &b) in suma.iter_mut().zip(&buf) {
                        *s += p.alpha * b;
                    }
                }
            }
            for (o, &s) in fila_dst.iter_mut().zip(&suma) {
                *o = a_u8(s);
            }
        }
    });
}

#[inline(never)]
fn horizontal_k(fila: &[u8], idx: &[u32], alfa: &[f32], k: usize, buf: &mut [f32]) {
    let ancho = buf.len();
    match k {
        2 => horizontal_fijo::<2>(fila, idx, alfa, buf),
        3 => horizontal_fijo::<3>(fila, idx, alfa, buf),
        4 => horizontal_fijo::<4>(fila, idx, alfa, buf),
        5 => horizontal_fijo::<5>(fila, idx, alfa, buf),
        _ => {
            for dx in 0..ancho {
                let mut acc = 0.0f32;
                for j in 0..k {
                    acc += fila[idx[j * ancho + dx] as usize] as f32 * alfa[j * ancho + dx];
                }
                buf[dx] = acc;
            }
        }
    }
}

#[inline(always)]
fn horizontal_fijo<const K: usize>(fila: &[u8], idx: &[u32], alfa: &[f32], buf: &mut [f32]) {
    let ancho = buf.len();
    for dx in 0..ancho {
        let mut acc = 0.0f32;
        for j in 0..K {
            acc += fila[idx[j * ancho + dx] as usize] as f32 * alfa[j * ancho + dx];
        }
        buf[dx] = acc;
    }
}

/// Reduce `src` a `ancho` x `alto` (<= origen) con INTER_AREA.
pub fn reducir_area(src: &Imagen, ancho: usize, alto: usize) -> Imagen {
    let cn = src.canales;
    let (sw, sh) = (src.ancho, src.alto);
    if ancho == sw && alto == sh {
        return src.clone();
    }
    let escala_x = sw as f64 / ancho as f64;
    let escala_y = sh as f64 / alto as f64;
    let mut dst = Imagen { alto, ancho, canales: cn, datos: rutinas::memoria::ceros_o_panico::<u8>(alto * ancho * cn) };
    if escala_x == escala_x.round() && escala_y == escala_y.round() {
        let (kx, ky) = (escala_x as usize, escala_y as usize);
        let area = (kx * ky) as u32;
        let esc = 1.0f32 / area as f32;
        for dy in 0..alto {
            for dx in 0..ancho {
                for c in 0..cn {
                    let mut s = 0u32;
                    for y in 0..ky {
                        let fila = (dy * ky + y) * sw * cn;
                        for x in 0..kx {
                            s += src.datos[fila + (dx * kx + x) * cn + c] as u32;
                        }
                    }
                    dst.datos[(dy * ancho + dx) * cn + c] = if area.is_power_of_two() { ((s + area / 2) / area) as u8 } else { a_u8(s as f32 * esc) };
                }
            }
        }
        return dst;
    }
    let xtab = tabla(sw, ancho, escala_x);
    let ytab = tabla(sh, alto, escala_y);
    if cn == 1 {
        plano_no_entero(src, &xtab, &ytab, &mut dst);
        return dst;
    }
    let n = ancho * cn;
    // entradas de la tabla horizontal agrupadas por destino (están ordenadas por `di`)
    let mut grupos = vec![(0usize, 0usize); ancho];
    {
        let mut i = 0;
        for (dx, g) in grupos.iter_mut().enumerate() {
            let ini = i;
            while i < xtab.len() && xtab[i].di == dx {
                i += 1;
            }
            *g = (ini, i);
        }
    }
    let mut buf = rutinas::memoria::ceros_o_panico::<f32>(n);
    let mut suma = rutinas::memoria::ceros_o_panico::<f32>(n);
    let mut previo = ytab.first().map(|p| p.di).unwrap_or(0);
    let escribir = |dst: &mut Imagen, dy: usize, suma: &[f32]| {
        for (d, &s) in dst.datos[dy * n..(dy + 1) * n].iter_mut().zip(suma) {
            *d = a_u8(s);
        }
    };
    for p in &ytab {
        let beta = p.alpha;
        let fila = &src.datos[p.si * sw * cn..(p.si + 1) * sw * cn];
        buf.iter_mut().for_each(|v| *v = 0.0);
        if cn == 1 {
            for (dx, &(a, b)) in grupos.iter().enumerate() {
                let mut acc = 0.0f32;
                for t in &xtab[a..b] {
                    acc += fila[t.si] as f32 * t.alpha;
                }
                buf[dx] = acc;
            }
        } else if cn == 3 {
            for (dx, &(a, b)) in grupos.iter().enumerate() {
                let (mut c0, mut c1, mut c2) = (0.0f32, 0.0f32, 0.0f32);
                for t in &xtab[a..b] {
                    let s = &fila[t.si * 3..t.si * 3 + 3];
                    c0 += s[0] as f32 * t.alpha;
                    c1 += s[1] as f32 * t.alpha;
                    c2 += s[2] as f32 * t.alpha;
                }
                buf[dx * 3] = c0;
                buf[dx * 3 + 1] = c1;
                buf[dx * 3 + 2] = c2;
            }
        } else {
            for t in &xtab {
                for c in 0..cn {
                    buf[t.di * cn + c] += fila[t.si * cn + c] as f32 * t.alpha;
                }
            }
        }
        if p.di != previo {
            escribir(&mut dst, previo, &suma);
            for (s, b) in suma.iter_mut().zip(&buf) {
                *s = beta * b;
            }
            previo = p.di;
        } else {
            for (s, b) in suma.iter_mut().zip(&buf) {
                *s += beta * b;
            }
        }
    }
    escribir(&mut dst, previo, &suma);
    dst
}

/// `geometria.reducir_lado`: reduce con INTER_AREA hasta que el lado mayor sea <= `lado_max`; nunca amplía.
pub fn reducir_lado(img: &Imagen, lado_max: usize) -> Imagen {
    let lado = img.alto.max(img.ancho);
    if lado <= lado_max {
        return img.clone();
    }
    let escala = lado_max as f64 / lado as f64;
    let ancho = ((img.ancho as f64 * escala).round_ties_even() as usize).max(1);
    let alto = ((img.alto as f64 * escala).round_ties_even() as usize).max(1);
    reducir_area(img, ancho, alto)
}
