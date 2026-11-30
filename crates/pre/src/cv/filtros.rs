//! Filtros y estadísticas de OpenCV/numpy sobre planos u8: mediana 3x3, gaussiano de punto fijo, laplaciano, media y desviación,
//! percentiles exactos por histograma y el desenfoque de caja en f32.
use ocr::Imagen;

#[inline]
/// `cv2.medianBlur(x, 3)` (borde replicado) sobre un plano: mediana de 9 por (máx. de mínimos, mediana de medianas, mín. de máximos).
pub fn mediana3(g: &Imagen) -> Imagen {
    let (h, w) = (g.alto, g.ancho);
    let mut sal = rutinas::memoria::ceros_o_panico::<u8>(h * w);
    let (mut lo, mut me, mut hi) = (vec![0u8; w + 2], vec![0u8; w + 2], vec![0u8; w + 2]);
    let med3 = |a: u8, b: u8, c: u8| a.max(b).min(a.min(b).max(c));
    for y in 0..h {
        let r0 = &g.datos[y.saturating_sub(1) * w..][..w];
        let r1 = &g.datos[y * w..][..w];
        let r2 = &g.datos[(y + 1).min(h - 1) * w..][..w];
        for x in 0..w {
            let (a, b, c) = (r0[x], r1[x], r2[x]);
            lo[x + 1] = a.min(b).min(c);
            hi[x + 1] = a.max(b).max(c);
            me[x + 1] = med3(a, b, c);
        }
        (lo[0], me[0], hi[0]) = (lo[1], me[1], hi[1]);
        (lo[w + 1], me[w + 1], hi[w + 1]) = (lo[w], me[w], hi[w]);
        let fila = &mut sal[y * w..(y + 1) * w];
        for x in 0..w {
            let maxlo = lo[x].max(lo[x + 1]).max(lo[x + 2]);
            let minhi = hi[x].min(hi[x + 1]).min(hi[x + 2]);
            let medme = med3(me[x], me[x + 1], me[x + 2]);
            fila[x] = med3(maxlo, medme, minhi);
        }
    }
    Imagen { alto: h, ancho: w, canales: 1, datos: sal }
}

fn nucleo_gauss(sigma: f64, n: usize) -> Vec<i64> {
    let m = (n as f64 - 1.0) / 2.0;
    let k: Vec<f64> = (0..n).map(|i| (-0.5 * (i as f64 - m).powi(2) / (sigma * sigma)).exp()).collect();
    let s: f64 = k.iter().sum();
    let mut acum = 0.0f64;
    let mut previo = 0i64;
    let mut c = Vec::with_capacity(n);
    for v in k {
        acum += v / s;
        let r = (acum * 256.0).round_ties_even() as i64;
        c.push(r - previo);
        previo = r;
    }
    c
}

fn reflejo(i: isize, n: usize) -> usize {
    let n = n as isize;
    if n == 1 {
        return 0;
    }
    let mut i = i;
    while i < 0 || i >= n {
        i = if i < 0 { -i } else { 2 * (n - 1) - i };
    }
    i as usize
}

/// `cv2.GaussianBlur(x, (0, 0), sigma)` u8 (punto fijo de 8 bits, borde REFLECT_101).
pub fn gauss_u8(g: &Imagen, sigma: f64) -> Imagen {
    let n = ((sigma * 6.0 + 1.0).round_ties_even() as usize) | 1;
    let r = (n / 2) as isize;
    let c: Vec<u32> = nucleo_gauss(sigma, n).iter().map(|&v| v as u32).collect();
    let (h, w) = (g.alto, g.ancho);
    // horizontal: ventana directa en el interior, índices reflejados solo en los bordes (suma <= 255 * 256 cabe en u32)
    let mut tmp = rutinas::memoria::ceros_o_panico::<u32>(h * w);
    let nr = r as usize;
    for y in 0..h {
        let fila = &g.datos[y * w..(y + 1) * w];
        let dst = &mut tmp[y * w..(y + 1) * w];
        for x in 0..w {
            if x >= nr && x + nr < w {
                let ven = &fila[x - nr..x - nr + n];
                dst[x] = ven.iter().zip(&c).map(|(&v, &k)| v as u32 * k).sum();
            } else {
                let mut s = 0u32;
                for (i, &k) in c.iter().enumerate() {
                    s += k * fila[reflejo(x as isize + i as isize - r, w)] as u32;
                }
                dst[x] = s;
            }
        }
    }
    // vertical: acumulación fila a fila (vectorizable); u32 alcanza porque tmp <= 65280 y la suma de pesos es 256
    let mut sal = rutinas::memoria::ceros_o_panico::<u8>(h * w);
    let mut acc = vec![0u32; w];
    for y in 0..h {
        acc.fill(0);
        for (i, &k) in c.iter().enumerate() {
            let yy = reflejo(y as isize + i as isize - r, h);
            let fila = &tmp[yy * w..(yy + 1) * w];
            for (a, &t) in acc.iter_mut().zip(fila) {
                *a += k * t;
            }
        }
        for (d, &a) in sal[y * w..(y + 1) * w].iter_mut().zip(&acc) {
            *d = ((a + (1 << 15)) >> 16).min(255) as u8;
        }
    }
    Imagen { alto: h, ancho: w, canales: 1, datos: sal }
}

/// `(media, desviación)` de `cv2.meanStdDev` sobre un plano u8.
pub fn media_desv(g: &[u8]) -> (f64, f64) {
    let n = g.len() as f64;
    let (mut s, mut s2) = (0u64, 0u64);
    for &v in g {
        s += v as u64;
        s2 += v as u64 * v as u64;
    }
    let m = s as f64 / n;
    (m, (s2 as f64 / n - m * m).max(0.0).sqrt())
}

/// Desviación estándar de `cv2.Laplacian(g, CV_16S, ksize=3)` (núcleo [[2,0,2],[0,-8,0],[2,0,2]], REFLECT_101).
pub fn laplaciano3_desv(g: &Imagen) -> f64 {
    let (h, w) = (g.alto, g.ancho);
    let (mut s, mut s2) = (0i64, 0i64);
    for y in 0..h {
        let (ya, yb) = (if y == 0 { 1.min(h - 1) } else { y - 1 }, if y + 1 == h { h.saturating_sub(2) } else { y + 1 });
        for x in 0..w {
            let (xa, xb) = (if x == 0 { 1.min(w - 1) } else { x - 1 }, if x + 1 == w { w.saturating_sub(2) } else { x + 1 });
            let p = |yy: usize, xx: usize| g.datos[yy * w + xx] as i64;
            let v = 2 * (p(ya, xa) + p(ya, xb) + p(yb, xa) + p(yb, xb)) - 8 * p(y, x);
            s += v;
            s2 += v * v;
        }
    }
    let n = (h * w) as f64;
    let m = s as f64 / n;
    (s2 as f64 / n - m * m).max(0.0).sqrt()
}

/// Media de `|a - b|` (`cv2.mean(cv2.absdiff(a, b))`).
pub fn media_absdiff(a: &[u8], b: &[u8]) -> f64 {
    let s: u64 = a.iter().zip(b).map(|(&x, &y)| (x as i32 - y as i32).unsigned_abs() as u64).sum();
    s as f64 / a.len() as f64
}

/// `np.percentile(x, q)` (método lineal, giro de `_lerp` desde t >= 0.5) para `x` ya ordenado.
pub fn percentil_ordenado(ord: &[f64], q: f64) -> f64 {
    let n = ord.len();
    let virt = (n as f64 - 1.0) * (q / 100.0);
    let previo = (virt.floor().max(0.0) as usize).min(n - 1);
    let sig = (previo + 1).min(n - 1);
    let t = virt - previo as f64;
    let (a, b) = (ord[previo], ord[sig]);
    let d = b - a;
    if t >= 0.5 { b - d * (1.0 - t) } else { a + d * t }
}

/// `percentil.percentil(x, q)` para u8: histograma exacto.
pub fn percentil_u8(datos: &[u8], q: f64) -> f64 {
    percentiles_u8(datos, &[q])[0]
}

pub fn percentiles_u8(datos: &[u8], qs: &[f64]) -> Vec<f64> {
    let mut hist = [0u64; 256];
    for &v in datos {
        hist[v as usize] += 1;
    }
    let mut acum = [0u64; 256];
    let mut s = 0u64;
    for i in 0..256 {
        s += hist[i];
        acum[i] = s;
    }
    let n = datos.len();
    let valor = |idx: usize| acum.partition_point(|&a| a <= idx as u64) as f64;
    qs.iter()
        .map(|&q| {
            let virt = (n as f64 - 1.0) * (q / 100.0);
            let previo = (virt.floor().max(0.0) as usize).min(n - 1);
            let sig = (previo + 1).min(n - 1);
            let t = virt - previo as f64;
            let (a, b) = (valor(previo), valor(sig));
            let d = b - a;
            if t >= 0.5 { b - d * (1.0 - t) } else { a + d * t }
        })
        .collect()
}

/// `cv2.blur(x, (3, 3), BORDER_REPLICATE)` sobre f32 (suma en f64 y escala 1/9, como `boxFilter`).
pub fn caja3_f32(x: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut sal = rutinas::memoria::ceros_o_panico::<f32>(h * w);
    for y in 0..h {
        for xx in 0..w {
            let mut s = 0.0f64;
            for dy in -1..=1isize {
                let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                for dx in -1..=1isize {
                    let x2 = (xx as isize + dx).clamp(0, w as isize - 1) as usize;
                    s += x[yy * w + x2] as f64;
                }
            }
            sal[y * w + xx] = (s * (1.0 / 9.0)) as f32;
        }
    }
    sal
}
