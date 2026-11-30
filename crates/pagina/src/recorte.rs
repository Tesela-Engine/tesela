//! Ajuste vertical del recorte a la banda de tinta (`legereocr/motores/recorte.py::ajustar_vertical`).
//!
//! La caja del detector es más alta que el texto; el recorte se ajusta a la banda de tinta para que el rec vea la misma
//! razón texto/alto. Devuelve el rango de filas a conservar, sin copiar el recorte.
use ocr::Imagen;

use crate::espacios::otsu;

pub const MARGEN_TINTA: f64 = 0.15;
const RACHA_REGLA: f64 = 0.5;
const CONTRASTE_MIN_POLARIDAD: f64 = 40.0;

/// `cv2.cvtColor(BGR2GRAY)`: punto fijo de OpenCV (1868 B + 9617 G + 4899 R + 2^13) >> 14.
pub fn gris(rc: &Imagen) -> Vec<u8> {
    if rc.canales == 1 {
        return rc.datos.clone();
    }
    rc.datos
        .chunks_exact(rc.canales)
        .map(|p| ((p[0] as u32 * 1868 + p[1] as u32 * 9617 + p[2] as u32 * 4899 + 8192) >> 14) as u8)
        .collect()
}

fn histograma(g: &[u8]) -> [u64; 256] {
    let mut h = [0u64; 256];
    for &v in g {
        h[v as usize] += 1;
    }
    h
}

/// `np.percentile(a, q)` para u8 (interpolación lineal) desde el histograma.
fn percentil(hist: &[u64; 256], n: u64, q: f64) -> f64 {
    let virtual_ = (n - 1) as f64 * (q / 100.0);
    let previo = (virtual_.floor() as i64).clamp(0, n as i64 - 1) as u64;
    let siguiente = (previo + 1).min(n - 1);
    let t = virtual_ - previo as f64;
    let valor = |k: u64| -> f64 {
        let mut acum = 0u64;
        for (v, &c) in hist.iter().enumerate() {
            acum += c;
            if acum > k {
                return v as f64;
            }
        }
        255.0
    };
    let (va, vb) = (valor(previo), valor(siguiente));
    let diff = vb - va;
    let r = va + diff * t;
    if t >= 0.5 { vb - diff * (1.0 - t) } else { r }
}

/// Mediana exacta de u8 desde el histograma (promedio de los dos centrales si `n` es par).
fn mediana_hist(hist: &[u64; 256], n: u64) -> f64 {
    let buscar = |k: u64| -> f64 {
        let mut acum = 0u64;
        for (v, &c) in hist.iter().enumerate() {
            acum += c;
            if acum > k {
                return v as f64;
            }
        }
        255.0
    };
    (buscar((n - 1) / 2) + buscar(n / 2)) / 2.0
}

/// `medida_polaridad` + `fondo_oscuro(...)[0]`: el borde del recorte es más oscuro que el umbral de Otsu.
pub fn fondo_oscuro(g: &[u8], h: usize, w: usize) -> bool {
    if h < 6 || w < 6 {
        return false;
    }
    let t = otsu(g) as usize;
    let hist = histograma(g);
    let n = g.len() as u64;
    let n_osc: u64 = hist[..=t].iter().sum();
    if n_osc == 0 || n_osc == n {
        return false; // contraste 0
    }
    let s_osc: f64 = (0..=t).map(|v| hist[v] as f64 * v as f64).sum();
    let s_tot: f64 = (0..256).map(|v| hist[v] as f64 * v as f64).sum();
    let contraste = (s_tot - s_osc) / (n - n_osc) as f64 - s_osc / n_osc as f64;
    let frac_oscura = n_osc as f64 / n as f64;
    if contraste < CONTRASTE_MIN_POLARIDAD || frac_oscura < 0.5 {
        return false;
    }
    let b = (h / 8).max(1);
    let mut hb = [0u64; 256];
    let mut nb = 0u64;
    let mut sumar = |v: u8| {
        hb[v as usize] += 1;
        nb += 1;
    };
    for y in 0..b {
        g[y * w..(y + 1) * w].iter().for_each(|&v| sumar(v));
    }
    for y in h - b..h {
        g[y * w..(y + 1) * w].iter().for_each(|&v| sumar(v));
    }
    for y in 0..h {
        g[y * w..y * w + b].iter().for_each(|&v| sumar(v));
        g[y * w + w - b..(y + 1) * w].iter().for_each(|&v| sumar(v));
    }
    mediana_hist(&hb, nb) < t as f64
}

fn racha_mayor(fila: &[bool]) -> usize {
    let (mut mejor, mut actual) = (0usize, 0usize);
    for &v in fila {
        if v {
            actual += 1;
            mejor = mejor.max(actual);
        } else {
            actual = 0;
        }
    }
    mejor
}

fn es_tachado(perfil: &[f64], cont: &[bool], h: usize) -> Vec<bool> {
    let mut res = vec![false; h];
    let max_no_cont = perfil.iter().zip(cont).filter(|(_, c)| !**c).map(|(p, _)| *p).fold(f64::NEG_INFINITY, f64::max);
    let max_no_cont = if max_no_cont.is_finite() { max_no_cont } else { 0.0 };
    let piso = 0.25 * max_no_cont.max(1e-9);
    let texto: Vec<bool> = perfil.iter().map(|&p| p < 0.8 && p >= piso).collect();
    let g = ((0.08 * h as f64).round_ties_even() as usize).max(2);
    let mut y = 0;
    while y < h {
        if cont[y] {
            let ini = y;
            while y + 1 < h && cont[y + 1] {
                y += 1;
            }
            let fin = y;
            let arriba = texto[ini.saturating_sub(g)..ini].iter().any(|&v| v);
            let abajo = texto[(fin + 1).min(h)..(fin + 1 + g).min(h)].iter().any(|&v| v);
            if arriba && abajo {
                res[ini..=fin].iter_mut().for_each(|v| *v = true);
            }
        }
        y += 1;
    }
    res
}

/// Rango `[y0, y1)` de filas que `ajustar_vertical` conserva, o `None` si deja el recorte tal cual.
pub fn rango_vertical(rc: &Imagen, margen: f64) -> Option<(usize, usize)> {
    let (h, w) = (rc.alto, rc.ancho);
    let mut g = gris(rc);
    if h < 16 || w < h || g.len() != h * w {
        return None;
    }
    if fondo_oscuro(&g, h, w) {
        g.iter_mut().for_each(|v| *v = 255 - *v);
    }
    let hist = histograma(&g);
    let n = g.len() as u64;
    let fondo = percentil(&hist, n, 90.0);
    let tinta = percentil(&hist, n, 2.0);
    if fondo - tinta < 40.0 {
        return None;
    }
    let corte = (fondo + tinta) / 2.0;
    let osc: Vec<bool> = g.iter().map(|&v| (v as f64) < corte).collect();
    let mut cols = vec![0usize; w];
    for y in 0..h {
        for x in 0..w {
            if osc[y * w + x] {
                cols[x] += 1;
            }
        }
    }
    let no_regla: Vec<bool> = cols.iter().map(|&c| (c as f64 / h as f64) < 0.85).collect();
    let n_no = no_regla.iter().filter(|&&v| v).count();
    if n_no == 0 {
        return None;
    }
    let mut perfil: Vec<f64> = (0..h)
        .map(|y| {
            let s = (0..w).filter(|&x| no_regla[x] && osc[y * w + x]).count();
            s as f64 / n_no as f64
        })
        .collect();
    let mut cont = vec![false; h];
    for y in 0..h {
        if perfil[y] >= 0.8 {
            cont[y] = racha_mayor(&osc[y * w..(y + 1) * w]) as f64 >= RACHA_REGLA * w as f64;
        }
    }
    if cont.iter().any(|&v| v) {
        let tach = es_tachado(&perfil, &cont, h);
        let mut anular: Vec<bool> = cont.iter().zip(&tach).map(|(&c, &t)| c && !t).collect();
        let d = ((0.05 * h as f64).round_ties_even() as usize).max(1);
        let base = anular.clone();
        for y in 0..h {
            if !anular[y] && perfil[y] >= 0.8 {
                let (a, b) = (y.saturating_sub(d), (y + d).min(h - 1));
                if base[a..=b].iter().any(|&v| v) {
                    anular[y] = true;
                }
            }
        }
        for y in 0..h {
            if anular[y] {
                perfil[y] = 0.0;
            }
        }
    }
    let pmax = perfil.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let nucleo: Vec<bool> = perfil.iter().map(|&p| p >= 0.25 * pmax).collect();
    let mut mejor: Option<(usize, usize, f64)> = None;
    let mut y = 0;
    while y < h {
        if nucleo[y] {
            let ini = y;
            while y + 1 < h && nucleo[y + 1] {
                y += 1;
            }
            let suma: f64 = perfil[ini..=y].iter().sum();
            if mejor.is_none_or(|(_, _, s)| suma > s) {
                mejor = Some((ini, y, suma));
            }
        }
        y += 1;
    }
    let (mut a, mut b, _) = mejor?;
    while a > 0 && perfil[a - 1] > 0.01 {
        a -= 1;
    }
    while b < h - 1 && perfil[b + 1] > 0.01 {
        b += 1;
    }
    if !(a as f64 <= h as f64 / 2.0 && h as f64 / 2.0 <= (b + 1) as f64) {
        return None;
    }
    let m = (margen * (b - a + 1) as f64).round_ties_even() as usize;
    let y0 = a.saturating_sub(m);
    let y1 = (b + 1 + m).min(h);
    if (y1 - y0) as f64 >= 0.9 * h as f64 {
        return None;
    }
    Some((y0, y1))
}

/// `ajustar_vertical`: el recorte recortado a la banda de tinta (o el mismo si no aplica).
pub fn ajustar_vertical(rc: Imagen, margen: f64) -> Imagen {
    match rango_vertical(&rc, margen) {
        Some((y0, y1)) => {
            let fila = rc.ancho * rc.canales;
            Imagen { alto: y1 - y0, ancho: rc.ancho, canales: rc.canales, datos: rutinas::memoria::copia(&rc.datos[y0 * fila..y1 * fila]).unwrap_or_else(|e| panic!("recorte: {e}")) }
        }
        None => rc,
    }
}

const FRAC_REGLA: f64 = 0.85;
const FONDO_CLARO_MAX: f64 = 0.30;
const MARGEN_CORTE: i64 = 2;

/// Columnas `[x0, x1]` del recorte entintadas en >= 85 % de su alto y finas (`bandas_regla`).
fn bandas_regla(g: &[u8], h: usize, w: usize) -> Vec<(usize, usize)> {
    if h < 12 || w < h {
        return Vec::new();
    }
    let hist = histograma(g);
    let n = g.len() as u64;
    let (fondo, tinta) = (percentil(&hist, n, 90.0), percentil(&hist, n, 2.0));
    if fondo - tinta < 40.0 {
        return Vec::new();
    }
    let corte = (fondo + tinta) / 2.0;
    let oscuro = |y: usize, x: usize| (g[y * w + x] as f64) < corte;
    let y0 = (0.04 * h as f64) as usize;
    let y1 = ((0.96 * h as f64).ceil() as usize).max(y0 + 1).min(h);
    let cuenta = (y1 - y0) as f64;
    let candidatas: Vec<bool> = (0..w).map(|x| (y0..y1).filter(|&y| oscuro(y, x)).count() as f64 / cuenta >= FRAC_REGLA).collect();
    let mut bandas = Vec::new();
    let mut x = 0;
    while x < w {
        if candidatas[x] {
            let ini = x;
            while x + 1 < w && candidatas[x + 1] {
                x += 1;
            }
            if (x - ini + 1) as f64 <= (3.0f64).max(0.2 * h as f64) {
                bandas.push((ini, x));
            }
        }
        x += 1;
    }
    if !bandas.is_empty() {
        let mut fuera = vec![true; w];
        for &(a, b) in &bandas {
            for f in fuera.iter_mut().take((b + 2).min(w)).skip(a.saturating_sub(1)) {
                *f = false;
            }
        }
        let n_fuera = fuera.iter().filter(|&&f| f).count();
        let oscuro_fuera = if n_fuera == 0 {
            1.0
        } else {
            let mut c = 0usize;
            for y in 0..h {
                for x in 0..w {
                    if fuera[x] && oscuro(y, x) {
                        c += 1;
                    }
                }
            }
            c as f64 / (h * n_fuera) as f64
        };
        if oscuro_fuera >= FONDO_CLARO_MAX {
            return Vec::new();
        }
    }
    bandas
}

fn sub_caja(c: &ocr::det::Caja, fa: f32, fb: f32) -> ocr::det::Caja {
    let (p0, p1, p2, p3) = (c[0], c[1], c[2], c[3]);
    let lerp = |a: [f32; 2], b: [f32; 2], f: f32| [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
    [lerp(p0, p1, fa), lerp(p0, p1, fb), lerp(p3, p2, fb), lerp(p3, p2, fa)]
}

/// `partir_en_reglas` para UNA caja horizontal con su recorte `rc`: las piezas entre reglas verticales, o `None` si la
/// caja pasa intacta (sin reglas, o todos los tramos descartados).
pub fn partir_en_reglas(caja: &ocr::det::Caja, rc: &Imagen) -> Option<Vec<ocr::det::Caja>> {
    let (h, w) = (rc.alto, rc.ancho);
    let g = gris(rc);
    if g.len() != h * w {
        return None;
    }
    let bandas = bandas_regla(&g, h, w);
    if bandas.is_empty() {
        return None;
    }
    let mut cortes: Vec<(i64, i64)> = Vec::new();
    let mut ini = 0i64;
    for &(a, b) in &bandas {
        cortes.push((ini, a as i64 - 1 - MARGEN_CORTE));
        ini = b as i64 + 1 + MARGEN_CORTE;
    }
    cortes.push((ini, w as i64 - 1));
    let hist = histograma(&g);
    let n = g.len() as u64;
    let umbral = (percentil(&hist, n, 90.0) + percentil(&hist, n, 2.0)) / 2.0;
    let mut piezas = Vec::new();
    for (a, b) in cortes {
        let ancho = b - a + 1;
        if (ancho as f64) < 0.35 * h as f64 {
            continue;
        }
        let (au, bu) = (a as usize, b as usize);
        let mut tinta = 0usize;
        for y in 0..h {
            tinta += g[y * w + au..y * w + bu + 1].iter().filter(|&&v| (v as f64) < umbral).count();
        }
        if (tinta as f64) < 0.02 * h as f64 * ancho as f64 {
            continue;
        }
        piezas.push(sub_caja(caja, (a as f64 / w as f64) as f32, ((b + 1) as f64 / w as f64) as f32));
    }
    if piezas.is_empty() { None } else { Some(piezas) }
}

/// Una caja es vertical (el recorte se rota) si alto/ancho >= 1.5, medidos con las normas de los lados.
pub fn es_vertical(c: &ocr::det::Caja) -> bool {
    let d = |a: [f32; 2], b: [f32; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
    let ancho = d(c[0], c[1]).max(d(c[2], c[3]));
    let alto = d(c[0], c[3]).max(d(c[1], c[2]));
    alto / ancho.max(1.0) >= 1.5
}
