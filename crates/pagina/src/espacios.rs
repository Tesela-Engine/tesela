//! Espacios por geometría de tinta (`legereocr/motores/espacios.py`): recupera el espacio que el CTC no emite entre dos
//! caracteres separados por un hueco ancho. Solo entre caracteres latinos (U+0000..U+024F).

pub const UMBRAL_DEFECTO: f64 = 1.5;
const MAX_LATIN: u32 = 0x250;

/// Umbral de Otsu como `cv2.threshold(..., THRESH_OTSU)` sobre u8: devuelve el nivel `t` (tinta = valor <= t).
pub fn otsu(gris: &[u8]) -> u8 {
    let mut h = [0u32; 256];
    for &g in gris {
        h[g as usize] += 1;
    }
    let n = gris.len() as f64;
    if n == 0.0 {
        return 0;
    }
    let escala = 1.0 / n;
    let mu: f64 = (0..256).map(|i| i as f64 * h[i] as f64 * escala).sum();
    let (mut mu1, mut q1, mut max_sigma, mut max_val) = (0f64, 0f64, 0f64, 0u8);
    let eps = f32::EPSILON as f64;
    for i in 0..256usize {
        let p = h[i] as f64 * escala;
        mu1 *= q1;
        q1 += p;
        let q2 = 1.0 - q1;
        if q1.min(q2) < eps || q1.max(q2) > 1.0 - eps {
            continue;
        }
        mu1 = (mu1 + i as f64 * p) / q1;
        let mu2 = (mu - q1 * mu1) / q2;
        let sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2);
        if sigma > max_sigma {
            max_sigma = sigma;
            max_val = i as u8;
        }
    }
    max_val
}

/// Índices `i` tras los que va un espacio. `tensor`: `[3][48][ancho_lote]` normalizado a [-1, 1]; `pasos`: paso de tiempo
/// de cada carácter; `t`: pasos de tiempo totales de la salida del rec.
pub fn indices_a_insertar(caracteres: &[&str], pasos: &[usize], t: usize, tensor: &[f32], ancho_lote: usize, ancho_contenido: usize, umbral: f64) -> Vec<usize> {
    let n = caracteres.len();
    if n < 2 || pasos.len() != n {
        return vec![];
    }
    let cx: Vec<f64> = pasos.iter().map(|&p| (p as f64 + 0.5) * (ancho_lote as f64 / t.max(1) as f64)).collect();
    let no_esp: Vec<usize> = (0..n).filter(|&i| caracteres[i] != " ").collect();
    if no_esp.len() < 2 {
        return vec![];
    }
    let pitch = ((cx[no_esp[no_esp.len() - 1]] - cx[no_esp[0]]) / (no_esp.len() - 1) as f64).max(1.0);
    let w = ancho_contenido.max(1);
    if w < 4 {
        return vec![];
    }
    let plano = 48 * ancho_lote;
    // crece con el ancho de la línea. Corre dentro del `catch_unwind` de la línea: el pánico con «sin memoria» es el
    // error de esa página, no un aborto del proceso
    let mut gris = rutinas::memoria::ceros_o_panico::<u8>(48 * w);
    for y in 0..48 {
        for x in 0..w {
            let i = y * ancho_lote + x;
            let m = (tensor[i] + tensor[plano + i] + tensor[2 * plano + i]) / 3.0f32;
            let g = m * 0.5f32 + 0.5f32;
            gris[y * w + x] = (g * 255.0f32).clamp(0.0, 255.0) as u8;
        }
    }
    let t_otsu = otsu(&gris);
    let con_tinta: Vec<bool> = (0..w).map(|x| (0..48).any(|y| gris[y * w + x] <= t_otsu)).collect();
    let Some(primero) = con_tinta.iter().position(|&b| b) else { return vec![] };
    let ultimo = con_tinta.iter().rposition(|&b| b).unwrap_or(primero);
    let mut vacias: Vec<(usize, usize)> = Vec::new();
    let mut x = 0;
    while x < w {
        if !con_tinta[x] {
            let ini = x;
            while x < w && !con_tinta[x] {
                x += 1;
            }
            if ini > primero && x <= ultimo {
                vacias.push((ini, x));
            }
        } else {
            x += 1;
        }
    }
    if vacias.is_empty() {
        return vec![];
    }
    let primer_car = |s: &str| s.chars().next().map(|c| c as u32).unwrap_or(0);
    let mut salida = Vec::new();
    for i in 0..n - 1 {
        let (a, b) = (caracteres[i], caracteres[i + 1]);
        if a == " " || b == " " || primer_car(a) >= MAX_LATIN || primer_car(b) >= MAX_LATIN {
            continue;
        }
        let (x0, x1) = (cx[i], cx[i + 1]);
        let mut mejor = 0usize;
        for &(ini, fin) in &vacias {
            let centro = (ini + fin) as f64 / 2.0;
            if fin as f64 > x0 && (ini as f64) < x1 && x0 - 2.0 < centro && centro < x1 + 2.0 {
                mejor = mejor.max(fin - ini);
            }
        }
        if mejor as f64 / pitch > umbral {
            salida.push(i);
        }
    }
    salida
}
