//! Posproceso de página como `legereocr/post`: filtro de dudosas, orden de lectura (XY-cut) y des-guionado.
use crate::motor::Lineas;
use crate::orden::{self, Item};

/// `post.confianza._es_dudosa`: confianza bajo el umbral (o NaN), texto vacío o un único carácter no alfanumérico.
pub fn es_dudosa(l: &Lineas, umbral: f32) -> bool {
    if !(l.confianza >= umbral) {
        return true;
    }
    let t = l.texto.trim();
    if t.is_empty() {
        return true;
    }
    let mut cs = t.chars();
    matches!((cs.next(), cs.next()), (Some(c), None) if !c.is_alphanumeric())
}

/// Envolvente `[x0, y0, x1, y1]` de la caja de cuatro puntos.
pub fn envolvente(l: &Lineas) -> [f64; 4] {
    envolvente_caja(&l.caja)
}

/// Envolvente `[x0, y0, x1, y1]` de una caja de cuatro puntos.
pub fn envolvente_caja(caja: &ocr::det::Caja) -> [f64; 4] {
    let mut e = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for p in caja {
        e[0] = e[0].min(p[0] as f64);
        e[1] = e[1].min(p[1] as f64);
        e[2] = e[2].max(p[0] as f64);
        e[3] = e[3].max(p[1] as f64);
    }
    e
}

const GUIONES: [char; 3] = ['-', '\u{2010}', '\u{00AD}'];
const SOLAPE_X_MINIMO: f64 = 0.30;
const FACTOR_HUECO_VERTICAL: f64 = 1.5;

fn se_pueden_unir(a: &Lineas, b: &Lineas) -> bool {
    let ta = a.texto.trim_end();
    let cs: Vec<char> = ta.chars().collect();
    if cs.len() < 2 || !GUIONES.contains(&cs[cs.len() - 1]) || !cs[cs.len() - 2].is_alphabetic() {
        return false;
    }
    let tb = b.texto.trim_start();
    let Some(inicial) = tb.chars().next() else { return false };
    if !(inicial.is_alphabetic() && inicial.is_lowercase()) {
        return false;
    }
    let (ca, cb) = (envolvente(a), envolvente(b));
    let menor = (ca[2] - ca[0]).min(cb[2] - cb[0]);
    if menor <= 0.0 {
        return false;
    }
    let inter = ca[2].min(cb[2]) - ca[0].max(cb[0]);
    if inter / menor <= SOLAPE_X_MINIMO {
        return false;
    }
    let (centro_a, centro_b) = ((ca[1] + ca[3]) / 2.0, (cb[1] + cb[3]) / 2.0);
    if !(centro_b > centro_a) {
        return false;
    }
    let alto_mayor = (ca[3] - ca[1]).max(cb[3] - cb[1]);
    cb[1] - ca[3] <= FACTOR_HUECO_VERTICAL * alto_mayor
}

fn unir(a: &Lineas, b: &Lineas) -> Lineas {
    let mut texto = a.texto.trim_end().to_string();
    texto.pop();
    texto.push_str(b.texto.trim_start());
    let (ca, cb) = (envolvente(a), envolvente(b));
    let (x0, y0, x1, y1) = (ca[0].min(cb[0]) as f32, ca[1].min(cb[1]) as f32, ca[2].max(cb[2]) as f32, ca[3].max(cb[3]) as f32);
    Lineas { caja: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], texto, confianza: a.confianza.min(b.confianza), volteada: a.volteada, dudosa: false, detalle: a.detalle.iter().chain(b.detalle.iter()).cloned().collect() }
}

/// `post.fusion.fusionar`: une líneas partidas por guion de fin de renglón y normaliza los espacios.
pub fn fusionar(lineas: Vec<Lineas>) -> Vec<Lineas> {
    let mut fusionadas: Vec<Lineas> = Vec::with_capacity(lineas.len());
    let mut it = lineas.into_iter().peekable();
    while let Some(mut actual) = it.next() {
        while it.peek().is_some_and(|s| se_pueden_unir(&actual, s)) {
            if let Some(s) = it.next() {
                actual = unir(&actual, &s);
            }
        }
        fusionadas.push(actual);
    }
    for l in &mut fusionadas {
        let t = l.texto.split_whitespace().collect::<Vec<_>>().join(" ");
        if t != l.texto {
            l.texto = t;
        }
    }
    fusionadas
}

/// Filtra, ordena y fusiona: las buenas en orden de lectura primero; las dudosas al final en su orden de detección.
/// Devuelve `(líneas, cuántas dudosas)`.
pub fn posprocesar(lineas: Vec<Lineas>, umbral: f32, ancho: usize, alto: usize, ordenar: bool, des_guionar: bool) -> (Vec<Lineas>, usize) {
    let (mut buenas, dudosas): (Vec<Lineas>, Vec<Lineas>) = lineas.into_iter().partition(|l| !es_dudosa(l, umbral));
    if ordenar {
        let items: Vec<Item> = buenas.iter().map(|l| Item { caja: envolvente(l), texto: l.texto.clone() }).collect();
        let orden = orden::ordenar(&items, ancho as f64, alto as f64);
        let mut tomadas: Vec<Option<Lineas>> = buenas.into_iter().map(Some).collect();
        buenas = orden.into_iter().filter_map(|i| tomadas[i].take()).collect();
    }
    if des_guionar {
        buenas = fusionar(buenas);
    }
    let n = dudosas.len();
    buenas.extend(dudosas);
    (buenas, n)
}
