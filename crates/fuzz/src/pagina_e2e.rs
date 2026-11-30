//! Objetivo `pagina_e2e`: un atacante que controla SOLO el documento, de punta a punta.
//!
//! La entrada es `[banderas, dpi, archivo...]`. El archivo (PNG, JPEG o `.npy`) pasa por la página entera del motor
//! persistente (`pagina::Motor`, como `py.Pagina.ocr`): decodificar, pre, det, cajas, recortes, rec, orden, posproceso y el
//! JSON de la CLI. Banderas: bit 0 pre, bit 1 estricto, bits 2-3 el lado del det (0, 32, 960 o «infinito»), bit 4 la
//! imagen llega ya decodificada (la vía de `py`). Contrato: sin pánicos (tampoco los que el motor atrapa por línea), un
//! resultado por página, cajas finitas dentro de la imagen, confianzas en [0, 1], a lo sumo `max_cajas` líneas y un JSON
//! válido. Las mutaciones mezclan bytes crudos, PNG armados a mano (CRC y zlib válidos, cualquier combinación de color,
//! profundidad, entrelazado y filtros) y cambios por trozo de PNG con el CRC rehecho.
use std::cell::OnceCell;
use std::path::PathBuf;

use crate::Objetivo;
use crate::mutar::{self, Azar};

const LADOS: [usize; 4] = [0, 32, 960, usize::MAX / 2];
const DPIS: [u32; 8] = [0, 1, 72, 150, 300, 600, 2400, u32::MAX];

pub struct PaginaE2e {
    motor: OnceCell<Option<(pagina::Motor, pagina::Config)>>,
    dir: PathBuf,
}

impl PaginaE2e {
    pub fn nuevo() -> PaginaE2e {
        PaginaE2e { motor: OnceCell::new(), dir: std::env::temp_dir().join(format!("fuzz_pagina_e2e_{}", std::process::id())) }
    }

    fn motor(&self) -> Option<&(pagina::Motor, pagina::Config)> {
        self.motor
            .get_or_init(|| {
                let m = crate::objetivos::modelos();
                if !m.join("latin_PP-OCRv5_rec_mobile.onnx").exists() || !m.join("PP-OCRv6_tiny_det.onnx").exists() {
                    return None;
                }
                let mut cfg = pagina::Config::nueva(m);
                cfg.trabajadores = 4;
                cfg.en_vuelo = 1;
                cfg.det_trabajadores = 1;
                cfg.det_cache = 2;
                cfg.cache = None;
                let motor = pagina::Motor::nuevo(cfg.clone()).ok()?;
                Some((motor, cfg))
            })
            .as_ref()
    }
}

// --- PNG armado a mano ------------------------------------------------------------------------------------------------

fn crc32(datos: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in datos {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

fn trozo(sal: &mut Vec<u8>, tipo: &[u8; 4], datos: &[u8]) {
    sal.extend_from_slice(&(datos.len() as u32).to_be_bytes());
    let ini = sal.len();
    sal.extend_from_slice(tipo);
    sal.extend_from_slice(datos);
    let c = crc32(&sal[ini..]);
    sal.extend_from_slice(&c.to_be_bytes());
}

/// zlib con bloques «stored» (sin comprimir): válido para cualquier contenido, sin depender de un compresor.
fn zlib_crudo(datos: &[u8]) -> Vec<u8> {
    let mut s = vec![0x78, 0x01];
    let mut trozos = datos.chunks(65535).peekable();
    if trozos.peek().is_none() {
        s.extend_from_slice(&[1, 0, 0, 0xFF, 0xFF]);
    }
    while let Some(t) = trozos.next() {
        s.push(if trozos.peek().is_none() { 1 } else { 0 });
        s.extend_from_slice(&(t.len() as u16).to_le_bytes());
        s.extend_from_slice(&(!(t.len() as u16)).to_le_bytes());
        s.extend_from_slice(t);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &x in datos {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    s.extend_from_slice(&((b << 16) | a).to_be_bytes());
    s
}

fn canales(color: u8) -> usize {
    match color {
        2 => 3,
        4 => 2,
        6 => 4,
        _ => 1,
    }
}

const ANCHOS: [u32; 22] = [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 100, 255, 256, 257, 640, 1000, 3000];
const COMBOS: [(u8, u8); 15] = [(0, 1), (0, 2), (0, 4), (0, 8), (0, 16), (2, 8), (2, 16), (3, 1), (3, 2), (3, 4), (3, 8), (4, 8), (4, 16), (6, 8), (6, 16)];

/// Un PNG con estructura válida (CRC, zlib) y contenido elegido al azar: dimensiones de los bordes, todas las
/// combinaciones de color y profundidad (a veces inválidas), Adam7, filtros 0-5, paleta corta, trozos extra.
fn png_al_azar(az: &mut Azar) -> Vec<u8> {
    let (mut ancho, mut alto) = (ANCHOS[az.hasta(ANCHOS.len())], ANCHOS[az.hasta(ANCHOS.len())]);
    if az.moneda(0.05) {
        (ancho, alto) = if az.moneda(0.5) { (65535, 1) } else { (1, 65535) };
    }
    let (color, prof) = if az.moneda(0.05) { (az.hasta(8) as u8, [1u8, 2, 4, 8, 16, 3][az.hasta(6)]) } else { COMBOS[az.hasta(COMBOS.len())] };
    let entrelazado = if az.moneda(0.02) { 2 } else { az.hasta(2) as u8 };
    let mut sal = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&ancho.to_be_bytes());
    ihdr.extend_from_slice(&alto.to_be_bytes());
    ihdr.extend_from_slice(&[prof, color, 0, 0, entrelazado]);
    trozo(&mut sal, b"IHDR", &ihdr);
    if color == 3 || az.moneda(0.1) {
        let n = if az.moneda(0.2) { az.hasta(300) } else { 1 + az.hasta(256) };
        let pal: Vec<u8> = (0..3 * n).map(|_| az.u64() as u8).collect();
        trozo(&mut sal, b"PLTE", &pal);
        if az.moneda(0.5) {
            let t: Vec<u8> = (0..az.hasta(300)).map(|_| az.u64() as u8).collect();
            trozo(&mut sal, b"tRNS", &t);
        }
    }
    if az.moneda(0.1) {
        trozo(&mut sal, b"acTL", &[0, 0, 0, 1, 0, 0, 0, 0]);
    }
    let bits = canales(color) * prof as usize;
    let pasos: &[(u32, u32, u32, u32)] =
        if entrelazado == 1 { &[(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)] } else { &[(0, 0, 1, 1)] };
    let patron = az.hasta(4);
    let mut crudo = Vec::new();
    for &(x0, y0, dx, dy) in pasos {
        let pw = if ancho > x0 { (ancho - x0).div_ceil(dx) } else { 0 };
        let ph = if alto > y0 { (alto - y0).div_ceil(dy) } else { 0 };
        if pw == 0 || ph == 0 {
            continue;
        }
        let linea = (pw as usize * bits).div_ceil(8);
        for y in 0..ph as usize {
            crudo.push(if az.moneda(0.02) { 5 } else { az.hasta(5) as u8 });
            for x in 0..linea {
                crudo.push(match patron {
                    0 => az.u64() as u8,
                    1 => 0xFF,
                    2 => 0,
                    _ => (((x / 3) ^ (y / 2)) & 1) as u8 * 0xFF,
                });
            }
        }
        if crudo.len() > 48 << 20 {
            break;
        }
    }
    if az.moneda(0.1) {
        crudo.truncate(az.hasta(crudo.len() + 1));
    }
    let z = zlib_crudo(&crudo);
    let partes = 1 + az.hasta(3);
    let paso = z.len().div_ceil(partes).max(1);
    for t in z.chunks(paso) {
        trozo(&mut sal, b"IDAT", t);
    }
    if az.moneda(0.1) {
        trozo(&mut sal, b"fdAT", &[0, 0, 0, 1, 1, 2, 3]);
    }
    if !az.moneda(0.05) {
        trozo(&mut sal, b"IEND", &[]);
    }
    sal
}

/// Cambia un trozo de un PNG (datos del IHDR, de la paleta o del zlib) y rehace su CRC: llega al decodificador.
fn mutar_png(az: &mut Azar, v: &[u8]) -> Option<Vec<u8>> {
    if !v.starts_with(b"\x89PNG\r\n\x1a\n") {
        return None;
    }
    let mut trozos = Vec::new();
    let mut i = 8;
    while i + 12 <= v.len() {
        let n = u32::from_be_bytes([v[i], v[i + 1], v[i + 2], v[i + 3]]) as usize;
        if i + 12 + n > v.len() {
            break;
        }
        let tipo: [u8; 4] = [v[i + 4], v[i + 5], v[i + 6], v[i + 7]];
        trozos.push((tipo, v[i + 8..i + 8 + n].to_vec()));
        i += 12 + n;
    }
    if trozos.is_empty() {
        return None;
    }
    let k = az.hasta(trozos.len());
    let (tipo, d) = &mut trozos[k];
    if &*tipo == b"IHDR" && d.len() == 13 {
        let campo = az.hasta(5);
        match campo {
            0 => d[0..4].copy_from_slice(&ANCHOS[az.hasta(ANCHOS.len())].to_be_bytes()),
            1 => d[4..8].copy_from_slice(&ANCHOS[az.hasta(ANCHOS.len())].to_be_bytes()),
            2 => d[8] = [1u8, 2, 4, 8, 16][az.hasta(5)],
            3 => d[9] = [0u8, 2, 3, 4, 6][az.hasta(5)],
            _ => d[12] = az.hasta(2) as u8,
        }
    } else if !d.is_empty() {
        for _ in 0..1 + az.hasta(4) {
            let p = az.hasta(d.len());
            d[p] = az.u64() as u8;
        }
    }
    let mut sal = b"\x89PNG\r\n\x1a\n".to_vec();
    for (tipo, datos) in &trozos {
        trozo(&mut sal, tipo, datos);
    }
    Some(sal)
}

// --- mutaciones sobre los píxeles: la imagen sigue siendo válida y llega al det, los recortes y el rec -----------------

type Img = ocr::imagen::Imagen;

fn tope_px() -> usize {
    pagina::decod::tope_pixeles().min(1 << 28) as usize
}

/// Rectángulo al azar `(y0, x0, y1, x1)` dentro de `alto × ancho`, no vacío.
fn rect(az: &mut Azar, alto: usize, ancho: usize) -> (usize, usize, usize, usize) {
    let (y0, x0) = (az.hasta(alto), az.hasta(ancho));
    (y0, x0, y0 + 1 + az.hasta(alto - y0), x0 + 1 + az.hasta(ancho - x0))
}

fn nueva(alto: usize, ancho: usize) -> Img {
    Img { alto, ancho, canales: 3, datos: vec![255; alto * ancho * 3] }
}

/// Una edición estructural: rellenar, invertir, reglas, ruido, copiar un bloque, recortar, transponer, escalar o
/// repetir en mosaico (sin pasar del tope de píxeles de la entrada).
fn operar(az: &mut Azar, img: Img) -> Img {
    let (h, w) = (img.alto, img.ancho);
    let mut img = img;
    match az.hasta(10) {
        0 => {
            let (y0, x0, y1, x1) = rect(az, h, w);
            let c = if az.moneda(0.5) { [0u8; 3] } else { [az.u64() as u8, az.u64() as u8, az.u64() as u8] };
            for y in y0..y1 {
                for x in x0..x1 {
                    img.datos[(y * w + x) * 3..][..3].copy_from_slice(&c);
                }
            }
        }
        1 => {
            let (y0, x0, y1, x1) = rect(az, h, w);
            for y in y0..y1 {
                img.datos[(y * w + x0) * 3..(y * w + x1) * 3].iter_mut().for_each(|v| *v = 255 - *v);
            }
        }
        2 | 3 => {
            // reglas: líneas oscuras finas que cruzan el texto (partir_en_reglas, rescate en columna)
            let verticales = az.moneda(0.6);
            let muchas = az.moneda(0.2);
            let n = 1 + az.hasta(if muchas { 400 } else { 12 });
            let grosor = 1 + az.hasta(3);
            let (y0, x0, y1, x1) = rect(az, h, w);
            for _ in 0..n {
                let p = if verticales { x0 + az.hasta(x1 - x0) } else { y0 + az.hasta(y1 - y0) };
                for d in 0..grosor {
                    if verticales && p + d < w {
                        (y0..y1).for_each(|y| img.datos[(y * w + p + d) * 3..][..3].fill(0));
                    } else if !verticales && p + d < h {
                        img.datos[((p + d) * w + x0) * 3..((p + d) * w + x1) * 3].fill(0);
                    }
                }
            }
        }
        4 => {
            let (y0, x0, y1, x1) = rect(az, h, w);
            let umbral = az.hasta(1000) as u64;
            for y in y0..y1 {
                for x in x0..x1 {
                    if az.u64() % 1000 < umbral {
                        img.datos[(y * w + x) * 3..][..3].fill(if az.moneda(0.5) { 0 } else { 255 });
                    }
                }
            }
        }
        5 => {
            // copiar un bloque a otro sitio (texto repetido, solapado o anidado)
            let (y0, x0, y1, x1) = rect(az, h, w);
            let (dy, dx) = (az.hasta(h), az.hasta(w));
            let fuente = img.datos.clone();
            for y in y0..y1 {
                let yd = dy + (y - y0);
                if yd >= h {
                    break;
                }
                let n = (x1 - x0).min(w - dx);
                img.datos[(yd * w + dx) * 3..(yd * w + dx + n) * 3].copy_from_slice(&fuente[(y * w + x0) * 3..(y * w + x0 + n) * 3]);
            }
        }
        6 => {
            let (y0, x0, y1, x1) = rect(az, h, w);
            let mut s = nueva(y1 - y0, x1 - x0);
            for y in y0..y1 {
                s.datos[(y - y0) * s.ancho * 3..(y - y0 + 1) * s.ancho * 3].copy_from_slice(&img.datos[(y * w + x0) * 3..(y * w + x1) * 3]);
            }
            img = s;
        }
        7 => {
            let mut s = nueva(w, h);
            for y in 0..h {
                for x in 0..w {
                    s.datos[(x * h + y) * 3..][..3].copy_from_slice(&img.datos[(y * w + x) * 3..][..3]);
                }
            }
            img = s;
        }
        8 => {
            // escala por vecino más cercano, también deformante (líneas de 1 px de alto, texto estirado)
            const F: [f64; 8] = [0.05, 0.125, 0.25, 0.5, 1.0, 1.5, 2.0, 4.0];
            let (fy, fx) = (F[az.hasta(8)], F[az.hasta(8)]);
            let (mut nh, mut nw) = (((h as f64 * fy) as usize).max(1), ((w as f64 * fx) as usize).max(1));
            while nh * nw > tope_px() {
                (nh, nw) = ((nh / 2).max(1), (nw / 2).max(1));
            }
            let mut s = nueva(nh, nw);
            for y in 0..nh {
                let ys = y * h / nh;
                for x in 0..nw {
                    let xs = x * w / nw;
                    s.datos[(y * nw + x) * 3..][..3].copy_from_slice(&img.datos[(ys * w + xs) * 3..][..3]);
                }
            }
            img = s;
        }
        _ => {
            let (ny, nx) = (1 + az.hasta(4), 1 + az.hasta(4));
            if h * ny * w * nx <= tope_px() {
                let mut s = nueva(h * ny, w * nx);
                for y in 0..h * ny {
                    for k in 0..nx {
                        s.datos[(y * w * nx + k * w) * 3..(y * w * nx + (k + 1) * w) * 3].copy_from_slice(&img.datos[(y % h) * w * 3..(y % h + 1) * w * 3]);
                    }
                }
                img = s;
            }
        }
    }
    img
}

/// PNG RGB de 8 bits sin comprimir (zlib «stored»): rápido y sin depender de un compresor.
fn png_de(img: &Img) -> Vec<u8> {
    let mut crudo = Vec::with_capacity(img.alto * (img.ancho * 3 + 1));
    for fila in img.datos.chunks(img.ancho * 3) {
        crudo.push(0);
        crudo.extend(fila.chunks(3).flat_map(|p| [p[2], p[1], p[0]]));
    }
    let mut sal = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = (img.ancho as u32).to_be_bytes().to_vec();
    ihdr.extend_from_slice(&(img.alto as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    trozo(&mut sal, b"IHDR", &ihdr);
    trozo(&mut sal, b"IDAT", &zlib_crudo(&crudo));
    trozo(&mut sal, b"IEND", &[]);
    sal
}

/// `.npy` 1.0 de `uint8` con forma `(alto, ancho, 3)` (BGR, como lo guarda Legere).
fn npy_de(img: &Img) -> Vec<u8> {
    let mut cab = format!("{{'descr': '|u1', 'fortran_order': False, 'shape': ({}, {}, 3), }}", img.alto, img.ancho);
    while (10 + cab.len() + 1) % 64 != 0 {
        cab.push(' ');
    }
    cab.push('\n');
    let mut sal = b"\x93NUMPY\x01\x00".to_vec();
    sal.extend_from_slice(&(cab.len() as u16).to_le_bytes());
    sal.extend_from_slice(cab.as_bytes());
    sal.extend_from_slice(&img.datos);
    sal
}

fn mutar_pixeles(az: &mut Azar, archivo: &[u8]) -> Option<Vec<u8>> {
    let mut img = pagina::decod::decodificar(archivo, tope_px() as u64).ok()?;
    for _ in 0..1 + az.hasta(3) {
        img = operar(az, img);
    }
    Some(if az.moneda(0.5) { npy_de(&img) } else { png_de(&img) })
}

// --- JSON: validador mínimo (la salida de la CLI tiene que ser JSON estricto) ------------------------------------------

fn json_valido(s: &str) -> Result<(), String> {
    let b = s.as_bytes();
    let mut i = 0usize;
    fn esp(b: &[u8], i: &mut usize) {
        while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') {
            *i += 1;
        }
    }
    fn valor(b: &[u8], i: &mut usize, prof: usize) -> Result<(), String> {
        if prof > 64 {
            return Err("anidado de más".into());
        }
        esp(b, i);
        match b.get(*i) {
            Some(b'{') | Some(b'[') => {
                let cierre = if b[*i] == b'{' { b'}' } else { b']' };
                let objeto = cierre == b'}';
                *i += 1;
                esp(b, i);
                if b.get(*i) == Some(&cierre) {
                    *i += 1;
                    return Ok(());
                }
                loop {
                    if objeto {
                        esp(b, i);
                        cadena(b, i)?;
                        esp(b, i);
                        if b.get(*i) != Some(&b':') {
                            return Err(format!("falta ':' en {i}"));
                        }
                        *i += 1;
                    }
                    valor(b, i, prof + 1)?;
                    esp(b, i);
                    match b.get(*i) {
                        Some(b',') => *i += 1,
                        Some(c) if *c == cierre => {
                            *i += 1;
                            return Ok(());
                        }
                        _ => return Err(format!("se esperaba ',' o cierre en {i}")),
                    }
                }
            }
            Some(b'"') => cadena(b, i),
            Some(b't') if b[*i..].starts_with(b"true") => {
                *i += 4;
                Ok(())
            }
            Some(b'f') if b[*i..].starts_with(b"false") => {
                *i += 5;
                Ok(())
            }
            Some(b'n') if b[*i..].starts_with(b"null") => {
                *i += 4;
                Ok(())
            }
            Some(c) if *c == b'-' || c.is_ascii_digit() => numero(b, i),
            otro => Err(format!("valor inválido en {i}: {otro:?}")),
        }
    }
    fn digitos(b: &[u8], i: &mut usize) -> Result<(), String> {
        let ini = *i;
        while *i < b.len() && b[*i].is_ascii_digit() {
            *i += 1;
        }
        if *i == ini { Err(format!("número sin dígitos en {ini}")) } else { Ok(()) }
    }
    fn numero(b: &[u8], i: &mut usize) -> Result<(), String> {
        if b[*i] == b'-' {
            *i += 1;
        }
        digitos(b, i)?;
        if b.get(*i) == Some(&b'.') {
            *i += 1;
            digitos(b, i)?;
        }
        if matches!(b.get(*i), Some(b'e') | Some(b'E')) {
            *i += 1;
            if matches!(b.get(*i), Some(b'+') | Some(b'-')) {
                *i += 1;
            }
            digitos(b, i)?;
        }
        Ok(())
    }
    fn cadena(b: &[u8], i: &mut usize) -> Result<(), String> {
        if b.get(*i) != Some(&b'"') {
            return Err(format!("se esperaba una cadena en {i}"));
        }
        *i += 1;
        while let Some(&c) = b.get(*i) {
            match c {
                b'"' => {
                    *i += 1;
                    return Ok(());
                }
                b'\\' => {
                    match b.get(*i + 1) {
                        Some(b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => *i += 2,
                        Some(b'u') if b.len() >= *i + 6 && b[*i + 2..*i + 6].iter().all(|x| x.is_ascii_hexdigit()) => *i += 6,
                        _ => return Err(format!("escape inválido en {i}")),
                    }
                }
                c if c < 0x20 => return Err(format!("carácter de control crudo en {i}")),
                _ => *i += 1,
            }
        }
        Err("cadena sin cerrar".into())
    }
    valor(b, &mut i, 0)?;
    esp(b, &mut i);
    if i != b.len() { Err(format!("sobra texto desde {i}")) } else { Ok(()) }
}

impl Objetivo for PaginaE2e {
    fn nombre(&self) -> &'static str {
        "pagina_e2e"
    }

    fn semillas(&self) -> Vec<Vec<u8>> {
        if self.motor().is_none() {
            return vec![];
        }
        let mut s = Vec::new();
        let raiz = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../pagina/tests/fixtures");
        for (f, banderas) in [("texto.png", 0u8), ("texto.png", 1), ("texto.png", 0x10 | 0x0C), ("color.jpg", 1), ("color.jpg", 0x12)] {
            if let Ok(b) = std::fs::read(raiz.join(f)) {
                s.push([vec![banderas, 4], b].concat());
            }
        }
        let mut az = Azar::nuevo(58);
        for k in 0..24u8 {
            s.push([vec![k % 4, k % 8], png_al_azar(&mut az)].concat());
        }
        // semillas generadas aparte (no van en este repositorio), carpetas separadas por ';': `*.sem` ya trae la cabecera
        // (JPEG raros, Adam7, APNG...); el resto son imágenes de página y se prueban con y sin pre a 150 dpi
        for dir in std::env::var("TESELA_FUZZ_SEMILLAS").unwrap_or_default().split(';').filter(|d| !d.is_empty()) {
            let mut rutas: Vec<_> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).collect();
            rutas.sort();
            for (k, r) in rutas.iter().enumerate() {
                let Ok(b) = std::fs::read(r) else { continue };
                if r.extension().is_some_and(|e| e == "sem") {
                    s.push(b);
                } else {
                    s.push([vec![(k % 2) as u8, 3], b].concat());
                }
            }
        }
        s
    }

    fn mutar(&self, az: &mut Azar, semillas: &[Vec<u8>]) -> Vec<u8> {
        let base = &semillas[az.hasta(semillas.len())];
        let cab = vec![if az.moneda(0.3) { az.u64() as u8 & 0x1F } else { base[0] }, if az.moneda(0.2) { az.u64() as u8 } else { base[1] }];
        let archivo = &base[2.min(base.len())..];
        let cuerpo = match az.hasta(5) {
            0 => png_al_azar(az),
            3 | 4 => mutar_pixeles(az, archivo).unwrap_or_else(|| png_al_azar(az)),
            1 => mutar_png(az, archivo).unwrap_or_else(|| {
                let mut v = archivo.to_vec();
                mutar::bytes(az, &mut v, semillas, 1 << 24);
                v
            }),
            _ => {
                let mut v = archivo.to_vec();
                mutar::bytes(az, &mut v, semillas, 1 << 24);
                v
            }
        };
        [cab, cuerpo].concat()
    }

    fn correr(&self, e: &[u8]) -> Result<bool, String> {
        let Some((motor, cfg)) = self.motor() else { return Ok(false) };
        if e.len() < 3 {
            return Ok(false);
        }
        let (banderas, archivo) = (e[0], &e[2..]);
        let mut entrada = if banderas & 0x10 != 0 {
            match pagina::decod::decodificar(archivo, tope_px() as u64) {
                Ok(img) => pagina::Entrada { imagen: Some(img), ..pagina::Entrada::ruta("memoria") },
                Err(_) => return Ok(false),
            }
        } else {
            let ext = if archivo.starts_with(&[0xFF, 0xD8]) {
                "jpg"
            } else if archivo.starts_with(b"\x93NUMPY") {
                "npy"
            } else {
                "png"
            };
            std::fs::create_dir_all(&self.dir).map_err(|e| format!("carpeta temporal: {e}"))?;
            let ruta = self.dir.join(format!("entrada.{ext}"));
            std::fs::write(&ruta, archivo).map_err(|e| format!("archivo temporal: {e}"))?;
            pagina::Entrada::ruta(&ruta.to_string_lossy())
        };
        entrada.pre = banderas & 1 != 0;
        entrada.estricto = banderas & 2 != 0;
        entrada.lado = LADOS[((banderas >> 2) & 3) as usize];
        entrada.dpi = DPIS[(e[1] & 7) as usize];
        if let Ok(mut g) = crate::PANICO.lock() {
            *g = None;
        }
        let r = motor.procesar(vec![entrada]).map_err(|m| format!("procesar falló entero: {m}"))?;
        if let Some(p) = crate::PANICO.lock().ok().and_then(|mut g| g.take()) {
            return Err(format!("pánico atrapado dentro del motor: {p}"));
        }
        if r.paginas.len() != 1 {
            return Err(format!("{} resultados para una página", r.paginas.len()));
        }
        let p = &r.paginas[0];
        if let Some(m) = &p.error {
            if m.contains("pánico") {
                return Err(format!("página con pánico: {m}"));
            }
            return Ok(false);
        }
        if p.lineas.len() > cfg.max_cajas {
            return Err(format!("{} líneas, más que el tope {}", p.lineas.len(), cfg.max_cajas));
        }
        let (w, h) = (p.ancho as f32, p.alto as f32);
        for l in &p.lineas {
            if l.caja.iter().any(|q| !q[0].is_finite() || !q[1].is_finite() || q[0] < -1.0 || q[1] < -1.0 || q[0] > w + 1.0 || q[1] > h + 1.0) {
                return Err(format!("caja fuera de la imagen {w}x{h}: {:?}", l.caja));
            }
            if !(0.0..=1.0 + 1e-4).contains(&l.confianza) && !(l.dudosa && l.texto.is_empty()) {
                return Err(format!("confianza {} en «{}»", l.confianza, l.texto));
            }
        }
        let json = pagina::cli::a_json(cfg, &r);
        json_valido(&json).map_err(|m| format!("JSON inválido: {m}"))?;
        Ok(true)
    }

    fn presupuesto(&self, largo: usize) -> usize {
        // imagen de hasta el tope de píxeles (LEGERE_MAX_PIXELS) (BGR + RGBA de decodificación + gris del pre) y el det a 1760 de lado (o 24 Mpx con
        // el lado «infinito»: ~40 B/px medidos), más los recortes (tope de 4 páginas) y el archivo
        tope_px() * 40 + 4 * largo + (1 << 30)
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn el_png_armado_a_mano_es_valido() {
        let mut az = Azar::nuevo(1);
        let mut buenos = 0;
        for _ in 0..200 {
            let b = png_al_azar(&mut az);
            if let Ok(img) = pagina::decod::decodificar(&b, 1 << 26) {
                assert_eq!(img.datos.len(), img.alto * img.ancho * 3);
                buenos += 1;
            }
        }
        assert!(buenos > 60, "solo {buenos} de 200 PNG armados se decodificaron");
    }

    #[test]
    fn el_validador_de_json_distingue() {
        assert!(json_valido(r#"{"a":[1,-2.5,3e4,true,null,"x\n\u0001"],"b":{}}"#).is_ok());
        for malo in [r#"{"a":NaN}"#, r#"{"a":inf}"#, "{\"a\":\"\u{1}\"}", r#"{"a":1,}"#, r#"[1 2]"#, r#"{"a":"\x"}"#] {
            assert!(json_valido(malo).is_err(), "{malo}");
        }
    }
}

#[cfg(test)]
mod pruebas_pixeles {
    use super::*;

    #[test]
    fn las_ediciones_de_pixeles_dan_imagenes_validas_que_se_decodifican_igual() {
        let mut az = Azar::nuevo(7);
        let mut img = nueva(37, 53);
        for (i, v) in img.datos.iter_mut().enumerate() {
            *v = (i * 31 % 251) as u8;
        }
        for _ in 0..300 {
            img = operar(&mut az, img);
            assert_eq!(img.datos.len(), img.alto * img.ancho * 3);
            assert!(img.alto >= 1 && img.ancho >= 1 && img.alto * img.ancho <= tope_px());
            if img.alto * img.ancho > 200_000 {
                img = nueva(37, 53);
            }
        }
        let png = pagina::decod::decodificar(&png_de(&img), 1 << 26).unwrap();
        assert_eq!((png.alto, png.ancho, &png.datos), (img.alto, img.ancho, &img.datos));
        let npy = ocr::npy::desde_bytes(npy_de(&img)).unwrap().imagen().unwrap();
        assert_eq!((npy.alto, npy.ancho, &npy.datos), (img.alto, img.ancho, &img.datos));
    }
}
