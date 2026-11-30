//! tiempo por byte de entrada y lo que el plazo de la llamada no corta.
//!
//! `banco` (ignorada): para cada archivo de `TESELA_TIEMPO_ENTRADAS`, el tiempo de decodificarlo solo y, con `TESELA_TIEMPO_MOTOR=1` y los
//! modelos en `TESELA_MODELOS`, el de la llamada entera con `TESELA_TIEMPO_PLAZO_MS` (2000 por defecto) y las etapas.
use std::path::PathBuf;
use std::time::{Duration, Instant};

use ocr::Imagen;
use pagina::{Config, Corte, Entrada, Motor};

fn var(n: &str) -> Option<String> {
    std::env::var(n).ok().filter(|v| !v.is_empty())
}

#[test]
#[ignore]
fn banco() {
    let Some(dir) = var("TESELA_TIEMPO_ENTRADAS") else {
        eprintln!("TESELA_TIEMPO_ENTRADAS sin definir");
        return;
    };
    let mut rutas: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    rutas.sort();
    if let Some(f) = var("TESELA_TIEMPO_FILTRO") {
        rutas.retain(|r| r.to_string_lossy().contains(&f));
    }
    let plazo_ms: u64 = var("TESELA_TIEMPO_PLAZO_MS").and_then(|v| v.parse().ok()).unwrap_or(2000);
    let hilos: usize = var("TESELA_TIEMPO_HILOS").and_then(|v| v.parse().ok()).unwrap_or(4);
    let pre = var("TESELA_TIEMPO_PRE").is_some();
    let motor = var("TESELA_TIEMPO_MOTOR").and_then(|_| entorno::var("MODELOS").ok()).map(|m| {
        let mut cfg = Config::nueva(m.into());
        cfg.trabajadores = hilos;
        cfg.en_vuelo = 1;
        cfg.det_trabajadores = 1;
        Motor::nuevo(cfg).unwrap()
    });
    println!("archivo\tbytes\tdecod_s\tdecod\tllamada_s\terror\tetapas");
    for r in rutas {
        let bytes = std::fs::metadata(&r).map(|m| m.len()).unwrap_or(0);
        let nombre = r.file_name().unwrap().to_string_lossy().into_owned();
        let t = Instant::now();
        let d = pagina::decod::leer(&r);
        let td = t.elapsed().as_secs_f64();
        let dd = match &d {
            Ok(i) => format!("{}x{}", i.ancho, i.alto),
            Err(e) => format!("error: {}", e.chars().take(80).collect::<String>()),
        };
        // TESELA_TIEMPO_MEMORIA=1: los píxeles ya decodificados, como los pasa `Pagina.ocr` de Python (sin DPI)
        if var("TESELA_TIEMPO_PRE_SOLO").is_some() {
            if let Ok(i) = &d {
                let t = Instant::now();
                let (_, inf) = pre::procesar_imagen(i, 0);
                let pasos: Vec<String> = inf.tiempos_ms.iter().map(|(n, ms)| format!("{n} {ms:.0}")).collect();
                println!("{nombre}\tpre sin DPI {:.3} s: {}", t.elapsed().as_secs_f64(), pasos.join(", "));
            }
            continue;
        }
        let img = if var("TESELA_TIEMPO_MEMORIA").is_some() { d.ok() } else { None };
        let mut fila = format!("{nombre}\t{bytes}\t{td:.3}\t{dd}");
        if let Some(m) = &motor {
            let e = Entrada { pre, imagen: img, ..Entrada::ruta(&r.to_string_lossy()) };
            let t = Instant::now();
            let corte = Corte { plazo: Some(t + Duration::from_millis(plazo_ms)), cancelar: None };
            let res = m.procesar_cortable(vec![e], hilos, corte);
            let tl = t.elapsed().as_secs_f64();
            match res {
                Ok(res) => {
                    let p = &res.paginas[0];
                    let x = &res.tiempos;
                    let err = p.error.as_deref().unwrap_or("-").chars().take(60).collect::<String>();
                    fila += &format!(
                        "\t{tl:.3}\t{err}\tdecod {:.2} pre {:.2} redim {:.2} det {:.2} post {:.2} recorte {:.2} rec {:.2} lineas {}",
                        x.decodificar, x.pre, x.det_redim, x.det_red, x.det_post, x.recorte, x.rec, x.lineas
                    );
                }
                Err(e) => fila += &format!("\t{tl:.3}\tllamada: {e}\t-"),
            }
            m.soltar_estados();
        }
        println!("{fila}");
    }
}

/// Mapa sintético del det (hipótesis 2): `columnas` columnas de dos cajas semilla de 8x8 abajo y puntos de 2x2 cada
/// `paso` px por toda la página. El rescate (`rescatar_en_columna`) recorre los puntos de abajo arriba y cada caja
/// rescatada sirve de vecina a la siguiente: las rescatadas suben por la columna y cada punto mira todas las cajas.
fn mapa_cascada(alto: usize, ancho: usize, paso: usize, sep: usize) -> Vec<f32> {
    let mut m = vec![0f32; alto * ancho];
    let mut poner = |y0: usize, x0: usize, h: usize, w: usize| {
        for y in y0..(y0 + h).min(alto) {
            for x in x0..(x0 + w).min(ancho) {
                m[y * ancho + x] = 1.0;
            }
        }
    };
    let mut y = 4;
    while y + 60 < alto {
        let mut x = 4;
        while x + 4 < ancho {
            poner(y, x, 2, 2);
            x += paso;
        }
        y += paso;
    }
    let mut x = 8;
    while x + 12 < ancho {
        poner(alto - 40, x, 8, 8);
        poner(alto - 22, x, 8, 8);
        x += sep;
    }
    m
}

#[test]
#[ignore]
fn banco_post() {
    use ocr::det::{EntradaDet, ParamsDet, cajas_desde_mapa};
    let lados: Vec<(usize, usize)> = var("TESELA_TIEMPO_LADOS")
        .map(|v| v.split(',').filter_map(|p| p.split_once('x')).map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap())).collect())
        .unwrap_or(vec![(1754, 1240), (2560, 1810)]);
    let paso: usize = var("TESELA_TIEMPO_PASO").and_then(|v| v.parse().ok()).unwrap_or(4);
    let sep: usize = var("TESELA_TIEMPO_SEP").and_then(|v| v.parse().ok()).unwrap_or(16);
    for (alto, ancho) in lados {
        let mapa = mapa_cascada(alto, ancho, paso, sep);
        let e = EntradaDet { tensor: Vec::new(), alto, ancho, ratio_x: 1.0, ratio_y: 1.0 };
        let t = Instant::now();
        let cajas = cajas_desde_mapa(&mapa, &e, ancho, alto, &ParamsDet::V6_TINY).unwrap();
        println!("post {alto}x{ancho} paso {paso} sep {sep}: {} cajas en {:.3} s", cajas.len(), t.elapsed().as_secs_f64());
    }
}

/// Diagnóstico de la hipótesis 1: los JPEG de `TESELA_TIEMPO_ENTRADAS` con zune-jpeg en modo estricto (Tesela usa el laxo), para
/// ver dónde deja de leer barridos.
#[test]
#[ignore]
fn jpeg_estricto() {
    let Some(dir) = var("TESELA_TIEMPO_ENTRADAS") else { return };
    let mut rutas: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).filter(|r| r.extension().is_some_and(|e| e == "jpg")).collect();
    rutas.sort();
    for r in rutas {
        let datos = std::fs::read(&r).unwrap();
        for estricto in [false, true] {
            let op = zune_core::options::DecoderOptions::default().set_max_width(65535).set_max_height(65535).set_strict_mode(estricto);
            let mut dec = zune_jpeg::JpegDecoder::new_with_options(zune_core::bytestream::ZCursor::new(&datos), op);
            let t = Instant::now();
            let txt = match dec.decode() {
                Ok(v) => format!("ok {} B", v.len()),
                Err(e) => format!("{e:?}").chars().take(90).collect(),
            };
            println!("{}\testricto={estricto}\t{:.3} s\t{txt}", r.file_name().unwrap().to_string_lossy(), t.elapsed().as_secs_f64());
        }
    }
}

/// PNG gris de `alto` filas de `ancho` px.
fn png_gris(ancho: u32, alto: u32) -> Vec<u8> {
    let mut sal = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut sal, ancho, alto);
        enc.set_color(png::ColorType::Grayscale);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().unwrap();
        w.write_image_data(&vec![200u8; (ancho * alto) as usize]).unwrap();
    }
    sal
}

/// JPEG base gris de `lado` x `lado` en 140 bytes: sin datos de entropía, zune-jpeg lee ceros tras el último marcador.
fn jpeg_vacio(lado: u16) -> Vec<u8> {
    let seg = |m: u8, c: &[u8]| -> Vec<u8> { [&[0xFF, m][..], &((c.len() + 2) as u16).to_be_bytes(), c].concat() };
    let [ah, al] = lado.to_be_bytes();
    let mut v = vec![0xFF, 0xD8];
    v.extend(seg(0xDB, &[[0u8].as_slice(), &[1u8; 64]].concat()));
    v.extend(seg(0xC0, &[8, ah, al, ah, al, 1, 1, 0x11, 0]));
    v.extend(seg(0xC4, &[[0x00u8].as_slice(), &[1u8], &[0u8; 15], &[0x00]].concat()));
    v.extend(seg(0xC4, &[[0x10u8].as_slice(), &[1u8], &[0u8; 15], &[0x01]].concat()));
    v.extend(seg(0xDA, &[1, 1, 0x00, 0, 63, 0]));
    v.extend([0xFF, 0xD9]);
    v
}

/// el decodificador de PNG mira el corte entre filas (cada `PX_ENTRE_CORTES` px) y deja de leer.
#[test]
fn el_png_mira_el_corte_entre_filas() {
    let b = png_gris(2048, 2048);
    assert!(pagina::decod::decodificar_cortable(&b, 1 << 30, &|| None).is_ok());
    let n = std::sync::atomic::AtomicUsize::new(0);
    let cortar = || {
        n.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some("plazo de la llamada vencido")
    };
    assert_eq!(pagina::decod::decodificar_cortable(&b, 1 << 30, &cortar).unwrap_err(), "plazo de la llamada vencido");
    assert_eq!(n.load(std::sync::atomic::Ordering::Relaxed), 1, "tras el corte no se siguió leyendo");
}

/// el JPEG mira el corte antes de decodificar (zune-jpeg no deja cortar por dentro).
#[test]
fn el_jpeg_mira_el_corte_antes_de_decodificar() {
    let b = jpeg_vacio(256);
    let i = pagina::decod::decodificar_cortable(&b, 1 << 30, &|| None).unwrap();
    assert_eq!((i.alto, i.ancho), (256, 256));
    assert_eq!(pagina::decod::decodificar_cortable(&b, 1 << 30, &|| Some("llamada cancelada")).unwrap_err(), "llamada cancelada");
}

/// Página gris de prueba con renglones de barras, sal y un degradado: el pre la ve ruidosa y con luz desigual (varias
/// recetas, ninguna dominante).
fn pagina_grande(alto: usize, ancho: usize) -> Imagen {
    let mut datos = vec![0u8; alto * ancho * 3];
    let mut s = 7u32;
    for y in 0..alto {
        for x in 0..ancho {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let fondo = 250 - (60 * x / ancho) as u8;
            let tinta = (y / 40) % 3 == 0 && (x / 23) % 5 != 0;
            let v = if tinta { 25 } else if s >> 27 == 0 { 0 } else { fondo };
            datos[(y * ancho + x) * 3..(y * ancho + x + 1) * 3].fill(v);
        }
    }
    Imagen { alto, ancho, canales: 3, datos }
}

/// una página grande en memoria con pre y sin DPI (como la pasa `Pagina.ocr` de Python) pasaba entera
/// por el pre, el det y los recortes antes de mirar el plazo: con 150 Mpx, 3.2 s con un plazo de 2 s. Ahora el plazo
/// se mira entre etapas y entre recetas del pre: la llamada vuelve poco después del plazo, no al final de la página.
#[test]
fn el_plazo_corta_la_pagina_entre_etapas() {
    let Ok(modelos) = entorno::var("MODELOS") else {
        eprintln!("TESELA_MODELOS sin definir: prueba omitida");
        return;
    };
    let mut cfg = Config::nueva(modelos.into());
    cfg.trabajadores = 2;
    cfg.en_vuelo = 1;
    cfg.det_trabajadores = 1;
    let m = Motor::nuevo(cfg).unwrap();
    let img = pagina_grande(6000, 4500);
    let entrada = || Entrada { pre: true, imagen: Some(img.clone()), ..Entrada::ruta("memoria") };
    // sin plazo: lo que tarda la página antes de su primera línea
    let res = m.procesar_cortable(vec![entrada()], 2, Corte::default()).unwrap();
    let x = &res.tiempos;
    let pagina = x.pre + x.det_redim + x.det_red + x.det_post + x.recorte;
    eprintln!("sin plazo: pre {:.2} redim {:.2} det {:.2} post {:.2} recorte {:.2} = {pagina:.2} s; {} líneas", x.pre, x.det_redim, x.det_red, x.det_post, x.recorte, x.lineas);
    assert!(x.pre > 0.0 && x.recorte > 0.2, "la página de prueba debe tardar en los recortes: {:.2} s", x.recorte);
    // con un plazo que vence al principio de los recortes: el det ya pasó y solo lo cortan los puntos
    let recorte = x.recorte;
    let plazo = Duration::from_secs_f64(pagina - recorte + 0.1 * recorte);
    let t = Instant::now();
    let res = m.procesar_cortable(vec![entrada()], 2, Corte { plazo: Some(t + plazo), cancelar: None }).unwrap();
    let tl = t.elapsed().as_secs_f64();
    eprintln!("con plazo de {:.2} s: vuelve en {tl:.2} s ({:?})", plazo.as_secs_f64(), res.paginas[0].error);
    assert_eq!(res.paginas[0].error.as_deref(), Some("plazo de la llamada vencido"));
    assert!(tl < plazo.as_secs_f64() + 0.5 * recorte, "el plazo no cortó los recortes: {tl:.2} s con {recorte:.2} s de recortes");
    m.soltar_estados();
}

/// el rescate en columna tiene tope. En el mapa en cascada cada punto rescatado era vecino del
/// siguiente: 32802 cajas en 1.4 s en una página A4 (70731 en 7 s a 2560 px de lado), cuadrático en las cajas.
#[test]
fn el_rescate_en_columna_tiene_tope() {
    use ocr::det::{EntradaDet, MAX_CONTORNOS, MAX_RESCATES, ParamsDet, cajas_desde_mapa};
    let (alto, ancho) = (1754, 1240);
    let mapa = mapa_cascada(alto, ancho, 4, 16);
    let e = EntradaDet { tensor: Vec::new(), alto, ancho, ratio_x: 1.0, ratio_y: 1.0 };
    let cajas = cajas_desde_mapa(&mapa, &e, ancho, alto, &ParamsDet::V6_TINY).unwrap();
    assert!(cajas.len() > MAX_RESCATES, "el mapa debe disparar el rescate: {} cajas", cajas.len());
    assert!(cajas.len() <= MAX_CONTORNOS + MAX_RESCATES, "el rescate pasó de su tope: {} cajas", cajas.len());
}
