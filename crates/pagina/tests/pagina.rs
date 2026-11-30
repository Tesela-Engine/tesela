//! Pruebas del crate `pagina`: decodificación contra OpenCV (JPEG sintético), PNG de todos los tipos, topes, Otsu, límite del
//! det y la página sintética de punta a punta (esta última necesita los modelos en `TESELA_MODELOS` y se omite si faltan).
use pagina::decod::{decodificar, leer};
use pagina::espacios::otsu;
use pagina::motor::{Config, Modo, limite_deteccion, procesar};

/// Carpeta de modelos si `TESELA_MODELOS` apunta a una que trae el reconocedor; si no, las pruebas con modelos se omiten.
fn modelos() -> Option<String> {
    let d = entorno::var("MODELOS").ok()?;
    std::path::Path::new(&d).join("latin_PP-OCRv5_rec_mobile.onnx").exists().then_some(d)
}

fn png(color: png::ColorType, prof: png::BitDepth, ancho: u32, alto: u32, datos: &[u8]) -> Vec<u8> {
    let mut sal = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut sal, ancho, alto);
        enc.set_color(color);
        enc.set_depth(prof);
        let mut w = enc.write_header().unwrap();
        w.write_image_data(datos).unwrap();
    }
    sal
}

#[test]
fn png_gris_se_replica_a_bgr() {
    let b = png(png::ColorType::Grayscale, png::BitDepth::Eight, 2, 2, &[0, 50, 100, 255]);
    let i = decodificar(&b, 1000).unwrap();
    assert_eq!((i.alto, i.ancho, i.canales), (2, 2, 3));
    assert_eq!(i.datos, vec![0, 0, 0, 50, 50, 50, 100, 100, 100, 255, 255, 255]);
}

#[test]
fn png_rgb_y_rgba_pasan_a_bgr_sin_alfa() {
    let rgb = png(png::ColorType::Rgb, png::BitDepth::Eight, 2, 1, &[1, 2, 3, 4, 5, 6]);
    assert_eq!(decodificar(&rgb, 1000).unwrap().datos, vec![3, 2, 1, 6, 5, 4]);
    let rgba = png(png::ColorType::Rgba, png::BitDepth::Eight, 2, 1, &[1, 2, 3, 99, 4, 5, 6, 0]);
    assert_eq!(decodificar(&rgba, 1000).unwrap().datos, vec![3, 2, 1, 6, 5, 4]);
}

#[test]
fn png_de_16_bits_toma_el_byte_alto() {
    let b = png(png::ColorType::Grayscale, png::BitDepth::Sixteen, 1, 1, &[0x12, 0x34]);
    assert_eq!(decodificar(&b, 1000).unwrap().datos, vec![0x12, 0x12, 0x12]);
}

#[test]
fn el_tope_de_pixeles_rechaza_antes_de_decodificar() {
    let b = png(png::ColorType::Grayscale, png::BitDepth::Eight, 10, 10, &[0u8; 100]);
    assert!(decodificar(&b, 99).is_err());
    assert!(decodificar(&b, 100).is_ok());
    assert!(decodificar(b"no es una imagen", 100).is_err());
    assert!(decodificar(&[0x89, b'P', b'N', b'G', 1, 2, 3], 100).is_err());
}

#[test]
fn jpeg_concuerda_con_opencv_en_mas_menos_3() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let img = leer(&dir.join("color.jpg")).unwrap();
    let referencia = std::fs::read(dir.join("color.jpg.bgr")).unwrap();
    assert_eq!((img.alto, img.ancho, img.canales), (16, 24, 3));
    assert_eq!(img.datos.len(), referencia.len());
    let max = img.datos.iter().zip(&referencia).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap();
    assert!(max <= 3, "diferencia máxima con OpenCV: {max}");
}

#[test]
fn otsu_separa_dos_modas() {
    let mut v = vec![20u8; 500];
    v.extend(vec![200u8; 500]);
    let t = otsu(&v);
    assert!((20..200).contains(&t), "umbral {t}");
    assert_eq!(otsu(&[7u8; 64]), 0);
}

#[test]
fn el_limite_adaptativo_sin_dpi_es_el_de_una_a4_a_150_dpi() {
    let cfg = Config::nueva(std::path::PathBuf::from("."));
    assert_eq!(limite_deteccion(&cfg), 1754);
    let mut c = cfg.clone();
    c.dpi_min = 0;
    assert_eq!(limite_deteccion(&c), 960);
    c.lado_fijo = 1200;
    assert_eq!(limite_deteccion(&c), 1200);
}

/// los topes de la página (líneas y recortes) salen como error de ESA página, de punta a punta; el resto del lote
/// se lee igual.
#[test]
fn los_topes_de_la_pagina_son_un_error_de_esa_pagina() {
    let Some(modelos) = modelos() else {
        eprintln!("TESELA_MODELOS sin definir o sin los modelos de OCR: prueba omitida");
        return;
    };
    let ruta = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/texto.png").to_string_lossy().into_owned();
    let mut cfg = Config::nueva(modelos.into());
    cfg.trabajadores = 2;
    let normal = procesar(&cfg, &[ruta.clone()]).unwrap();
    let n = normal.paginas[0].lineas.len();
    assert!(n >= 2 && normal.paginas[0].error.is_none());
    cfg.max_cajas = n - 1;
    let r = procesar(&cfg, &[ruta.clone(), ruta.clone()]).unwrap();
    for p in &r.paginas {
        assert!(p.lineas.is_empty() && p.error.as_deref().is_some_and(|e| e.contains("TESELA_MAX_CAJAS")), "{:?}", p.error);
    }
    cfg.max_cajas = n;
    cfg.max_recortes = 1e-9;
    let r = procesar(&cfg, &[ruta.clone()]).unwrap();
    // la página fixture es chica: el piso del tope de recortes (4 Mpx) la deja pasar
    assert_eq!(r.paginas[0].lineas.len(), n, "{:?}", r.paginas[0].error);
}

#[test]
fn pagina_sintetica_de_punta_a_punta() {
    let Some(modelos) = modelos() else {
        eprintln!("TESELA_MODELOS sin definir o sin los modelos de OCR: prueba omitida");
        return;
    };
    let ruta = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/texto.png");
    let mut cfg = Config::nueva(modelos.into());
    cfg.trabajadores = 3;
    cfg.ori = Modo::Rescate;
    let r = procesar(&cfg, &[ruta.to_string_lossy().into_owned()]).unwrap();
    let p = &r.paginas[0];
    assert!(p.error.is_none(), "{:?}", p.error);
    let texto: Vec<&str> = p.lineas.iter().map(|l| l.texto.as_str()).collect();
    assert!(texto.iter().any(|t| t.contains("Hola mundo")), "{texto:?}");
    assert!(texto.iter().any(|t| t.contains("202600000926")), "{texto:?}");
    assert!(p.lineas.iter().all(|l| l.confianza > 0.5));
    // el resultado no depende del número de trabajadores
    cfg.trabajadores = 1;
    let r1 = procesar(&cfg, &[ruta.to_string_lossy().into_owned()]).unwrap();
    let t1: Vec<&str> = r1.paginas[0].lineas.iter().map(|l| l.texto.as_str()).collect();
    assert_eq!(texto, t1);
}

#[test]
fn la_cache_del_rec_da_exactamente_lo_mismo_y_acierta_en_paginas_repetidas() {
    let Some(modelos) = modelos() else {
        eprintln!("TESELA_MODELOS sin definir o sin los modelos de OCR: prueba omitida");
        return;
    };
    let ruta = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/texto.png").to_string_lossy().into_owned();
    let rutas = vec![ruta.clone(), ruta.clone(), ruta];
    let mut cfg = Config::nueva(modelos.into());
    cfg.trabajadores = 1;
    cfg.ori = Modo::Rescate;
    cfg.cache_rec_mb = 0;
    let sin = procesar(&cfg, &rutas).unwrap();
    assert_eq!(sin.cache_rec.aciertos + sin.cache_rec.fallos, 0, "apagada: ni consulta");
    cfg.cache_rec_mb = 16;
    let con = procesar(&cfg, &rutas).unwrap();
    let lineas = |r: &pagina::Resultado| -> Vec<(String, f32, String)> {
        r.paginas.iter().flat_map(|p| p.lineas.iter().map(|l| (l.texto.clone(), l.confianza, format!("{:?}", l.caja)))).collect()
    };
    assert_eq!(lineas(&sin), lineas(&con), "con y sin caché la salida debe ser idéntica");
    let n = sin.paginas[0].lineas.len() as u64;
    assert!(n > 0);
    assert!(con.cache_rec.aciertos >= 2 * n, "las páginas 2 y 3 son idénticas a la 1: {:?}", con.cache_rec);
    assert!(con.cache_rec.ancho_acierto > 0 && con.cache_rec.bytes > 0);
}

#[test]
fn el_motor_persistente_con_imagen_en_memoria_da_lo_mismo_que_la_ruta_y_trae_el_detalle() {
    let Some(modelos) = modelos() else {
        eprintln!("TESELA_MODELOS sin definir o sin los modelos de OCR: prueba omitida");
        return;
    };
    let ruta = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/texto.png");
    let nombre = ruta.to_string_lossy().into_owned();
    let mut cfg = Config::nueva(modelos.into());
    cfg.trabajadores = 2;
    cfg.ori = Modo::Rescate;
    cfg.detalle = true;
    let por_ruta = procesar(&cfg, &[nombre.clone()]).unwrap();
    let motor = pagina::Motor::nuevo(cfg).unwrap();
    let mut e = pagina::Entrada::ruta("memoria");
    e.imagen = Some(leer(&ruta).unwrap());
    // dos llamadas seguidas: el pool de estados se reutiliza sin cambiar el resultado
    for hilos in [2, 1] {
        let r = motor.procesar_con(vec![e.clone()], hilos).unwrap();
        let (a, b) = (&por_ruta.paginas[0], &r.paginas[0]);
        assert!(b.error.is_none(), "{:?}", b.error);
        let t = |p: &pagina::ResultadoPagina| p.lineas.iter().map(|l| l.texto.clone()).collect::<Vec<_>>();
        assert_eq!(t(a), t(b));
        assert!(b.lineas.iter().all(|l| !l.detalle.is_empty()), "cada línea trae su detalle por carácter");
        assert!(b.lineas.iter().all(|l| l.detalle.iter().all(|d| d.caracteres.len() == d.confianzas.len())));
    }
}

#[test]
fn el_modo_estricto_rechaza_una_pagina_oscura_y_no_la_lee() {
    let Some(modelos) = modelos() else {
        eprintln!("TESELA_MODELOS sin definir o sin los modelos de OCR: prueba omitida");
        return;
    };
    let mut cfg = Config::nueva(modelos.into());
    cfg.trabajadores = 1;
    let motor = pagina::Motor::nuevo(cfg).unwrap();
    let mut e = pagina::Entrada::ruta("oscura");
    e.imagen = Some(ocr::imagen::Imagen { alto: 400, ancho: 300, canales: 3, datos: vec![25u8; 400 * 300 * 3] });
    e.dpi = 200;
    e.pre = true;
    e.estricto = true;
    let r = motor.procesar(vec![e]).unwrap();
    let p = &r.paginas[0];
    assert!(p.lineas.is_empty());
    assert!(p.pre.as_ref().is_some_and(|i| i.rechazada), "{:?}", p.pre);
}
