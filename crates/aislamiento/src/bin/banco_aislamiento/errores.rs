//! H3: lo que un documento roto deja en el canal de errores. Cada caso lleva una marca en su contenido; la prueba mira
//! que la marca no aparezca ni en stdout ni en stderr (también con `RUST_BACKTRACE=full`), y que el error de una página
//! no salga en otra del mismo lote.
use ocr::imagen::Imagen;
use pagina::Entrada;

pub const MARCA: &str = "MARCA-SECRETA-7F3A";

fn crc(d: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in d {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

fn trozo(s: &mut Vec<u8>, tipo: &[u8; 4], d: &[u8]) {
    s.extend_from_slice(&(d.len() as u32).to_be_bytes());
    let ini = s.len();
    s.extend_from_slice(tipo);
    s.extend_from_slice(d);
    let c = crc(&s[ini..]);
    s.extend_from_slice(&c.to_be_bytes());
}

fn png_con_marca(truncado: bool, crc_malo: bool) -> Vec<u8> {
    let mut s = vec![0x89, b'P', b'N', b'G', 13, 10, 26, 10];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&64u32.to_be_bytes());
    ihdr.extend_from_slice(&64u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    trozo(&mut s, b"IHDR", &ihdr);
    trozo(&mut s, b"tEXt", format!("Comment\0{MARCA}").as_bytes());
    trozo(&mut s, b"IDAT", MARCA.as_bytes());
    if crc_malo {
        let n = s.len();
        s[n - 1] ^= 0xFF;
    }
    if truncado {
        s.truncate(s.len() - 6);
    }
    s
}

fn jpeg_con_marca() -> Vec<u8> {
    let mut s = vec![0xFF, 0xD8, 0xFF, 0xFE];
    s.extend_from_slice(&((MARCA.len() + 2) as u16).to_be_bytes());
    s.extend_from_slice(MARCA.as_bytes());
    s.extend_from_slice(&[0xFF, 0xDA, 0, 2]);
    s.extend_from_slice(MARCA.as_bytes());
    s
}

pub fn correr() {
    let dir = std::env::temp_dir().join(format!("banco_aislamiento_errores_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let casos: Vec<(&str, Vec<u8>)> = vec![
        ("basura.png", MARCA.repeat(50).into_bytes()),
        ("truncado.png", png_con_marca(true, false)),
        ("crc.png", png_con_marca(false, true)),
        ("idat.png", png_con_marca(false, false)),
        ("roto.jpg", jpeg_con_marca()),
        ("texto.txt", MARCA.as_bytes().to_vec()),
    ];
    let m = crate::motor();
    for (nombre, bytes) in &casos {
        let ruta = dir.join(nombre);
        std::fs::write(&ruta, bytes).unwrap();
        let ruta = ruta.to_string_lossy().into_owned();
        match m.procesar_con(vec![Entrada::ruta(&ruta)], 1) {
            Ok(r) => println!("AISLE\t{nombre}\tpagina\t{:?}", r.paginas[0].error),
            Err(e) => println!("AISLE\t{nombre}\tllamada\t{e}"),
        }
    }
    // Una imagen en memoria incoherente, cuyo contenido es la marca.
    let mut e = Entrada::ruta("incoherente");
    e.imagen = Some(Imagen { alto: 4000, ancho: 4000, canales: 3, datos: MARCA.as_bytes().to_vec() });
    match m.procesar_con(vec![e], 1) {
        Ok(r) => println!("AISLE\tincoherente\tpagina\t{:?}", r.paginas[0].error),
        Err(e) => println!("AISLE\tincoherente\tllamada\t{e}"),
    }
    // Lote con una página rota y dos buenas: el error de una no sale en las otras.
    let buena = &crate::documentos()[0];
    let imagen = || Imagen { alto: buena.img.alto, ancho: buena.img.ancho, canales: 3, datos: buena.img.datos.clone() };
    let mut a = Entrada::ruta("cliente_a");
    a.imagen = Some(imagen());
    let b = Entrada::ruta(&dir.join("truncado.png").to_string_lossy());
    let mut c = Entrada::ruta("cliente_c");
    c.imagen = Some(imagen());
    let r = m.procesar_con(vec![a, b, c], 3).expect("lote");
    for p in &r.paginas {
        println!("AISLL\t{}\t{}\t{:?}", p.ruta.rsplit(['/', '\\']).next().unwrap(), p.lineas.len(), p.error.as_ref().map(|e| e.replace(&*dir.to_string_lossy(), "<dir>")));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
