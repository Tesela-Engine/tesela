//! Decodificación de la imagen de entrada a BGR u8 (como `cv2.imdecode` con `IMREAD_COLOR`): PNG, JPEG y `.npy`
//! (píxeles ya decodificados, para comparar exacto contra Legere). Las dimensiones de la cabecera se verifican contra el
//! tope de píxeles ANTES de reservar memoria.
use std::io::Cursor;
use std::path::Path;

use ocr::Imagen;
use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;

/// Tope de píxeles decodificados (el mismo defecto que `LEGERE_MAX_PIXELS`).
pub const MAX_PIXELES: u64 = 150_000_000;
/// Tope de bytes del archivo de entrada.
pub const MAX_BYTES: u64 = 512 * 1024 * 1024;
/// Tope de cada lado, el de `cv2.imdecode` (`CV_IO_MAX_IMAGE_WIDTH`/`HEIGHT` = 2^20).: el lector PNG guarda varias
/// filas sin desfiltrar, así que su memoria crece con el ancho y no con los píxeles: un PNG de 150 M x 1 de 1.2 MB le
/// hacía pedir GB. JPEG ya no pasa de 65535.
pub const MAX_LADO: u64 = 1 << 20;

pub fn tope_pixeles() -> u64 {
    std::env::var("LEGERE_MAX_PIXELS").ok().and_then(|v| v.trim().parse().ok()).filter(|&v| v > 0).unwrap_or(MAX_PIXELES)
}

fn verificar(alto: u64, ancho: u64, tope: u64) -> Result<(), String> {
    if alto == 0 || ancho == 0 {
        return Err("imagen con una dimensión cero".into());
    }
    if alto.saturating_mul(ancho) > tope {
        return Err(format!("{ancho}x{alto} supera el tope de {tope} píxeles"));
    }
    if alto > MAX_LADO || ancho > MAX_LADO {
        return Err(format!("{ancho}x{alto} supera el tope de {MAX_LADO} píxeles por lado"));
    }
    Ok(())
}

/// el `.npy` pasa por el mismo tope de bytes que PNG y JPEG. Antes `ocr::npy::leer` lo leía hasta su propio tope
/// (2 GiB, 4x el de las otras entradas) y lo copiaba a la imagen, todo antes de mirar el tope de píxeles.
fn leer_npy(ruta: &Path, max_bytes: u64) -> Result<ocr::npy::Npy, String> {
    let datos = entorno::leer_acotado(ruta, max_bytes).map_err(|e| match e {
        entorno::ErrorLectura::Grande { .. } => "el archivo supera el tope de tamaño".to_string(),
        e => format!("no se puede leer {}: {e}", ruta.display()),
    })?;
    ocr::npy::desde_bytes(datos).map_err(|e| format!("{e:?}"))
}

/// Lee y decodifica el archivo. Devuelve la imagen BGR de 3 canales.
pub fn leer(ruta: &Path) -> Result<Imagen, String> {
    leer_con(ruta, &mut |_, _| Ok(()))
}

/// Como `leer`, y llama a `aviso(alto, ancho)` en cuanto se conocen las dimensiones (cabecera ya validada contra el
/// tope de píxeles) y antes de reservar los píxeles: deja construir el det en paralelo a la decodificación y pedir el
/// presupuesto de píxeles en vuelo. Si `aviso` devuelve un error, la decodificación se corta con ese error.
pub fn leer_con(ruta: &Path, aviso: &mut dyn FnMut(usize, usize) -> Result<(), String>) -> Result<Imagen, String> {
    leer_cortable(ruta, aviso, &|| None)
}

/// Píxeles de filas de PNG entre dos consultas al corte: unos milisegundos de decodificación.
const PX_ENTRE_CORTES: usize = 1 << 20;

/// Como `leer_con`, y con `cortar`: si devuelve un motivo, la decodificación termina con ese error. Se
/// mira cada `PX_ENTRE_CORTES` píxeles de filas del PNG y antes de decodificar el JPEG (zune-jpeg no deja cortar por
/// dentro: su peor caso al tope de píxeles es de unos 2 s). Sin esto, un PNG de 1 MB que se infla a 150
/// Mpx de RGBA de 16 bits entrelazado tardaba segundos con el plazo ya vencido.
pub fn leer_cortable(ruta: &Path, aviso: &mut dyn FnMut(usize, usize) -> Result<(), String>, cortar: &dyn Fn() -> Option<&'static str>) -> Result<Imagen, String> {
    let tope = tope_pixeles();
    let ext = ruta.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).unwrap_or_default();
    if ext == "npy" {
        let n = leer_npy(ruta, MAX_BYTES)?;
        if let [h, w, _] = n.forma.as_slice() {
            verificar(*h as u64, *w as u64, tope)?;
            aviso(*h, *w)?;
        }
        let img = n.imagen().map_err(|e| format!("{e:?}"))?;
        if img.canales != 3 {
            return Err("el .npy debe ser BGR de 3 canales".into());
        }
        return Ok(img);
    }
    let datos = entorno::leer_acotado(ruta, MAX_BYTES).map_err(|e| match e {
        entorno::ErrorLectura::Grande { .. } => "el archivo supera el tope de tamaño".to_string(),
        e => format!("no se puede leer {}: {e}", ruta.display()),
    })?;
    decodificar_con(&datos, tope, aviso, cortar)
}

pub fn decodificar(datos: &[u8], tope: u64) -> Result<Imagen, String> {
    decodificar_con(datos, tope, &mut |_, _| Ok(()), &|| None)
}

/// Como `decodificar`, con el corte de `leer_cortable`.
pub fn decodificar_cortable(datos: &[u8], tope: u64, cortar: &dyn Fn() -> Option<&'static str>) -> Result<Imagen, String> {
    decodificar_con(datos, tope, &mut |_, _| Ok(()), cortar)
}

fn decodificar_con(datos: &[u8], tope: u64, aviso: &mut dyn FnMut(usize, usize) -> Result<(), String>, cortar: &dyn Fn() -> Option<&'static str>) -> Result<Imagen, String> {
    if datos.starts_with(&[0x89, b'P', b'N', b'G']) {
        png(datos, tope, aviso, cortar)
    } else if datos.starts_with(&[0xFF, 0xD8]) {
        jpeg(datos, tope, aviso, cortar)
    } else {
        Err("formato no reconocido (solo PNG, JPEG o .npy)".into())
    }
}

/// Pasa una fila de `c` canales de 8 bits (gris, gris+alfa, RGB o RGBA) a BGR.
fn fila_a_bgr(src: &[u8], c: usize, dst: &mut [u8]) {
    match c {
        1 => dst.chunks_exact_mut(3).zip(src).for_each(|(d, &g)| d.fill(g)),
        2 => dst.chunks_exact_mut(3).zip(src.chunks_exact(2)).for_each(|(d, s)| d.fill(s[0])),
        _ => dst.chunks_exact_mut(3).zip(src.chunks_exact(c)).for_each(|(d, s)| {
            d[0] = s[2];
            d[1] = s[1];
            d[2] = s[0];
        }),
    }
}

/// Decodifica fila por fila directo al BGR de salida: el pico es de 3 B/px más una fila, en vez del búfer entero
/// de la decodificación (hasta 4 B/px tras `STRIP_16`) más el BGR. Las pasadas de Adam7 no dan filas enteras: cada fila
/// de una pasada se pasa a BGR y se esparce en su lugar con `expand_interlaced_row`, lo mismo que hace `next_frame`.
// Sin inlining: al pasarle `cortar` el compilador la funde en `decodificar_con` y `inyeccion` (que busca este marco en la
// pila) deja de ver sus reservas. Corre una vez por imagen: no cuesta nada.
#[inline(never)]
fn png(datos: &[u8], tope: u64, aviso: &mut dyn FnMut(usize, usize) -> Result<(), String>, cortar: &dyn Fn() -> Option<&'static str>) -> Result<Imagen, String> {
    let mut dec = png::Decoder::new(Cursor::new(datos));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    // el texto y el perfil ICC no se usan; ignorados, el crate no los descomprime (menos superficie y memoria)
    dec.set_ignore_text_chunk(true);
    dec.set_ignore_iccp_chunk(true);
    let mut lector = dec.read_info().map_err(|e| format!("PNG: {e}"))?;
    let (ancho, alto) = {
        let i = lector.info();
        (i.width as u64, i.height as u64)
    };
    verificar(alto, ancho, tope)?;
    aviso(alto as usize, ancho as usize)?;
    let (color, bits) = lector.output_color_type();
    if bits != png::BitDepth::Eight {
        return Err("PNG: profundidad de bits no soportada tras expandir".into());
    }
    let c = match color {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => return Err("PNG: paleta sin expandir".into()),
    };
    let (alto, ancho) = (alto as usize, ancho as usize);
    let mut bgr = rutinas::memoria::ceros::<u8>(alto * ancho * 3).map_err(|e| format!("PNG: {e}"))?;
    let mut pasada = Vec::new();
    let mut y = 0;
    let mut sin_mirar = 0usize;
    while let Some(fila) = lector.next_interlaced_row().map_err(|e| format!("PNG: {e}"))? {
        let src = fila.data();
        sin_mirar += src.len() / c;
        if sin_mirar >= PX_ENTRE_CORTES {
            sin_mirar = 0;
            if let Some(m) = cortar() {
                return Err(m.into());
            }
        }
        match fila.interlace() {
            png::InterlaceInfo::Null(_) => {
                if y >= alto || src.len() != ancho * c {
                    return Err("PNG: fila fuera de la imagen".into());
                }
                fila_a_bgr(src, c, &mut bgr[y * ancho * 3..(y + 1) * ancho * 3]);
                y += 1;
            }
            png::InterlaceInfo::Adam7(info) => {
                if src.len() % c != 0 || src.len() / c > ancho {
                    return Err("PNG: fila fuera de la imagen".into());
                }
                pasada.resize(src.len() / c * 3, 0);
                fila_a_bgr(src, c, &mut pasada);
                png::expand_interlaced_row(&mut bgr, ancho * 3, &pasada, info, 24);
            }
        }
    }
    Imagen::desde_datos(alto, ancho, 3, bgr).map_err(|e| format!("{e:?}"))
}

#[inline(never)]
fn jpeg(datos: &[u8], tope: u64, aviso: &mut dyn FnMut(usize, usize) -> Result<(), String>, cortar: &dyn Fn() -> Option<&'static str>) -> Result<Imagen, String> {
    let opciones = DecoderOptions::default().set_max_width(65535).set_max_height(65535);
    let mut dec = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(datos), opciones.clone());
    dec.decode_headers().map_err(|e| format!("JPEG: {e:?}"))?;
    let inf = dec.info().ok_or("JPEG: sin dimensiones")?;
    let (ancho, alto) = (inf.width as usize, inf.height as usize);
    verificar(alto as u64, ancho as u64, tope)?;
    aviso(alto, ancho)?;
    let gris = matches!(dec.input_colorspace(), Some(ColorSpace::Luma));
    let salida = if gris { ColorSpace::Luma } else { ColorSpace::BGR };
    let mut dec = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(datos), opciones.jpeg_set_out_colorspace(salida));
    // el búfer de salida se reserva aquí, falible (`decode` lo pide con `vec!` y aborta si no cabe). Los
    // coeficientes del progresivo los reserva zune-jpeg, falibles con el parche de terceros/.
    dec.decode_headers().map_err(|e| format!("JPEG: {e:?}"))?;
    let n = dec.output_buffer_size().ok_or("JPEG: tamaño de salida desbordado")?;
    let mut px = rutinas::memoria::ceros::<u8>(n).map_err(|e| format!("JPEG: {e}"))?;
    if let Some(m) = cortar() {
        return Err(m.into());
    }
    dec.decode_into(&mut px).map_err(|e| format!("JPEG: {e:?}"))?;
    if gris {
        let mut bgr = rutinas::memoria::ceros::<u8>(px.len() * 3).map_err(|e| format!("JPEG: {e}"))?;
        for (d, &g) in bgr.chunks_exact_mut(3).zip(&px) {
            d.fill(g);
        }
        return Imagen::desde_datos(alto, ancho, 3, bgr).map_err(|e| format!("{e:?}"));
    }
    Imagen::desde_datos(alto, ancho, 3, px).map_err(|e| format!("{e:?}"))
}

#[cfg(test)]
mod pruebas {
    #[test]
    fn un_npy_pasa_por_el_tope_de_bytes_de_las_demas_entradas() {
        let d = std::env::temp_dir().join(format!("tesela_r9c_npy_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        let enc = "{'descr': '|u1', 'fortran_order': False, 'shape': (40, 40, 3), }";
        let mut enc = enc.to_string();
        while (10 + enc.len() + 1) % 64 != 0 {
            enc.push(' ');
        }
        enc.push('\n');
        b.extend_from_slice(&(enc.len() as u16).to_le_bytes());
        b.extend_from_slice(enc.as_bytes());
        b.extend(std::iter::repeat_n(7u8, 4800));
        let r = d.join("p.npy");
        std::fs::write(&r, &b).unwrap();
        assert!(leer_npy(&r, b.len() as u64).is_ok());
        let e = leer_npy(&r, b.len() as u64 - 1).err().unwrap();
        assert!(e.contains("tope de tamaño"), "{e}");
        let _ = std::fs::remove_dir_all(&d);
    }

    use super::*;

    /// La decodificación de antes (búfer entero de `next_frame` y luego BGR): la referencia de la de filas.
    fn png_entero(datos: &[u8]) -> Result<Imagen, String> {
        let mut dec = png::Decoder::new(Cursor::new(datos));
        dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut lector = dec.read_info().map_err(|e| format!("PNG: {e}"))?;
        let n = lector.output_buffer_size().ok_or("PNG: tamaño de salida desbordado")?;
        let mut buf = vec![0u8; n];
        let o = lector.next_frame(&mut buf).map_err(|e| format!("PNG: {e}"))?;
        assert_eq!(o.bit_depth, png::BitDepth::Eight);
        let (alto, ancho, linea) = (o.height as usize, o.width as usize, o.line_size);
        let c = o.color_type.samples();
        let mut bgr = vec![0u8; alto * ancho * 3];
        for y in 0..alto {
            fila_a_bgr(&buf[y * linea..y * linea + ancho * c], c, &mut bgr[y * ancho * 3..(y + 1) * ancho * 3]);
        }
        Imagen::desde_datos(alto, ancho, 3, bgr).map_err(|e| format!("{e:?}"))
    }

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

    fn trozo(salida: &mut Vec<u8>, tipo: &[u8; 4], datos: &[u8]) {
        salida.extend_from_slice(&(datos.len() as u32).to_be_bytes());
        let ini = salida.len();
        salida.extend_from_slice(tipo);
        salida.extend_from_slice(datos);
        let crc = crc32(&salida[ini..]);
        salida.extend_from_slice(&crc.to_be_bytes());
    }

    /// zlib con bloques sin comprimir («stored»): basta para armar PNG válidos de cualquier tipo.
    fn zlib_sin_comprimir(datos: &[u8]) -> Vec<u8> {
        let mut z = vec![0x78, 0x01];
        let trozos: Vec<&[u8]> = if datos.is_empty() { vec![&[][..]] } else { datos.chunks(65535).collect() };
        for (i, t) in trozos.iter().enumerate() {
            z.push((i + 1 == trozos.len()) as u8);
            z.extend_from_slice(&(t.len() as u16).to_le_bytes());
            z.extend_from_slice(&(!(t.len() as u16)).to_le_bytes());
            z.extend_from_slice(t);
        }
        let (mut a, mut b) = (1u32, 0u32);
        for &x in datos {
            a = (a + x as u32) % 65521;
            b = (b + a) % 65521;
        }
        z.extend_from_slice(&((b << 16) | a).to_be_bytes());
        z
    }

    /// Muestra pseudoaleatoria determinista de `bits` bits.
    fn muestra(x: usize, y: usize, ch: usize, bits: u8, semilla: u64) -> u16 {
        let mut h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ ((ch as u64) << 56) ^ semilla;
        h ^= h >> 31;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 29;
        (h & ((1u64 << bits) - 1)) as u16
    }

    /// Las 7 pasadas de Adam7: (x0, y0, dx, dy).
    const ADAM7: [(usize, usize, usize, usize); 7] = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)];

    /// PNG armado a mano: tipo de color PNG (0, 2, 3, 4, 6), profundidad, entrelazado Adam7 o no, y paleta/tRNS.
    fn png_a_mano(ancho: usize, alto: usize, tipo: u8, bits: u8, adam7: bool, trns: bool, semilla: u64) -> Vec<u8> {
        let canales = match tipo {
            0 | 3 => 1,
            2 => 3,
            4 => 2,
            _ => 4,
        };
        let paleta = 1usize << bits.min(8);
        let fila = |xs: &mut dyn Iterator<Item = usize>, y: usize, crudo: &mut Vec<u8>| {
            crudo.push(0); // filtro None
            let (mut acum, mut usados) = (0u16, 0u8);
            for x in xs {
                for ch in 0..canales {
                    let v = muestra(x, y, ch, bits, semilla);
                    match bits {
                        16 => crudo.extend_from_slice(&v.to_be_bytes()),
                        8 => crudo.push(v as u8),
                        b => {
                            acum = (acum << b) | v;
                            usados += b;
                            if usados == 8 {
                                crudo.push(acum as u8);
                                (acum, usados) = (0, 0);
                            }
                        }
                    }
                }
            }
            if usados > 0 {
                crudo.push((acum << (8 - usados)) as u8);
            }
        };
        let mut crudo = Vec::new();
        if adam7 {
            for (x0, y0, dx, dy) in ADAM7 {
                if x0 >= ancho || y0 >= alto {
                    continue; // pasada vacía: sin filas
                }
                for y in (y0..alto).step_by(dy) {
                    fila(&mut (x0..ancho).step_by(dx), y, &mut crudo);
                }
            }
        } else {
            for y in 0..alto {
                fila(&mut (0..ancho), y, &mut crudo);
            }
        }
        let mut s = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&(ancho as u32).to_be_bytes());
        ihdr.extend_from_slice(&(alto as u32).to_be_bytes());
        ihdr.extend_from_slice(&[bits, tipo, 0, 0, adam7 as u8]);
        trozo(&mut s, b"IHDR", &ihdr);
        if tipo == 3 {
            let plte: Vec<u8> = (0..paleta * 3).map(|i| (i * 89 % 256) as u8).collect();
            trozo(&mut s, b"PLTE", &plte);
        }
        if trns {
            let t: Vec<u8> = match tipo {
                3 => (0..paleta).map(|i| (i * 53 % 256) as u8).collect(),
                0 => vec![0, 1],
                _ => vec![0, 1, 0, 2, 0, 3],
            };
            trozo(&mut s, b"tRNS", &t);
        }
        trozo(&mut s, b"IDAT", &zlib_sin_comprimir(&crudo));
        trozo(&mut s, b"IEND", &[]);
        s
    }

    fn igual(datos: &[u8], que: &str) {
        let a = png_entero(datos);
        let b = decodificar(datos, MAX_PIXELES);
        match (a, b) {
            (Ok(a), Ok(b)) => assert!((a.alto, a.ancho, a.canales) == (b.alto, b.ancho, b.canales) && a.datos == b.datos, "{que}: píxeles distintos"),
            (Err(_), Err(_)) => {}
            (a, b) => panic!("{que}: antes {:?}, ahora {:?}", a.map(|i| i.datos.len()), b.map(|i| i.datos.len())),
        }
    }

    /// la decodificación fila por fila da el mismo BGR que la de búfer entero en todos los tipos de color y
    /// profundidades de PNG, con paleta, tRNS (gris y RGB con transparencia pasan a tener alfa), gris+alfa, 16 bits y
    /// Adam7, en tamaños que dejan pasadas vacías.
    #[test]
    fn png_por_filas_da_el_mismo_bgr_que_el_bufer_entero() {
        let combos: &[(u8, &[u8])] = &[(0, &[1, 2, 4, 8, 16]), (2, &[8, 16]), (3, &[1, 2, 4, 8]), (4, &[8, 16]), (6, &[8, 16])];
        let tamanos = [(1usize, 1usize), (1, 9), (9, 1), (3, 5), (8, 8), (13, 17), (33, 7), (64, 3)];
        let mut n = 0;
        for &(tipo, profundidades) in combos {
            for &bits in profundidades {
                for adam7 in [false, true] {
                    for trns in [false, true] {
                        if trns && tipo >= 4 {
                            continue; // con alfa no hay tRNS
                        }
                        for (i, &(ancho, alto)) in tamanos.iter().enumerate() {
                            let datos = png_a_mano(ancho, alto, tipo, bits, adam7, trns, i as u64);
                            let que = format!("tipo {tipo} bits {bits} adam7 {adam7} trns {trns} {ancho}x{alto}");
                            assert!(png_entero(&datos).is_ok(), "{que}: el PNG de la prueba debe ser válido");
                            igual(&datos, &que);
                            n += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(n, 416);
    }

    /// Adam7 deja pasadas vacías o de una sola columna según el resto del ancho y del alto módulo 8.
    /// Todos los restos (lados 1 a 9, 16 y 17), con las profundidades que empaquetan varios píxeles por byte y la de 16.
    #[test]
    fn png_adam7_en_todos_los_restos_de_las_pasadas() {
        let combos: &[(u8, u8)] = &[(0, 1), (0, 2), (3, 4), (2, 16), (6, 8)];
        let lados: Vec<usize> = (1..=9).chain([16, 17]).collect();
        let mut n = 0;
        for &(tipo, bits) in combos {
            for &ancho in &lados {
                for &alto in &lados {
                    let datos = png_a_mano(ancho, alto, tipo, bits, true, false, (ancho * 31 + alto) as u64);
                    let que = format!("tipo {tipo} bits {bits} adam7 {ancho}x{alto}");
                    assert!(png_entero(&datos).is_ok(), "{que}: el PNG de la prueba debe ser válido");
                    igual(&datos, &que);
                    n += 1;
                }
            }
        }
        assert_eq!(n, 5 * 11 * 11);
    }

    /// Cortado o con bytes cambiados, las dos decodificaciones fallan o dan lo mismo.
    #[test]
    fn png_por_filas_falla_igual_que_el_bufer_entero() {
        for adam7 in [false, true] {
            let bueno = png_a_mano(37, 23, 6, 16, adam7, false, 7);
            for corte in (8..bueno.len()).step_by(7) {
                igual(&bueno[..corte], &format!("adam7 {adam7} cortado en {corte}"));
            }
            for pos in (33..bueno.len()).step_by(11) {
                let mut malo = bueno.clone();
                malo[pos] ^= 0x5A;
                igual(&malo, &format!("adam7 {adam7} byte {pos} cambiado"));
            }
        }
    }

    /// PNG del codificador del crate (deflate de verdad y filtros por fila) de 8 y 16 bits, paleta y gris+alfa.
    #[test]
    fn png_por_filas_con_el_codificador_del_crate() {
        let casos: &[(png::ColorType, png::BitDepth, usize)] = &[
            (png::ColorType::Rgba, png::BitDepth::Sixteen, 8),
            (png::ColorType::Rgb, png::BitDepth::Eight, 3),
            (png::ColorType::GrayscaleAlpha, png::BitDepth::Eight, 2),
            (png::ColorType::Grayscale, png::BitDepth::Sixteen, 2),
            (png::ColorType::Indexed, png::BitDepth::Eight, 1),
        ];
        for &(color, bits, bpp) in casos {
            let (ancho, alto) = (101usize, 67usize);
            let datos: Vec<u8> = (0..ancho * alto * bpp).map(|i| muestra(i, i / 7, 0, 8, 3) as u8).collect();
            let mut salida = Vec::new();
            {
                let mut enc = png::Encoder::new(&mut salida, ancho as u32, alto as u32);
                enc.set_color(color);
                enc.set_depth(bits);
                if color == png::ColorType::Indexed {
                    enc.set_palette((0..768).map(|i| (i * 7 % 256) as u8).collect::<Vec<u8>>());
                }
                let mut w = enc.write_header().unwrap();
                w.write_image_data(&datos).unwrap();
            }
            igual(&salida, &format!("{color:?} {bits:?}"));
        }
    }

    /// Un error del aviso corta la decodificación antes de reservar los píxeles.
    #[test]
    fn un_error_del_aviso_corta_la_decodificacion() {
        let datos = png_a_mano(16, 16, 2, 8, false, false, 1);
        let mut visto = None;
        let r = decodificar_con(&datos, MAX_PIXELES, &mut |alto, ancho| {
            visto = Some((alto, ancho));
            Err("no cabe".into())
        }, &|| None);
        assert_eq!(r.unwrap_err(), "no cabe");
        assert_eq!(visto, Some((16, 16)));
    }

    /// un lado de más de 2^20 (el tope de `cv2.imdecode`) se rechaza en la cabecera aunque los
    /// píxeles quepan; justo en el tope se decodifica. Antes, 2^20 + 1 de ancho se decodificaba, y el lector PNG crece
    /// con la fila (150 M x 1 en 1.2 MB de archivo le hacía pedir GB).
    #[test]
    fn un_lado_mayor_que_el_de_cv2_se_rechaza_en_la_cabecera() {
        let ancho = (MAX_LADO + 1) as usize;
        let r = decodificar(&png_a_mano(ancho, 1, 0, 8, false, false, 3), MAX_PIXELES);
        assert!(r.as_ref().is_err_and(|e| e.contains("por lado")), "{:?}", r.map(|i| i.ancho));
        let r = decodificar(&png_a_mano(1, ancho, 0, 8, false, false, 3), MAX_PIXELES);
        assert!(r.as_ref().is_err_and(|e| e.contains("por lado")), "{:?}", r.map(|i| i.alto));
        let img = decodificar(&png_a_mano(MAX_LADO as usize, 1, 0, 8, false, false, 3), MAX_PIXELES).unwrap();
        assert_eq!((img.alto, img.ancho), (1, MAX_LADO as usize));
    }
}
