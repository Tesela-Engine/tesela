//! `recetas.corregir` de Legere (nivel 1) en el orden de Legere: deskew -> ruido -> fondo (aplanado + niveles) -> afilado.
//!
//! Portado lo que dispara en los documentos de prueba, por aporte de CER x frecuencia. Sin portar:
//! foto/UVDoc, sombra dura, CLAHE, gamma, niveles por zona con bandera, juez de color, reescalado de texto diminuto y
//! nivel 2; en esos casos la página sale como si la receta no aplicara.
use crate::cv::{afin, area, filtros, flotante, gris, morf};
use crate::diag::{Diagnostico, diagnosticar};
use crate::foto;
use ocr::Imagen;
use ocr::cv::resize::redimensionar_lineal_par;
use std::borrow::Cow;
use std::time::Instant;

pub const UMBRAL_DESKEW: f64 = 0.4;
/// Tope de trabajo del lado largo de una imagen suelta (`LEGERE_MAX_LADO_IMG`).
pub const MAX_LADO_IMG: usize = 3200;
/// Densidad que se asume si la imagen no la declara.
pub const DPI_DEFECTO: u32 = 300;
const AFILADO: f32 = 0.8;
const TINTA_TENUE_MAX: f32 = 100.0;
const CAMBIO_MIN: f32 = 6.0;
const RANGO_MIN: f32 = 6.0;
/// En fotos la tinta tenue exige además tinta/papel >= esto (`niveles.RAZON_TINTA_FOTO`).
pub const RAZON_TINTA_FOTO: f64 = 0.7;

/// `imagenes.escala_de_carga`: (escala <= 1, dpi de trabajo).
pub fn escala_de_carga(lado_largo: usize, dpi: u32, max_lado: usize) -> (f64, u32) {
    if max_lado == 0 || lado_largo <= max_lado || dpi == 0 {
        return (1.0, dpi);
    }
    let dpi_trabajo = ((dpi as u64 * max_lado as u64) / lado_largo as u64).max(1) as u32;
    let escala = dpi_trabajo as f64 / dpi as f64;
    if escala >= 1.0 { (1.0, dpi) } else { (escala, dpi_trabajo) }
}

/// Reduce con INTER_AREA al tope de trabajo si la imagen lo supera (acepta 1 o 3 canales).
fn ingerir(img: &Imagen, dpi: u32) -> Option<Imagen> {
    let (escala, _) = escala_de_carga(img.alto.max(img.ancho), dpi, MAX_LADO_IMG);
    if escala >= 1.0 {
        return None;
    }
    let ancho = ((img.ancho as f64 * escala).round_ties_even() as usize).max(1);
    let alto = ((img.alto as f64 * escala).round_ties_even() as usize).max(1);
    Some(area::reducir_area(img, ancho, alto))
}

/// Ingesta de una imagen suelta: reduce con INTER_AREA al tope de trabajo (como `ingesta.iterar_paginas`).
pub fn preparar_ingesta(img: &Imagen, dpi: u32) -> Imagen {
    if gris::es_gris_bgr(img) {
        let g = gris::canal(img, 0);
        return gris::replicar(&ingerir(&g, dpi).unwrap_or(g));
    }
    ingerir(img, dpi).unwrap_or_else(|| img.clone())
}

/// Ingesta + corrección de una imagen suelta en un solo paso. Una página gris guardada como BGR se trabaja en un plano de
/// un canal de principio a fin y se replica una sola vez al final (mismos bits que `preparar_ingesta` + `corregir_pagina`).
pub fn procesar_imagen(img: &Imagen, dpi: u32) -> (Imagen, Informe) {
    procesar_imagen_con(img, dpi, &Opciones::default())
}

/// Corrección de una foto con UVDoc: recibe la imagen BGR de 3 canales y devuelve la página enderezada (mismo tamaño).
pub type Uvdoc<'a> = &'a (dyn Fn(&Imagen) -> Result<Imagen, String> + Sync);

/// Piezas externas que `pre` no trae (hoy solo UVDoc: sin él las fotos salen como escaneos).
#[derive(Default, Clone, Copy)]
pub struct Opciones<'a> {
    pub uvdoc: Option<Uvdoc<'a>>,
    /// Tras el diagnóstico, `true` = esta página no se corrige aquí (la devuelve sin tocar, con `Informe::rechazada`): el
    /// llamador la manda por otro camino (las banderas que el pre nativo no sabe tratar).
    pub rechazar: Option<&'a (dyn Fn(&Diagnostico) -> bool + Sync)>,
    /// `true` = la llamada ya venció (plazo o cancelación). Se mira antes de la ingesta y de cada receta,
    /// nunca dentro: cortada, sale una imagen vacía (0x0) con `Informe::cortada` y quien llama descarta la página. Sin
    /// DPI la página entra al pre a su tamaño (150 Mpx: segundos) y el plazo no la cortaba.
    pub cortar: Option<&'a (dyn Fn() -> bool + Sync)>,
}

/// La salida de un pre cortado: sin píxeles (el llamador la descarta).
fn cortada(canales: usize, mut inf: Informe) -> (Imagen, Informe) {
    inf.cortada = true;
    (Imagen { alto: 0, ancho: 0, canales, datos: Vec::new() }, inf)
}

pub fn procesar_imagen_con(img: &Imagen, dpi: u32, opts: &Opciones) -> (Imagen, Informe) {
    let t = Instant::now();
    let es_gris = gris::es_gris_bgr(img);
    let plano = if es_gris { Some(gris::canal(img, 0)) } else { None };
    let base = plano.as_ref().unwrap_or(img);
    let mut tiempos = vec![("a_plano", t.elapsed().as_secs_f64() * 1e3)];
    if opts.cortar.is_some_and(|f| f()) {
        return cortada(img.canales, Informe { tiempos_ms: tiempos, ..Default::default() });
    }
    let t = Instant::now();
    let ing = ingerir(base, dpi);
    tiempos.push(("ingesta", t.elapsed().as_secs_f64() * 1e3));
    let (sal, mut inf) = corregir_interno(ing.as_ref().unwrap_or(base), opts);
    tiempos.append(&mut inf.tiempos_ms);
    if inf.cortada {
        inf.tiempos_ms = tiempos;
        return cortada(img.canales, inf);
    }
    let t = Instant::now();
    let sal = if es_gris && sal.canales == 1 { gris::replicar(&sal) } else { sal };
    tiempos.push(("replicar", t.elapsed().as_secs_f64() * 1e3));
    inf.tiempos_ms = tiempos;
    (sal, inf)
}

#[derive(Clone, Debug, Default)]
pub struct Informe {
    pub diag: Diagnostico,
    pub deskew: bool,
    pub ruido: bool,
    pub aplanado: bool,
    pub niveles: bool,
    pub afilado: bool,
    pub foto: bool,
    /// `Opciones::rechazar` dijo que sí: la imagen sale sin corregir.
    pub rechazada: bool,
    /// `Opciones::cortar` dijo que sí antes de terminar: la imagen sale vacía.
    pub cortada: bool,
    /// (receta, milisegundos), en el orden en que corrieron.
    pub tiempos_ms: Vec<(&'static str, f64)>,
}

/// Aplica `f` a un plano si la imagen es gris-BGR (y replica), o a cada canal si tiene color.
fn por_canal(img: &Imagen, mut f: impl FnMut(&Imagen) -> Imagen) -> Imagen {
    if img.canales == 1 {
        return f(img);
    }
    if gris::es_gris_bgr(img) {
        return gris::replicar(&f(&gris::canal(img, 0)));
    }
    let planos: Vec<Imagen> = (0..img.canales).map(|k| f(&gris::canal(img, k))).collect();
    let mut datos = rutinas::memoria::ceros_o_panico::<u8>(img.datos.len());
    for (k, p) in planos.iter().enumerate() {
        for (i, &v) in p.datos.iter().enumerate() {
            datos[i * img.canales + k] = v;
        }
    }
    Imagen { alto: img.alto, ancho: img.ancho, canales: img.canales, datos }
}

/// Saturación media HSV (0-255) de la imagen reducida a 128 px: `_colorida`.
fn colorida(img: &Imagen) -> bool {
    if img.canales != 3 {
        return false;
    }
    let chico = area::reducir_lado(img, 128);
    let (mut s, mut n) = (0u64, 0u64);
    for p in chico.datos.chunks_exact(3) {
        let v = p[0].max(p[1]).max(p[2]) as i64;
        let m = p[0].min(p[1]).min(p[2]) as i64;
        if v > 0 {
            let sdiv = (((255i64) << 12) as f64 / v as f64).round_ties_even() as i64;
            s += (((v - m) * sdiv + (1 << 11)) >> 12) as u64;
        }
        n += 1;
    }
    s as f64 / n as f64 > 8.0
}

/// `recetas._aplanar_fondo` sobre un plano: flat-field por el fondo estimado, con el piso de borde duro.
fn aplanar_plano(c: &Imagen, colorida: bool) -> Imagen {
    let chico = morf::dilatar(&morf::dilatar(&area::reducir_lado(c, 256), 3, 3), 3, 3);
    let sigma = chico.alto.max(chico.ancho) as f64 / 12.0;
    let mut fondo_chico = filtros::gauss_u8(&chico, sigma);
    if !colorida {
        let corto = filtros::gauss_u8(&chico, 2.0);
        let n = fondo_chico.datos.len() as f64;
        let cuenta = fondo_chico
            .datos
            .iter()
            .zip(&corto.datos)
            .filter(|&(&f, &cc)| {
                let grande = (f as f32).max(1.0);
                (cc as f32 - grande) / grande > 0.20f32
            })
            .count();
        if cuenta as f64 / n >= 0.022 {
            for (f, &cc) in fondo_chico.datos.iter_mut().zip(&corto.datos) {
                *f = (*f).max(cc);
            }
        }
    }
    let fondo = redimensionar_lineal_par(&fondo_chico, c.ancho, c.alto, crate::par::hilos()).expect("dimensiones válidas");
    // 255 / max(f, 1) para cada valor posible del fondo (mismos f32 que la división por píxel)
    let q: Vec<f32> = (0..256).map(|f| 255.0f32 / (f as f32).max(1.0)).collect();
    let mut datos = rutinas::memoria::ceros_o_panico::<u8>(c.datos.len());
    crate::par::franjas_mut(&mut datos, c.ancho, 64, |y0, trozo| {
        let desde = y0 * c.ancho;
        let (ent, fon) = (&c.datos[desde..desde + trozo.len()], &fondo.datos[desde..desde + trozo.len()]);
        for ((d, &v), &f) in trozo.iter_mut().zip(ent).zip(fon) {
            *d = (v as f32 * q[f as usize]).clamp(0.0, 255.0) as u8;
        }
    });
    Imagen { alto: c.alto, ancho: c.ancho, canales: 1, datos }
}

fn cuantiles_celdas(plano: &Imagen, celda: usize, pct: f64) -> (Vec<f32>, usize, usize) {
    let (h, w) = (plano.alto, plano.ancho);
    let (gy, gx) = ((h / celda).max(1), (w / celda).max(1));
    let lin = |n: usize, g: usize| -> Vec<usize> {
        let paso = n as f64 / g as f64;
        (0..=g).map(|i| if i == g { n } else { (i as f64 * paso) as usize }).collect()
    };
    let (ys, xs) = (lin(h, gy), lin(w, gx));
    let mut sal = vec![0f32; gy * gx];
    let mut buf: Vec<u8> = Vec::new();
    for i in 0..gy {
        for j in 0..gx {
            buf.clear();
            for y in ys[i]..ys[i + 1] {
                buf.extend_from_slice(&plano.datos[y * w + xs[j]..y * w + xs[j + 1]]);
            }
            sal[i * gx + j] = filtros::percentil_u8(&buf, pct) as f32;
        }
    }
    (sal, gy, gx)
}

/// k-ésimo menor (0-based) de valores NO negativos, por selección con histograma de los 16 bits altos (dos pasadas).
fn kesimo_no_negativo(v: &[f32], k: usize) -> f32 {
    let mut hist = rutinas::memoria::ceros_o_panico::<u32>(1 << 16);
    for x in v {
        hist[(x.to_bits() >> 16) as usize] += 1;
    }
    let (mut acum, mut bin) = (0usize, 0usize);
    for (i, &h) in hist.iter().enumerate() {
        if acum + h as usize > k {
            bin = i;
            break;
        }
        acum += h as usize;
    }
    let mut cand: Vec<f32> = rutinas::memoria::recoger_o_panico(hist[bin] as usize, v.iter().copied().filter(|x| (x.to_bits() >> 16) as usize == bin));
    let r = k - acum;
    cand.select_nth_unstable_by(r, |a, b| a.total_cmp(b));
    cand[r]
}

fn mediana_f32(v: &[f32]) -> f32 {
    if v.len() > 100_000 && v.iter().all(|x| *x >= 0.0) {
        let n = v.len();
        let b = kesimo_no_negativo(v, n / 2);
        if n % 2 == 1 {
            return b;
        }
        let a = kesimo_no_negativo(v, n / 2 - 1);
        return ((a as f64 + b as f64) / 2.0) as f32;
    }
    let mut c = rutinas::memoria::con_capacidad_o_panico(v.len());
    c.extend_from_slice(v);
    let n = c.len();
    let k = n / 2;
    c.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
    let b = c[k];
    if n % 2 == 1 {
        return b;
    }
    let a = c[..k].iter().copied().fold(f32::MIN, f32::max);
    ((a as f64 + b as f64) / 2.0) as f32
}

/// Mapas chicos de `niveles.mapas_papel_tinta` (papel en rejilla de 32 px, razón tinta/papel en rejilla de 96) y sus formas;
/// se expanden al tamaño de la imagen fila a fila. `None` = sin tinta que realzar.
struct MapasChicos {
    papel: Vec<f32>,
    papel_forma: (usize, usize),
    razon: Vec<f32>,
    razon_forma: (usize, usize),
}

fn mapas_papel_tinta(g: &Imagen) -> Option<MapasChicos> {
    let (alto, ancho) = (g.alto, g.ancho);
    let escala = (1024.0 / alto.max(ancho) as f64).min(1.0);
    let minimo = morf::erosionar(g, 3, 3);
    let (gris_r, minimo_r) = if escala < 1.0 {
        let (tw, th) = (((ancho as f64 * escala) as usize).max(1), ((alto as f64 * escala) as usize).max(1));
        (area::reducir_area(g, tw, th), area::reducir_area(&minimo, tw, th))
    } else {
        (g.clone(), minimo)
    };
    let (papel_c, pcy, pcx) = cuantiles_celdas(&gris_r, 32, 90.0);
    let (papel_g, gy, gx) = cuantiles_celdas(&gris_r, 96, 90.0);
    let (tinta_g, _, _) = cuantiles_celdas(&minimo_r, 96, 1.5);
    let rango: Vec<f32> = papel_g.iter().zip(&tinta_g).map(|(p, t)| p - t).collect();
    let mut ord: Vec<f64> = rango.iter().map(|&v| v as f64).collect();
    ord.sort_by(|a, b| a.total_cmp(b));
    let p75 = filtros::percentil_ordenado(&ord, 75.0) as f32;
    let umbral = (0.6f32 * p75).max(RANGO_MIN);
    let validas: Vec<bool> = rango.iter().map(|&r| r >= umbral).collect();
    let rv: Vec<f32> = rango.iter().zip(&validas).filter(|(_, v)| **v).map(|(r, _)| *r).collect();
    if rv.is_empty() || mediana_f32(&rv) < RANGO_MIN {
        return None;
    }
    let razon0: Vec<f32> = papel_g.iter().zip(&tinta_g).map(|(p, t)| (t / p.max(1.0)).clamp(0.0, 0.98)).collect();
    let rzv: Vec<f32> = razon0.iter().zip(&validas).filter(|(_, v)| **v).map(|(r, _)| *r).collect();
    let med = mediana_f32(&rzv);
    let razon: Vec<f32> = razon0.iter().zip(&validas).map(|(&r, &v)| if v { r } else { med }).collect();
    let razon = filtros::caja3_f32(&razon, gy, gx);
    let papel_c = filtros::caja3_f32(&papel_c, pcy, pcx);
    Some(MapasChicos { papel: papel_c, papel_forma: (pcy, pcx), razon, razon_forma: (gy, gx) })
}

/// Mapa chico expandido en horizontal a `ancho` (una fila por fila del mapa) y las filas de interpolación vertical
/// `(a, b, f)` de cada fila de salida: reproduce `Remuestreo` sin repetir la pasada horizontal en cada fila de salida.
struct Expandido {
    horiz: Vec<f32>,
    ancho: usize,
    ver: Vec<(usize, usize, f32)>,
}

impl Expandido {
    fn nuevo(mapa: &[f32], forma: (usize, usize), alto: usize, ancho: usize) -> Self {
        let r = flotante::Remuestreo::nuevo(mapa, forma.0, forma.1, alto, ancho);
        let mut horiz = rutinas::memoria::con_capacidad_o_panico(forma.0 * ancho);
        let mut fila = rutinas::memoria::con_capacidad_o_panico(ancho);
        for y in 0..forma.0 {
            r.fila_horizontal(y, &mut fila);
            horiz.extend_from_slice(&fila);
        }
        Expandido { horiz, ancho, ver: r.filas_verticales() }
    }

    /// Fila `dy` de la imagen expandida en `sal` (`p*(1-f) + q*f` en f32, como `Remuestreo::fila`).
    fn fila(&self, dy: usize, sal: &mut [f32]) {
        let (a, b, f) = self.ver[dy];
        let (p, q) = (&self.horiz[a * self.ancho..(a + 1) * self.ancho], &self.horiz[b * self.ancho..(b + 1) * self.ancho]);
        let g = 1.0 - f;
        for ((s, &x), &y) in sal.iter_mut().zip(p).zip(q) {
            *s = x * g + y * f;
        }
    }
}

/// Estadísticos de una franja en la pasada 1 de `niveles_tras_aplanado`.
struct Pasada1 {
    hist: Vec<u32>,
    max_papel: f32,
    max_tinta: f32,
    hay_negativo: bool,
}

/// `niveles.niveles_tras_aplanado` (+ `niveles_por_zona` si procede): `None` = la imagen queda tal cual.
fn niveles_tras_aplanado(img: &Imagen, razon_min: Option<f64>) -> Option<Imagen> {
    let propio;
    let g: &Imagen = if img.canales == 1 {
        img
    } else {
        propio = gris::bgr_a_gris(img);
        &propio
    };
    let m = mapas_papel_tinta(g)?;
    let (alto, ancho) = (g.alto, g.ancho);
    let ep = Expandido::nuevo(&m.papel, m.papel_forma, alto, ancho);
    let er = Expandido::nuevo(&m.razon, m.razon_forma, alto, ancho);
    // papel (>= 1) y tinta (= papel * razón) de la fila `dy`
    let fila = |dy: usize, fp: &mut [f32], fr: &mut [f32]| {
        ep.fila(dy, fp);
        fp.iter_mut().for_each(|v| *v = v.max(1.0));
        er.fila(dy, fr);
        fr.iter_mut().zip(fp.iter()).for_each(|(r, &p)| *r *= p);
    };
    // pasada 1: extremos e histograma de la tinta (para su mediana exacta o, si basta, acotada)
    let n = alto * ancho;
    let parciales = crate::par::franjas(alto, 64, |_, rango| {
        let mut st = Pasada1 { hist: rutinas::memoria::ceros_o_panico::<u32>(1 << 16), max_papel: 0.0, max_tinta: f32::MIN, hay_negativo: false };
        let (mut fp, mut fr) = (rutinas::memoria::ceros_o_panico::<f32>(ancho), rutinas::memoria::ceros_o_panico::<f32>(ancho));
        for dy in rango {
            fila(dy, &mut fp, &mut fr);
            for (&p, &t) in fp.iter().zip(&fr) {
                st.max_papel = st.max_papel.max((255.0 - p).abs());
                st.max_tinta = st.max_tinta.max(t);
                st.hay_negativo |= t < 0.0;
                st.hist[(t.to_bits() >> 16) as usize] += 1;
            }
        }
        st
    });
    let mut hist = rutinas::memoria::ceros_o_panico::<u32>(1 << 16);
    let (mut max_papel, mut max_tinta, mut hay_negativo) = (0.0f32, f32::MIN, false);
    for st in &parciales {
        max_papel = max_papel.max(st.max_papel);
        max_tinta = max_tinta.max(st.max_tinta);
        hay_negativo |= st.hay_negativo;
        for (h, &v) in hist.iter_mut().zip(&st.hist) {
            *h += v;
        }
    }
    if hay_negativo {
        return None; // no ocurre (papel >= 1 y razón >= 0); por seguridad no se toca
    }
    if max_papel.max(max_tinta) < CAMBIO_MIN {
        return None;
    }
    if let Some(rm) = razon_min {
        // fotos: además la tinta mediana debe ser >= rm x el papel mediano (medianas exactas; ruta rara, sin atajos)
        let (mut ps, mut ts) = (rutinas::memoria::con_capacidad_o_panico(n), rutinas::memoria::con_capacidad_o_panico(n));
        let (mut fp, mut fr) = (rutinas::memoria::ceros_o_panico::<f32>(ancho), rutinas::memoria::ceros_o_panico::<f32>(ancho));
        for dy in 0..alto {
            fila(dy, &mut fp, &mut fr);
            ps.extend_from_slice(&fp);
            ts.extend_from_slice(&fr);
        }
        let mt = mediana_f32(&ts);
        if mt <= TINTA_TENUE_MAX || (mt as f64) < rm * mediana_f32(&ps) as f64 {
            return None;
        }
    } else {
        let (ka, kb) = (if n % 2 == 0 { n / 2 - 1 } else { n / 2 }, n / 2);
        let buscar = |k: usize| {
            let mut acum = 0usize;
            for (i, &h) in hist.iter().enumerate() {
                if acum + h as usize > k {
                    return (i, acum);
                }
                acum += h as usize;
            }
            (hist.len() - 1, acum)
        };
        let ((bin_a, bajo_a), (bin_b, _)) = (buscar(ka), buscar(kb));
        // Solo importa si la mediana pasa de TINTA_TENUE_MAX: con los límites de los dos bins se decide casi siempre sin la pasada exacta.
        let (inf_a, sup_a) = (f32::from_bits((bin_a as u32) << 16), f32::from_bits(((bin_a as u32) << 16) | 0xFFFF));
        let (inf_b, sup_b) = (f32::from_bits((bin_b as u32) << 16), f32::from_bits(((bin_b as u32) << 16) | 0xFFFF));
        let med = |a: f32, b: f32| if n % 2 == 1 { b } else { ((a as f64 + b as f64) / 2.0) as f32 };
        if med(sup_a, sup_b) <= TINTA_TENUE_MAX {
            return None;
        }
        if med(inf_a, inf_b) <= TINTA_TENUE_MAX {
            // dudosa: mediana exacta con los candidatos de los bins extremos
            let (mut fp, mut fr) = (rutinas::memoria::ceros_o_panico::<f32>(ancho), rutinas::memoria::ceros_o_panico::<f32>(ancho));
            let mut cand: Vec<f32> = Vec::new();
            for dy in 0..alto {
                fila(dy, &mut fp, &mut fr);
                cand.extend(fr.iter().copied().filter(|t| {
                    let b = (t.to_bits() >> 16) as usize;
                    b >= bin_a && b <= bin_b
                }));
            }
            cand.sort_by(|a, b| a.total_cmp(b));
            let (va, vb) = (cand[ka - bajo_a], cand[kb - bajo_a]);
            if med(va, vb) <= TINTA_TENUE_MAX {
                return None;
            }
        }
    }
    // pasada 3: aplicar
    let c = img.canales;
    let mut datos = rutinas::memoria::ceros_o_panico::<u8>(alto * ancho * c);
    let origen: &[u8] = &img.datos;
    crate::par::franjas_mut(&mut datos, ancho * c, 64, |y0, trozo| {
        let (mut fp, mut fr) = (rutinas::memoria::ceros_o_panico::<f32>(ancho), rutinas::memoria::ceros_o_panico::<f32>(ancho));
        let mut esc = rutinas::memoria::ceros_o_panico::<f32>(ancho);
        for (n, sal) in trozo.chunks_exact_mut(ancho * c).enumerate() {
            let dy = y0 + n;
            fila(dy, &mut fp, &mut fr);
            for ((e, &p), &t) in esc.iter_mut().zip(&fp).zip(&fr) {
                *e = 255.0f32 / (p - t).max(1.0);
            }
            let ent = &origen[dy * ancho * c..(dy + 1) * ancho * c];
            if c == 1 {
                for (((d, &v), &t), &e) in sal.iter_mut().zip(ent).zip(&fr).zip(&esc) {
                    *d = ((v as f32 - t) * e).clamp(0.0, 255.0) as i32 as u8;
                }
            } else {
                for (((d, v), &t), &e) in sal.chunks_exact_mut(c).zip(ent.chunks_exact(c)).zip(&fr).zip(&esc) {
                    for k in 0..c {
                        d[k] = ((v[k] as f32 - t) * e).clamp(0.0, 255.0) as i32 as u8;
                    }
                }
            }
        }
    });
    Some(Imagen { alto, ancho, canales: c, datos })
}

fn afilar_plano(c: &Imagen) -> Imagen {
    let suave = filtros::gauss_u8(c, 1.2);
    let datos = rutinas::memoria::recoger_o_panico(
        c.datos.len(),
        c.datos
            .iter()
            .zip(&suave.datos)
            .map(|(&x, &s)| ((x as f32) * (1.0 + AFILADO) + (s as f32) * (-AFILADO)).clamp(0.0, 255.0))
            .map(|v| area::redondear_f32(v) as u8),
    );
    Imagen { alto: c.alto, ancho: c.ancho, canales: 1, datos }
}

/// Diagnóstico + recetas que sus banderas piden. Devuelve la imagen corregida (o la misma si nada dispara).
pub fn corregir_pagina(img: &Imagen) -> (Imagen, Informe) {
    if gris::es_gris_bgr(img) {
        let (sal, inf) = corregir_interno(&gris::canal(img, 0), &Opciones::default());
        return (gris::replicar(&sal), inf);
    }
    corregir_interno(img, &Opciones::default())
}

/// `img` con 1 canal (página gris) o con color; las páginas gris-BGR entran ya como plano.
fn corregir_interno(img: &Imagen, opts: &Opciones) -> (Imagen, Informe) {
    let mut inf = Informe::default();
    let marca = |inf: &mut Informe, nombre: &'static str, t: Instant| inf.tiempos_ms.push((nombre, t.elapsed().as_secs_f64() * 1e3));
    let cortar = || opts.cortar.is_some_and(|f| f());
    // antes de cada receta (cada una es una pasada entera sobre la página)
    macro_rules! mirar_corte {
        () => {
            if cortar() {
                inf.cortada = true;
                return (Imagen { alto: 0, ancho: 0, canales: img.canales, datos: Vec::new() }, inf);
            }
        };
    }
    // foto: UVDoc primero y el diagnóstico se mide sobre la página enderezada (las banderas de la foto original ya no valen)
    let mut era_foto = false;
    let mut salida: Cow<'_, Imagen> = Cow::Borrowed(img);
    if let Some(uvdoc) = opts.uvdoc {
        mirar_corte!();
        let t = Instant::now();
        if foto::detectar(img).is_some() {
            let entrada = if img.canales == 1 { Cow::Owned(gris::replicar(img)) } else { Cow::Borrowed(img) };
            match uvdoc(&entrada) {
                Ok(s) => {
                    salida = Cow::Owned(s);
                    era_foto = true;
                }
                Err(e) if e.is_empty() => {}
                Err(e) => eprintln!("pre: UVDoc falló ({e}); la página sigue como escaneo"),
            }
        }
        marca(&mut inf, "foto", t);
    }
    inf.foto = era_foto;
    let t = Instant::now();
    mirar_corte!();
    inf.diag = diagnosticar(&salida);
    marca(&mut inf, "diagnosticar", t);
    let d = inf.diag.clone();
    if opts.rechazar.is_some_and(|f| f(&d)) {
        inf.rechazada = true;
        return (salida.into_owned(), inf);
    }
    if d.skew.abs() > UMBRAL_DESKEW {
        mirar_corte!();
        let t = Instant::now();
        salida = Cow::Owned(afin::rotar_sin_recorte(&salida, -d.skew));
        inf.deskew = true;
        marca(&mut inf, "deskew", t);
    }
    if d.ruidosa {
        mirar_corte!();
        let t = Instant::now();
        salida = Cow::Owned(por_canal(&salida, filtros::mediana3));
        inf.ruido = true;
        marca(&mut inf, "ruido", t);
    }
    if d.iluminacion_desigual {
        mirar_corte!();
        let t = Instant::now();
        let col = colorida(&salida);
        salida = Cow::Owned(por_canal(&salida, |c| aplanar_plano(c, col)));
        inf.aplanado = true;
        marca(&mut inf, "aplanar", t);
        // niveles tras el aplanado solo para páginas sin bandera de contraste/brillo (con bandera actúa el camino por zona, sin portar)
        if !(d.oscura || d.lavada || d.bajo_contraste || d.tinta_tenue) {
            mirar_corte!();
            let t = Instant::now();
            if let Some(n) = niveles_tras_aplanado(&salida, if era_foto { Some(RAZON_TINTA_FOTO) } else { None }) {
                salida = Cow::Owned(n);
                inf.niveles = true;
            }
            marca(&mut inf, "niveles_tras", t);
        }
    }
    if d.borrosa {
        mirar_corte!();
        let t = Instant::now();
        salida = Cow::Owned(por_canal(&salida, afilar_plano));
        inf.afilado = true;
        marca(&mut inf, "afilar", t);
    }
    (salida.into_owned(), inf)
}
