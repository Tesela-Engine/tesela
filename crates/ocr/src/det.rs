//! Detector DB (PP-OCR det): entrada del modelo y posproceso del mapa de probabilidad, como `deteccion.py` de Legere.
//!
//! Alcance: la ruta de una sola pasada (`_detectar_region`). El mosaico 2x2 y las bandas de Legere (opt-in, para
//! páginas gigantes) no están aquí. Todo el orden de operaciones y la aritmética (f32 donde numpy usa f32, f64
//! donde Python usa float) siguen el original.
use crate::cv::contornos::{encontrar_contornos, Contorno};
use crate::cv::poligono::rellenar_poligono;
use crate::cv::rect::{puntos_caja, rect_area_minima, rect_area_minima_bruta, Rect};
use crate::cv::resize::redimensionar_lineal_par;
use crate::cv::dilatar_2x2;
use crate::{Error, Imagen};

pub const LADO_MIN_CAJA: f64 = 3.0;
pub const SCORE_RESCATE: f64 = 0.25;
pub const LADO_MIN_RESCATE: f64 = 1.5;
pub const MIN_VECINOS_RESCATE: usize = 2;
pub const MAX_ANCHO_ALTO_RESCATE: f64 = 2.0;
pub const MAX_CONTORNOS: usize = 1000;
/// cajas que puede añadir el rescate en columna, como mucho. Cada marca se compara con todas las cajas y
/// cada rescatada se vuelve vecina de la siguiente: con decenas de miles de puntos en columna (un mapa sintético) era
/// cuadrático, 70 mil cajas en 7 s, y la página fallaba igual después por el tope de líneas.
pub const MAX_RESCATES: usize = MAX_CONTORNOS;
/// marcas que mira el rescate (candidatas y chicas), como mucho.
pub const MAX_RESCATABLES: usize = 8 * MAX_CONTORNOS;
const MEDIA: [f32; 3] = [0.485, 0.456, 0.406];
const DESV: [f32; 3] = [0.229, 0.224, 0.225];

pub type Caja = [[f32; 2]; 4];

#[derive(Clone, Copy, Debug)]
pub struct ParamsDet {
    pub umbral_binario: f64,
    pub umbral_caja: f64,
    pub ratio_unclip: f64,
    /// `true` = "slow" (media dentro del polígono del contorno), el defecto del producto.
    pub score_lento: bool,
}

impl ParamsDet {
    /// `PP-OCRv6_tiny_det` (inference.yml oficial): thresh 0.2, box_thresh 0.4, unclip 1.4.
    pub const V6_TINY: ParamsDet = ParamsDet { umbral_binario: 0.2, umbral_caja: 0.4, ratio_unclip: 1.4, score_lento: true };
    /// Los det v5 de Legere (afinados en su fase 0).
    pub const V5: ParamsDet = ParamsDet { umbral_binario: 0.3, umbral_caja: 0.6, ratio_unclip: 1.5, score_lento: true };
}

/// Entrada del det: tensor NCHW f32 [1, 3, alto_r, ancho_r] y los ratios para volver a píxeles originales.
pub struct EntradaDet {
    pub tensor: Vec<f32>,
    pub alto: usize,
    pub ancho: usize,
    pub ratio_x: f64,
    pub ratio_y: f64,
}

fn multiplo_32(v: usize, escala: f64) -> usize {
    let truncado = (v as f64 * escala) as i64 as f64;
    let m = ((truncado / 32.0).round_ties_even() as i64) * 32;
    m.max(32) as usize
}

/// `preprocesar`: redimensiona (sin agrandar) a múltiplo de 32 y normaliza ImageNet sobre el BGR/255.
pub fn preprocesar(img: &Imagen, limite_lado: usize) -> Result<EntradaDet, Error> {
    preprocesar_par(img, limite_lado, 1)
}

/// Igual, con el redimensionado repartido en `hilos` hilos (salida idéntica).
pub fn preprocesar_par(img: &Imagen, limite_lado: usize, hilos: usize) -> Result<EntradaDet, Error> {
    if img.canales != 3 || img.alto == 0 || img.ancho == 0 {
        return Err(Error::Formato("el det espera una imagen BGR de 3 canales".into()));
    }
    let escala = (limite_lado as f64 / img.alto.max(img.ancho) as f64).min(1.0);
    let (alto_r, ancho_r) = (multiplo_32(img.alto, escala), multiplo_32(img.ancho, escala));
    let redim = redimensionar_lineal_par(img, ancho_r, alto_r, hilos)?;
    let plano = alto_r * ancho_r;
    let mut tensor = rutinas::memoria::ceros::<f32>(3 * plano).map_err(|e| Error::SinMemoria(format!("det: {e}")))?;
    for c in 0..3 {
        // tabla de los 256 valores posibles: las mismas operaciones f32 que numpy, una vez por nivel
        let tabla: Vec<f32> = (0..256).map(|v| ((v as f32 / 255.0f32) - MEDIA[c]) / DESV[c]).collect();
        let dst = &mut tensor[c * plano..(c + 1) * plano];
        for (i, d) in dst.iter_mut().enumerate() {
            *d = tabla[redim.datos[i * 3 + c] as usize];
        }
    }
    Ok(EntradaDet { tensor, alto: alto_r, ancho: ancho_r, ratio_x: img.ancho as f64 / ancho_r as f64, ratio_y: img.alto as f64 / alto_r as f64 })
}

/// `_ordenar_puntos`: [sup-izq, sup-der, inf-der, inf-izq] (orden estable, como `list.sort` de Python).
fn ordenar_puntos(p: &[[f32; 2]; 4]) -> Caja {
    let mut v = p.to_vec();
    v.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut izq = vec![v[0], v[1]];
    izq.sort_by(|a, b| a[1].total_cmp(&b[1]));
    let mut der = vec![v[2], v[3]];
    der.sort_by(|a, b| a[1].total_cmp(&b[1]));
    [izq[0], der[0], der[1], izq[1]]
}

/// Rectángulo de una caja de 4 puntos flotantes. Con cajas casi exactamente rectangulares OpenCV elige entre
/// candidatos de área igual por ruido de f32 (hasta 2e-3 px de diferencia en el lado menor); la búsqueda exhaustiva
/// queda más cerca del resultado final de Legere (medido: 8e-3 px frente a 6e-4 px en las cajas de 30 páginas).
fn rect_de_caja(c: &Caja) -> Rect {
    let pts: Vec<[f64; 2]> = c.iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
    rect_area_minima_bruta(&pts)
}

/// `_expandir_caja`: unclip sin pyclipper (el rectángulo crece `área * ratio / perímetro` por lado).
fn expandir_caja(caja: &Caja, ratio: f64) -> Option<Caja> {
    let r = rect_de_caja(caja);
    let (w, h) = (r.ancho as f64, r.alto as f64);
    let perimetro = 2.0 * (w + h);
    if perimetro <= 0.0 {
        return None;
    }
    let distancia = (w * h) * ratio / perimetro;
    let nuevo = Rect { cx: r.cx, cy: r.cy, ancho: (w + 2.0 * distancia) as f32, alto: (h + 2.0 * distancia) as f32, angulo: r.angulo };
    Some(ordenar_puntos(&puntos_caja(&nuevo)))
}

/// Media del mapa dentro del polígono (`_puntuar_poligono`); `puntos` en coordenadas del mapa.
fn puntuar_poligono(mapa: &[f32], alto: usize, ancho: usize, puntos: &[[f64; 2]]) -> f64 {
    let (mut xmin, mut ymin, mut xmax, mut ymax) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for p in puntos {
        xmin = xmin.min(p[0]);
        xmax = xmax.max(p[0]);
        ymin = ymin.min(p[1]);
        ymax = ymax.max(p[1]);
    }
    let lim = |v: f64, tope: usize| (v.max(0.0) as i64).min(tope as i64 - 1) as usize;
    let (x0, x1) = (lim(xmin.floor(), ancho), lim(xmax.ceil(), ancho));
    let (y0, y1) = (lim(ymin.floor(), alto), lim(ymax.ceil(), alto));
    if x1 < x0 || y1 < y0 {
        return 0.0;
    }
    let (mw, mh) = (x1 - x0 + 1, y1 - y0 + 1);
    let mut mascara = rutinas::memoria::ceros_o_panico::<u8>(mw * mh);
    let rel: Vec<[i32; 2]> = puntos.iter().map(|p| [(p[0] - x0 as f64) as i32, (p[1] - y0 as f64) as i32]).collect();
    rellenar_poligono(&mut mascara, mh, mw, &rel);
    let (mut suma, mut n) = (0f64, 0u64);
    for y in 0..mh {
        for x in 0..mw {
            if mascara[y * mw + x] != 0 {
                suma += mapa[(y0 + y) * ancho + x0 + x] as f64;
                n += 1;
            }
        }
    }
    if n == 0 { 0.0 } else { suma / n as f64 }
}

fn envolvente(c: &Caja) -> [f64; 4] {
    let xs = [c[0][0], c[1][0], c[2][0], c[3][0]];
    let ys = [c[0][1], c[1][1], c[2][1], c[3][1]];
    let mn = |v: &[f32; 4]| v.iter().cloned().fold(f32::MAX, f32::min) as f64;
    let mx = |v: &[f32; 4]| v.iter().cloned().fold(f32::MIN, f32::max) as f64;
    [mn(&xs), mn(&ys), mx(&xs), mx(&ys)]
}

struct Candidato {
    rect: Rect,
    contorno: Contorno,
}

/// Mapa de probabilidad -> cajas 4x2 en píxeles de la imagen original, SIN ordenar (`postprocesar`).
pub fn postprocesar(
    mapa: &[f32],
    alto: usize,
    ancho: usize,
    ratio_x: f64,
    ratio_y: f64,
    ancho_orig: usize,
    alto_orig: usize,
    p: &ParamsDet,
) -> Result<Vec<Caja>, Error> {
    if mapa.len() != alto * ancho || alto == 0 || ancho == 0 {
        return Err(Error::Formato("el mapa no cuadra con su forma".into()));
    }
    let umbral = p.umbral_binario as f32;
    let mut binario = rutinas::memoria::ceros::<u8>(mapa.len()).map_err(|e| Error::SinMemoria(format!("det: {e}")))?;
    for (b, &v) in binario.iter_mut().zip(mapa) {
        *b = (v > umbral) as u8;
    }
    let binario = dilatar_2x2(&binario, alto, ancho);
    let contornos = encontrar_contornos(&binario, alto, ancho);

    let todos: Vec<Candidato> = contornos
        .into_iter()
        .map(|c| {
            let pts: Vec<[f64; 2]> = c.iter().map(|q| [q[0] as f64, q[1] as f64]).collect();
            Candidato { rect: rect_area_minima(&pts), contorno: c }
        })
        .collect();
    let lado = |c: &Candidato| c.rect.lado_menor() as f64;
    let (mut candidatos, pequenos): (Vec<Candidato>, Vec<Candidato>) = {
        let mut cand = Vec::new();
        let mut peq = Vec::new();
        for c in todos {
            if lado(&c) >= LADO_MIN_CAJA {
                cand.push(c);
            } else if lado(&c) >= LADO_MIN_RESCATE {
                peq.push(c);
            }
        }
        (cand, peq)
    };
    if candidatos.len() > MAX_CONTORNOS {
        candidatos.sort_by(|a, b| {
            let (aa, bb) = (a.rect.ancho as f64 * a.rect.alto as f64, b.rect.ancho as f64 * b.rect.alto as f64);
            bb.total_cmp(&aa)
        });
        candidatos.truncate(MAX_CONTORNOS);
    }

    let puntos_de = |c: &Contorno| -> Vec<[f64; 2]> { c.iter().map(|q| [q[0] as f64, q[1] as f64]).collect() };
    let mut cajas: Vec<Caja> = Vec::new();
    let mut puntaje_cand: Vec<f64> = Vec::with_capacity(candidatos.len());
    for c in &candidatos {
        let caja = ordenar_puntos(&puntos_caja(&c.rect));
        let pol = if p.score_lento { Some(puntuar_poligono(mapa, alto, ancho, &puntos_de(&c.contorno))) } else { None };
        let score = match pol {
            Some(s) => s,
            None => {
                let pc: Vec<[f64; 2]> = caja.iter().map(|q| [q[0] as f64, q[1] as f64]).collect();
                puntuar_poligono(mapa, alto, ancho, &pc)
            }
        };
        puntaje_cand.push(pol.unwrap_or(f64::NAN));
        if score < p.umbral_caja {
            continue;
        }
        let Some(mut exp) = expandir_caja(&caja, p.ratio_unclip) else { continue };
        let (rx, ry) = (ratio_x as f32, ratio_y as f32);
        for q in exp.iter_mut() {
            q[0] = (q[0] * rx).clamp(0.0, (ancho_orig as f32 - 1.0).max(0.0));
            q[1] = (q[1] * ry).clamp(0.0, (alto_orig as f32 - 1.0).max(0.0));
        }
        if (rect_de_caja(&exp).lado_menor() as f64) < LADO_MIN_CAJA + 2.0 {
            continue;
        }
        cajas.push(exp);
    }
    if cajas.len() >= MIN_VECINOS_RESCATE {
        let mut rescatables: Vec<&Rect> = Vec::new();
        for (c, &pj) in candidatos.iter().zip(&puntaje_cand) {
            let s = if pj.is_nan() { puntuar_poligono(mapa, alto, ancho, &puntos_de(&c.contorno)) } else { pj };
            if s >= SCORE_RESCATE {
                rescatables.push(&c.rect);
            }
        }
        for c in &pequenos {
            if rescatables.len() >= MAX_RESCATABLES {
                break;
            }
            if puntuar_poligono(mapa, alto, ancho, &puntos_de(&c.contorno)) >= SCORE_RESCATE {
                rescatables.push(&c.rect);
            }
        }
        let nuevas = rescatar_en_columna(&cajas, &rescatables, ratio_x, ratio_y, ancho_orig, alto_orig);
        cajas.extend(nuevas);
    }
    Ok(cajas)
}

fn mediana_ordenada(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn rescatar_en_columna(cajas: &[Caja], rescatables: &[&Rect], ratio_x: f64, ratio_y: f64, ancho_orig: usize, alto_orig: usize) -> Vec<Caja> {
    let mut env: Vec<[f64; 4]> = cajas.iter().map(envolvente).collect();
    let mut nuevas = Vec::new();
    for r in rescatables {
        if nuevas.len() >= MAX_RESCATES {
            break;
        }
        let (cx, cy) = (r.cx as f64 * ratio_x, r.cy as f64 * ratio_y);
        if env.iter().any(|e| e[0] <= cx && cx <= e[2] && e[1] <= cy && cy <= e[3]) {
            continue;
        }
        let vecinas: Vec<[f64; 4]> = env
            .iter()
            .filter(|e| (cx - (e[0] + e[2]) / 2.0).abs() <= 0.6 * (e[2] - e[0]) && (cy - (e[1] + e[3]) / 2.0).abs() <= 8.0 * (e[3] - e[1]))
            .cloned()
            .collect();
        if vecinas.len() < MIN_VECINOS_RESCATE {
            continue;
        }
        let cortas: Vec<[f64; 4]> = vecinas.into_iter().filter(|e| e[2] - e[0] <= MAX_ANCHO_ALTO_RESCATE * (e[3] - e[1])).collect();
        if cortas.len() < MIN_VECINOS_RESCATE {
            continue;
        }
        let alto_m = mediana_ordenada(cortas.iter().map(|e| e[3] - e[1]).collect());
        let ancho_m = mediana_ordenada(cortas.iter().map(|e| e[2] - e[0]).collect());
        let n_alto = cortas.iter().filter(|e| 0.65 * alto_m <= e[3] - e[1] && e[3] - e[1] <= 1.35 * alto_m).count();
        let n_ancho = cortas.iter().filter(|e| 0.65 * ancho_m <= e[2] - e[0] && e[2] - e[0] <= 1.35 * ancho_m).count();
        if n_alto < MIN_VECINOS_RESCATE || n_ancho < MIN_VECINOS_RESCATE {
            continue;
        }
        let x0 = (cx - ancho_m / 2.0).max(0.0);
        let x1 = (ancho_orig as f64 - 1.0).min(cx + ancho_m / 2.0);
        let y0 = (cy - alto_m / 2.0).max(0.0);
        let y1 = (alto_orig as f64 - 1.0).min(cy + alto_m / 2.0);
        if x1 - x0 < LADO_MIN_CAJA + 2.0 || y1 - y0 < LADO_MIN_CAJA + 2.0 {
            continue;
        }
        nuevas.push([[x0 as f32, y0 as f32], [x1 as f32, y0 as f32], [x1 as f32, y1 as f32], [x0 as f32, y1 as f32]]);
        env.push([x0, y0, x1, y1]);
    }
    nuevas
}

/// `ordenar_topdown` (sorted_boxes de PaddleOCR): arriba-abajo, izquierda-derecha.
pub fn ordenar_topdown(mut cajas: Vec<Caja>) -> Vec<Caja> {
    cajas.sort_by(|a, b| a[0][1].total_cmp(&b[0][1]).then(a[0][0].total_cmp(&b[0][0])));
    let n = cajas.len();
    for i in 0..n.saturating_sub(1) {
        for j in (0..=i).rev() {
            if (cajas[j + 1][0][1] - cajas[j][0][1]).abs() < 10.0 && cajas[j + 1][0][0] < cajas[j][0][0] {
                cajas.swap(j, j + 1);
            } else {
                break;
            }
        }
    }
    cajas
}

/// Detección completa dado el mapa que produjo el modelo para `entrada`.
pub fn cajas_desde_mapa(mapa: &[f32], entrada: &EntradaDet, ancho_orig: usize, alto_orig: usize, p: &ParamsDet) -> Result<Vec<Caja>, Error> {
    let cajas = postprocesar(mapa, entrada.alto, entrada.ancho, entrada.ratio_x, entrada.ratio_y, ancho_orig, alto_orig, p)?;
    Ok(ordenar_topdown(cajas))
}
