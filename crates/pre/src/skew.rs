//! `geometria.estimar_skew`: inclinación fina del texto en grados dentro de [-15, 15] (positivo = antihorario).
//!
//! Ángulo grueso por mediana ponderada de `minAreaRect` sobre barras de línea (tinta cerrada en horizontal), refinado
//! por proyección de perfiles. Aritmética en f32 donde Python usa arreglos f32, para que el resultado coincida.
use crate::cv::{area, gris, morf, umbral};
use ocr::Imagen;
use ocr::cv::contornos::encontrar_contornos_con_hueco;
use ocr::cv::rect::{puntos_caja, rect_area_minima};

pub const SKEW_MAXIMO: f64 = 15.0;
const LADO_TRABAJO: usize = 900;
const MAX_PUNTOS: usize = 20_000;
const MIN_PUNTOS: usize = 300;

/// `np.arange(desde, hasta + paso/2, paso)`.
fn arange(desde: f64, hasta: f64, paso: f64) -> Vec<f64> {
    let parada = hasta + paso / 2.0;
    let n = ((parada - desde) / paso).ceil().max(0.0) as usize;
    let delta = (desde + paso) - desde;
    (0..n).map(|i| desde + i as f64 * delta).collect()
}

/// Ángulo de [desde, hasta] que maximiza la concentración del perfil de filas.
pub fn mejor_angulo(xs: &[f32], ys: &[f32], desde: f64, hasta: f64, paso: f64) -> f64 {
    let desde = desde.max(-SKEW_MAXIMO);
    let hasta = hasta.min(SKEW_MAXIMO);
    let (mut mejor, mut mejor_puntaje) = (0.0f64, -1.0f64);
    let mut filas = rutinas::memoria::ceros_o_panico::<i32>(xs.len());
    let mut perfil: Vec<u32> = Vec::new();
    for angulo in arange(desde, hasta, paso) {
        let rad = angulo * (std::f64::consts::PI / 180.0);
        let (s, c) = (rad.sin() as f32, rad.cos() as f32);
        let mut minimo = i32::MAX;
        let mut maximo = i32::MIN;
        for ((f, &x), &y) in filas.iter_mut().zip(xs).zip(ys) {
            let v = area::redondear_f32(x * s + y * c) as i32; // |v| < 2^22: coordenadas de una imagen <= 900 px
            *f = v;
            minimo = minimo.min(v);
            maximo = maximo.max(v);
        }
        perfil.clear();
        perfil.resize((maximo - minimo + 1) as usize, 0);
        for &f in &filas {
            perfil[(f - minimo) as usize] += 1;
        }
        let puntaje = perfil.iter().map(|&v| v as u64 * v as u64).sum::<u64>() as f64;
        if puntaje > mejor_puntaje {
            mejor = angulo;
            mejor_puntaje = puntaje;
        }
    }
    mejor
}

/// (ángulo antihorario en [-45, 45], largo, corto) del lado largo de un minAreaRect, como `_lado_largo`.
fn lado_largo(pts: &[[f32; 2]; 4]) -> (f64, f64, f64) {
    let a = [pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]];
    let b = [pts[2][0] - pts[1][0], pts[2][1] - pts[1][1]];
    let na = a[0].hypot(a[1]);
    let nb = b[0].hypot(b[1]);
    let (v, largo, corto) = if na >= nb { (a, na, nb) } else { (b, nb, na) };
    let mut ang = (-(v[1] as f64)).atan2(v[0] as f64).to_degrees();
    ang = (ang + 90.0).rem_euclid(180.0) - 90.0;
    if ang > 45.0 {
        ang -= 90.0;
    } else if ang < -45.0 {
        ang += 90.0;
    }
    (ang, largo as f64, corto as f64)
}

/// `cv2.findContours(RETR_EXTERNAL)` a partir de la lista completa: sin bordes de hueco y sin contornos dentro de un hueco.
pub fn contornos_externos(bin: &[u8], alto: usize, ancho: usize) -> Vec<Vec<[i32; 2]>> {
    let todos = encontrar_contornos_con_hueco(bin, alto, ancho);
    let huecos: Vec<(&Vec<[i32; 2]>, [i32; 4])> = todos
        .iter()
        .filter(|(_, h)| *h)
        .map(|(c, _)| {
            let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
            for p in c {
                x0 = x0.min(p[0]);
                x1 = x1.max(p[0]);
                y0 = y0.min(p[1]);
                y1 = y1.max(p[1]);
            }
            (c, [x0, y0, x1, y1])
        })
        .collect();
    let dentro = |p: [i32; 2], poli: &Vec<[i32; 2]>| -> bool {
        let (px, py) = (p[0] as f64, p[1] as f64);
        let mut ent = false;
        let n = poli.len();
        for i in 0..n {
            let (a, b) = (poli[i], poli[(i + n - 1) % n]);
            let (ax, ay, bx, by) = (a[0] as f64, a[1] as f64, b[0] as f64, b[1] as f64);
            if (ay > py) != (by > py) && px < (bx - ax) * (py - ay) / (by - ay) + ax {
                ent = !ent;
            }
        }
        ent
    };
    todos
        .iter()
        .filter(|(c, h)| !*h && !c.is_empty())
        .filter(|(c, _)| {
            let p = c[0];
            !huecos.iter().any(|(poli, bb)| p[0] > bb[0] && p[0] < bb[2] && p[1] > bb[1] && p[1] < bb[3] && dentro(p, poli))
        })
        .map(|(c, _)| c.clone())
        .collect()
}

fn skew_por_barras(tinta: &Imagen) -> Option<f64> {
    let ancho = tinta.ancho;
    let kx = 15usize.max(ancho / 40);
    let barras = morf::cierre(tinta, kx, 1);
    let mut angulos: Vec<(f64, f64)> = Vec::new();
    for c in contornos_externos(&barras.datos, barras.alto, barras.ancho) {
        let pts: Vec<[f64; 2]> = c.iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
        let (ang, largo, corto) = lado_largo(&puntos_caja(&rect_area_minima(&pts)));
        if corto < 2.0 || largo < ancho as f64 * 0.08 || largo < 3.0 * corto {
            continue;
        }
        if ang.abs() > SKEW_MAXIMO + 3.0 {
            continue;
        }
        angulos.push((ang, largo));
    }
    if angulos.is_empty() {
        return None;
    }
    angulos.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut acum = Vec::with_capacity(angulos.len());
    let mut s = 0.0f64;
    for a in &angulos {
        s += a.1;
        acum.push(s);
    }
    let mitad = s / 2.0;
    let idx = acum.partition_point(|&v| v < mitad);
    Some(angulos[idx.min(angulos.len() - 1)].0)
}

/// Inclinación fina en grados; 0.0 sin evidencia suficiente.
pub fn estimar_skew(g_in: &Imagen) -> f64 {
    let g0 = if g_in.canales == 3 { gris::bgr_a_gris(g_in) } else { g_in.clone() };
    let g = area::reducir_lado(&g0, LADO_TRABAJO);
    if g.alto.min(g.ancho) < 32 {
        return 0.0;
    }
    let tinta = umbral::adaptativo_media_inv(&g, 31, 15);
    // el tope (cada píxel con tinta) reservado de una vez, falible (pánico con mensaje, que la página atrapa); sin
    // pasada extra y sin las copias de crecer a saltos. La imagen es de a lo sumo 900 de lado: 3.2 MB por vector.
    let n = tinta.alto * tinta.ancho;
    let (mut xs, mut ys): (Vec<f32>, Vec<f32>) = (rutinas::memoria::con_capacidad_o_panico(n), rutinas::memoria::con_capacidad_o_panico(n));
    for y in 0..tinta.alto {
        for x in 0..tinta.ancho {
            if tinta.datos[y * tinta.ancho + x] != 0 {
                xs.push(x as f32);
                ys.push(y as f32);
            }
        }
    }
    if xs.len() < MIN_PUNTOS {
        return 0.0;
    }
    if xs.len() > MAX_PUNTOS {
        let salto = xs.len() / MAX_PUNTOS + 1;
        let n = xs.len().div_ceil(salto);
        xs = rutinas::memoria::recoger_o_panico(n, xs.into_iter().step_by(salto));
        ys = rutinas::memoria::recoger_o_panico(n, ys.into_iter().step_by(salto));
    }
    let grueso = match skew_por_barras(&tinta) {
        Some(v) => v,
        None => {
            let a = mejor_angulo(&xs, &ys, -SKEW_MAXIMO, SKEW_MAXIMO, 2.0);
            mejor_angulo(&xs, &ys, a - 1.2, a + 1.2, 0.4)
        }
    };
    let grueso = grueso.clamp(-SKEW_MAXIMO, SKEW_MAXIMO);
    let fino = mejor_angulo(&xs, &ys, grueso - 0.8, grueso + 0.8, 0.1);
    if fino.abs() > SKEW_MAXIMO {
        return 0.0;
    }
    let valor: f64 = format!("{fino:.2}").parse().unwrap_or(0.0);
    if valor == 0.0 { 0.0 } else { valor }
}
