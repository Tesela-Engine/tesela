//! `cv2.minAreaRect` y `cv2.boxPoints`.
//!
//! `rect_area_minima` es un puerto de `rotatingCalipers` de OpenCV 4.x en f32 (mismo orden de visita y mismo `<=`
//! en los empates de área). `rect_area_minima_bruta` prueba cada arista del casco en f64: mismo rectángulo salvo
//! empates exactos de área; queda para los casos degenerados (casco de 1-2 puntos) y como contraste.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub cx: f32,
    pub cy: f32,
    /// Lado a lo largo de la dirección `angulo`.
    pub ancho: f32,
    pub alto: f32,
    /// Grados.
    pub angulo: f32,
}

impl Rect {
    pub fn lado_menor(&self) -> f32 {
        self.ancho.min(self.alto)
    }
}

fn casco(pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut p: Vec<[f64; 2]> = pts.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup();
    if p.len() <= 2 {
        return p;
    }
    let cruz = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut h: Vec<[f64; 2]> = Vec::with_capacity(2 * p.len());
    for &q in &p {
        while h.len() >= 2 && cruz(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
            h.pop();
        }
        h.push(q);
    }
    let base = h.len() + 1;
    for &q in p.iter().rev().skip(1) {
        while h.len() >= base && cruz(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
            h.pop();
        }
        h.push(q);
    }
    h.pop();
    h
}

/// Rectángulo de área mínima de un conjunto de puntos (`>= 1`); degenerado si hay menos de 3 en el casco.
pub fn rect_area_minima_bruta(puntos: &[[f64; 2]]) -> Rect {
    let h = casco(puntos);
    match h.len() {
        0 => return Rect { cx: 0.0, cy: 0.0, ancho: 0.0, alto: 0.0, angulo: 0.0 },
        1 => return Rect { cx: h[0][0] as f32, cy: h[0][1] as f32, ancho: 0.0, alto: 0.0, angulo: 0.0 },
        2 => {
            let (dx, dy) = (h[1][0] - h[0][0], h[1][1] - h[0][1]);
            return Rect {
                cx: ((h[0][0] + h[1][0]) / 2.0) as f32,
                cy: ((h[0][1] + h[1][1]) / 2.0) as f32,
                ancho: dx.hypot(dy) as f32,
                alto: 0.0,
                angulo: dy.atan2(dx).to_degrees() as f32,
            }
        }
        _ => {}
    }
    let n = h.len();
    let mut mejor = (f64::MAX, 0usize, [0f64; 4]);
    for i in 0..n {
        let (a, b) = (h[i], h[(i + 1) % n]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l = dx.hypot(dy);
        let (ux, uy) = (dx / l, dy / l);
        let (mut u0, mut u1, mut v0, mut v1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for q in &h {
            let u = (q[0] - a[0]) * ux + (q[1] - a[1]) * uy;
            let v = -(q[0] - a[0]) * uy + (q[1] - a[1]) * ux;
            u0 = u0.min(u);
            u1 = u1.max(u);
            v0 = v0.min(v);
            v1 = v1.max(v);
        }
        let area = (u1 - u0) * (v1 - v0);
        if area < mejor.0 {
            mejor = (area, i, [u0, u1, v0, v1]);
        }
    }
    let (_, i, [u0, u1, v0, v1]) = mejor;
    let (a, b) = (h[i], h[(i + 1) % n]);
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l = dx.hypot(dy);
    let (ux, uy) = (dx / l, dy / l);
    let (um, vm) = ((u0 + u1) / 2.0, (v0 + v1) / 2.0);
    Rect {
        cx: (a[0] + um * ux - vm * uy) as f32,
        cy: (a[1] + um * uy + vm * ux) as f32,
        ancho: (u1 - u0) as f32,
        alto: (v1 - v0) as f32,
        angulo: dy.atan2(dx).to_degrees() as f32,
    }
}

/// `cv2.boxPoints` en f32, igual que OpenCV (`b = cos*0.5`, `a = sin*0.5`).
pub fn puntos_caja(r: &Rect) -> [[f32; 2]; 4] {
    let ang = r.angulo * (std::f32::consts::PI / 180.0);
    let b = ang.cos() * 0.5;
    let a = ang.sin() * 0.5;
    let p0 = [r.cx - a * r.alto - b * r.ancho, r.cy + b * r.alto - a * r.ancho];
    let p1 = [r.cx + a * r.alto - b * r.ancho, r.cy - b * r.alto - a * r.ancho];
    let p2 = [2.0 * r.cx - p0[0], 2.0 * r.cy - p0[1]];
    let p3 = [2.0 * r.cx - p1[0], 2.0 * r.cy - p1[1]];
    [p0, p1, p2, p3]
}

/// Casco convexo en el orden de OpenCV (empieza en el punto de menor x, antihorario en y hacia arriba; sin colineales).
fn casco_f32(pts: &[[f64; 2]]) -> Vec<[f32; 2]> {
    let h: Vec<[f32; 2]> = casco(pts).into_iter().map(|p| [p[0] as f32, p[1] as f32]).collect();

    h
}

/// Puerto de `rotatingCalipers` (modo CALIPERS_MINAREARECT) de OpenCV 4.x, en f32 como el original: devuelve
/// `(esquina, vector_ancho, vector_alto)`.
fn calibres_rotatorios(p: &[[f32; 2]]) -> ([f32; 2], [f32; 2], [f32; 2]) {
    let n = p.len();
    let mut minarea = f32::MAX;
    let mut vect = vec![[0f32; 2]; n];
    let mut inv = vec![0f32; n];
    let (mut left, mut bottom, mut right, mut top) = (0usize, 0usize, 0usize, 0usize);
    let mut pt0 = p[0];
    let (mut left_x, mut right_x, mut top_y, mut bottom_y) = (pt0[0], pt0[0], pt0[1], pt0[1]);
    for i in 0..n {
        if pt0[0] < left_x {
            left_x = pt0[0];
            left = i;
        }
        if pt0[0] > right_x {
            right_x = pt0[0];
            right = i;
        }
        if pt0[1] > top_y {
            top_y = pt0[1];
            top = i;
        }
        if pt0[1] < bottom_y {
            bottom_y = pt0[1];
            bottom = i;
        }
        let pt = p[(i + 1) % n];
        let dx = (pt[0] - pt0[0]) as f64;
        let dy = (pt[1] - pt0[1]) as f64;
        vect[i] = [dx as f32, dy as f32];
        inv[i] = (1.0 / (dx * dx + dy * dy).sqrt()) as f32;
        pt0 = pt;
    }
    let (mut ax, mut ay) = (vect[n - 1][0] as f64, vect[n - 1][1] as f64);
    let mut orientacion = 0f32;
    for v in vect.iter() {
        let (bx, by) = (v[0] as f64, v[1] as f64);
        let convexidad = ax * by - ay * bx;
        if convexidad != 0.0 {
            orientacion = if convexidad > 0.0 { 1.0 } else { -1.0 };
            break;
        }
        ax = bx;
        ay = by;
    }
    let mut base_a = orientacion;
    let mut base_b = 0f32;
    let mut seq = [bottom, right, top, left];
    // (indice del punto izquierdo, base_a, ancho, base_b, alto, indice del punto inferior)
    let mut mejor = (0usize, 0f32, 0f32, 0f32, 0f32, 0usize);
    for _ in 0..n {
        let rot = [
            vect[seq[0]],
            [vect[seq[1]][1], -vect[seq[1]][0]],
            [-vect[seq[2]][0], -vect[seq[2]][1]],
            [-vect[seq[3]][1], vect[seq[3]][0]],
        ];
        let mut principal = 0usize;
        let mut maxcos = (rot[0][0] * base_a + rot[0][1] * base_b) * inv[seq[0]];
        for i in 1..4 {
            let c = (rot[i][0] * base_a + rot[i][1] * base_b) * inv[seq[i]];
            if c > maxcos {
                principal = i;
                maxcos = c;
            }
        }
        let pi = seq[principal];
        let lx = vect[pi][0] * inv[pi];
        let ly = vect[pi][1] * inv[pi];
        match principal {
            0 => {
                base_a = lx;
                base_b = ly;
            }
            1 => {
                base_a = ly;
                base_b = -lx;
            }
            2 => {
                base_a = -lx;
                base_b = -ly;
            }
            _ => {
                base_a = -ly;
                base_b = lx;
            }
        }
        seq[principal] += 1;
        if seq[principal] == n {
            seq[principal] = 0;
        }
        let dx = p[seq[1]][0] - p[seq[3]][0];
        let dy = p[seq[1]][1] - p[seq[3]][1];
        let ancho = dx * base_a + dy * base_b;
        let dx2 = p[seq[2]][0] - p[seq[0]][0];
        let dy2 = p[seq[2]][1] - p[seq[0]][1];
        let alto = -dx2 * base_b + dy2 * base_a;
        let area = ancho * alto;
        if area <= minarea {
            minarea = area;
            mejor = (seq[3], base_a, ancho, base_b, alto, seq[0]);
        }
    }
    let (i_izq, a1, ancho, b1, alto, i_inf) = mejor;
    let (a2, b2) = (-b1, a1);
    let c1 = a1 * p[i_izq][0] + p[i_izq][1] * b1;
    let c2 = a2 * p[i_inf][0] + p[i_inf][1] * b2;
    let idet = 1.0f32 / (a1 * b2 - a2 * b1);
    let px = (c1 * b2 - c2 * b1) * idet;
    let py = (a1 * c2 - a2 * c1) * idet;
    ([px, py], [a1 * ancho, b1 * ancho], [a2 * alto, b2 * alto])
}

/// `cv2.minAreaRect` (puerto de OpenCV 4.11).
pub fn rect_area_minima(puntos: &[[f64; 2]]) -> Rect {
    let h = casco_f32(puntos);
    if h.len() <= 2 {
        return rect_area_minima_bruta(puntos);
    }
    let (o, v1, v2) = calibres_rotatorios(&h);
    let cx = o[0] + (v1[0] + v2[0]) * 0.5;
    let cy = o[1] + (v1[1] + v2[1]) * 0.5;
    let ancho = ((v1[0] as f64) * (v1[0] as f64) + (v1[1] as f64) * (v1[1] as f64)).sqrt() as f32;
    let alto = ((v2[0] as f64) * (v2[0] as f64) + (v2[1] as f64) * (v2[1] as f64)).sqrt() as f32;
    let rad = (v1[1] as f64).atan2(v1[0] as f64) as f32;
    Rect { cx, cy, ancho, alto, angulo: (rad as f64 * 180.0 / std::f64::consts::PI) as f32 }
}
