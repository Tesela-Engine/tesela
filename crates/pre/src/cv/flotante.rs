//! `cv2.resize(INTER_LINEAR)` sobre un plano f32 (ruta genérica de punto flotante de OpenCV).

type Coord = Vec<(usize, usize, f32)>;

fn coords(n_out: usize, n_in: usize, esc: f64, vertical: bool) -> Coord {
    (0..n_out)
        .map(|d| {
            let fx = ((d as f64 + 0.5) * esc - 0.5) as f32;
            let mut s = fx.floor() as isize;
            let mut f = fx - s as f32;
            if vertical {
                // la fracción vertical no se anula en el borde: solo se recortan los índices de fila
                let m = n_in as isize - 1;
                return (s.clamp(0, m) as usize, (s + 1).clamp(0, m) as usize, f);
            }
            if s < 0 {
                s = 0;
                f = 0.0;
            }
            if s >= n_in as isize - 1 {
                s = n_in as isize - 1;
                f = 0.0;
            }
            (s as usize, (s as usize + 1).min(n_in - 1), f)
        })
        .collect()
}

/// Remuestreo lineal de un plano f32 que entrega el resultado FILA A FILA (sin materializar la imagen grande).
pub struct Remuestreo<'a> {
    x: &'a [f32],
    w: usize,
    cx: Coord,
    cy: Coord,
}

impl<'a> Remuestreo<'a> {
    pub fn nuevo(x: &'a [f32], h: usize, w: usize, ho: usize, wo: usize) -> Self {
        Remuestreo { x, w, cx: coords(wo, w, w as f64 / wo as f64, false), cy: coords(ho, h, h as f64 / ho as f64, true) }
    }

    pub fn fila_horizontal(&self, y: usize, buf: &mut Vec<f32>) {
        buf.clear();
        let fila = &self.x[y * self.w..(y + 1) * self.w];
        for &(a, b, f) in &self.cx {
            buf.push(fila[a] * (1.0 - f) + fila[b] * f);
        }
    }

    /// `(fila_a, fila_b, fracción)` de cada fila del resultado.
    pub fn filas_verticales(&self) -> Vec<(usize, usize, f32)> {
        self.cy.clone()
    }

    /// Fila `dy` del resultado en `sal` (usa `t0`/`t1` como memoria de trabajo).
    pub fn fila(&self, dy: usize, t0: &mut Vec<f32>, t1: &mut Vec<f32>, sal: &mut Vec<f32>) {
        let (a, b, f) = self.cy[dy];
        self.fila_horizontal(a, t0);
        self.fila_horizontal(b, t1);
        sal.clear();
        sal.extend(t0.iter().zip(t1.iter()).map(|(&p, &q)| p * (1.0 - f) + q * f));
    }
}

/// Redimensiona un plano `h` x `w` a `ho` x `wo`.
pub fn redimensionar_lineal_f32(x: &[f32], h: usize, w: usize, ho: usize, wo: usize) -> Vec<f32> {
    let r = Remuestreo::nuevo(x, h, w, ho, wo);
    let (mut t0, mut t1, mut fila) = (Vec::with_capacity(wo), Vec::with_capacity(wo), Vec::with_capacity(wo));
    let mut sal = rutinas::memoria::con_capacidad_o_panico(ho * wo);
    for dy in 0..ho {
        r.fila(dy, &mut t0, &mut t1, &mut fila);
        sal.extend_from_slice(&fila);
    }
    sal
}
