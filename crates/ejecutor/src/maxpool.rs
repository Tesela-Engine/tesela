//! MaxPool 2D f32 rápido: lee NCHW o NCHWc16 (el mismo recorrido, con vectores de 1 o de 16 canales por píxel) y reparte
//! filas de salida entre hilos. Cubre dilatación 1, `ceil_mode` apagado y relleno estático (`pads` o `auto_pad` que no
//! dependa del tamaño); lo demás va a la referencia.
use nucleo::{DType, Layout, Resultado, Tensor};
use ops_ref::Operacion;

pub struct MaxPoolRapida {
    pub kernel: [usize; 2],
    pub paso: [usize; 2],
    /// arriba, izquierda, abajo, derecha
    pub pads: [usize; 4],
    pub hilos: usize,
    pub fb: Box<dyn Operacion>,
}

/// (núcleo, paso, relleno) si el nodo cabe en el camino rápido: 2D, dilatación 1, sin `ceil_mode`, una sola salida y relleno
/// estático menor que el núcleo. El compilador de diseños usa la misma condición para dejar pasar tensores NCHWc16.
pub fn parametros(n: &ir::Nodo) -> Option<([usize; 2], [usize; 2], [usize; 4])> {
    let ir::Op::MaxPool(a) = &n.op else { return None };
    if n.salidas.len() != 1 || a.kernel.len() != 2 || a.ceil_mode || a.dilaciones.as_ref().is_some_and(|v| v.iter().any(|&x| x != 1)) {
        return None;
    }
    let paso = match a.strides.as_deref() {
        None => [1, 1],
        Some([p, q]) => [*p, *q],
        _ => return None,
    };
    let k = [a.kernel[0], a.kernel[1]];
    let pads = match a.auto_pad {
        ir::AutoPad::NoUsado => match a.pads.as_deref() {
            None => [0; 4],
            Some([x, y, z, w]) => [*x, *y, *z, *w],
            _ => return None,
        },
        ap => ap.pads_estaticos(k, paso, [1, 1])?,
    };
    // Fuera de 31 bits, `h + pads` puede desbordar: la referencia da el error.
    let rango = k.iter().chain(&paso).chain(&pads).all(|&v| v <= i32::MAX as usize);
    (rango && k.iter().chain(&paso).all(|&v| v > 0) && pads[0] < k[0] && pads[2] < k[0] && pads[1] < k[1] && pads[3] < k[1]).then_some((k, paso, pads))
}

/// Una fila de salida: máximo de las ventanas, sin contar el relleno.
#[allow(clippy::too_many_arguments)]
fn fila_pool(plano: &[f32], salida: &mut [f32], y: usize, h: usize, w: usize, l: usize, k: [usize; 2], s: [usize; 2], p: [usize; 4]) {
    let ow = salida.len() / l;
    salida.fill(f32::NEG_INFINITY);
    // Solo las filas y columnas del núcleo que tocan X: con `auto_pad` SAME un núcleo de 2^31 cabe en cualquier entrada
    // a fuerza de relleno, y recorrerlo entero no terminaba. Lo que se salta ya caía en los `continue`.
    let (y0, y1) = ((p[0]).saturating_sub(y * s[0]), (p[0] + h).saturating_sub(y * s[0]).min(k[0]));
    let (x0, x1) = (p[1].saturating_sub((ow - 1) * s[1]), (w + p[1]).min(k[1]));
    for ky in y0..y1 {
        let iy = y * s[0] + ky;
        if iy < p[0] || iy - p[0] >= h {
            continue;
        }
        let fila = &plano[(iy - p[0]) * w * l..][..w * l];
        for kx in x0..x1 {
            if w - 1 + p[1] < kx {
                continue;
            }
            let xlo = if kx >= p[1] { 0 } else { (p[1] - kx).div_ceil(s[1]) };
            let xhi = ((w - 1 + p[1] - kx) / s[1]).min(ow - 1);
            if xlo > xhi {
                continue;
            }
            if s[1] == 1 {
                let n = (xhi - xlo + 1) * l;
                let src = &fila[(xlo + kx - p[1]) * l..][..n];
                for (o, &v) in salida[xlo * l..][..n].iter_mut().zip(src) {
                    *o = if v > *o { v } else { *o };
                }
            } else {
                for x in xlo..=xhi {
                    let src = &fila[(x * s[1] + kx - p[1]) * l..][..l];
                    for (o, &v) in salida[x * l..][..l].iter_mut().zip(src) {
                        *o = if v > *o { v } else { *o };
                    }
                }
            }
        }
    }
}

/// Ventana grande con paso 1 (SPP de YOLO: 5, 9 y 13): primero el máximo horizontal de cada fila de entrada y luego el
/// vertical sobre esas filas, k0 + k1 comparaciones por elemento en vez de k0 * k1. El máximo no depende del orden, así
/// que el resultado es idéntico al del recorrido directo.
#[allow(clippy::too_many_arguments)]
fn trozo_separable(plano: &[f32], trozo: &mut [f32], y0: usize, h: usize, w: usize, l: usize, k: [usize; 2], p: [usize; 4]) {
    let fila_s = (w + p[1] + p[3] - k[1] + 1) * l;
    let nfilas = trozo.len() / fila_s;
    // filas de entrada que alcanzan las filas de salida y0..y0+nfilas
    let lo = y0.saturating_sub(p[0]);
    let hi = (y0 + nfilas - 1 + k[0] - 1).saturating_sub(p[0]).min(h - 1);
    let ow = fila_s / l;
    let mut hor = vec![f32::NEG_INFINITY; (hi - lo + 1) * fila_s];
    for (r, dst) in hor.chunks_mut(fila_s).enumerate() {
        let fila = &plano[(lo + r) * w * l..][..w * l];
        for kx in p[1].saturating_sub(ow - 1)..(w + p[1]).min(k[1]) {
            if w - 1 + p[1] < kx {
                continue;
            }
            let xlo = p[1].saturating_sub(kx);
            let xhi = (w - 1 + p[1] - kx).min(ow - 1);
            if xlo > xhi {
                continue;
            }
            let n = (xhi - xlo + 1) * l;
            let src = &fila[(xlo + kx - p[1]) * l..][..n];
            for (o, &v) in dst[xlo * l..][..n].iter_mut().zip(src) {
                *o = if v > *o { v } else { *o };
            }
        }
    }
    for (i, salida) in trozo.chunks_mut(fila_s).enumerate() {
        let y = y0 + i;
        salida.fill(f32::NEG_INFINITY);
        for ky in p[0].saturating_sub(y)..(p[0] + h).saturating_sub(y).min(k[0]) {
            let iy = y + ky;
            if iy < p[0] || iy - p[0] >= h {
                continue;
            }
            let src = &hor[(iy - p[0] - lo) * fila_s..][..fila_s];
            for (o, &v) in salida.iter_mut().zip(src) {
                *o = if v > *o { v } else { *o };
            }
        }
    }
}

impl Operacion for MaxPoolRapida {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let Some(x) = e.first().copied().flatten() else { return self.fb.ejecutar(e) };
        let c16 = x.rango() == 5 && x.layout() == Layout::Nchwc16;
        if x.dtype() != DType::F32 || (x.rango() != 4 && !c16) || x.len() == 0 {
            return self.fb.ejecutar(e);
        }
        let f = x.forma();
        let (planos, h, w, l) = (f[0] * f[1], f[2], f[3], if c16 { 16 } else { 1 });
        let (k, s, p) = (self.kernel, self.paso, self.pads);
        let (th, tw) = (h + p[0] + p[2], w + p[1] + p[3]);
        if th < k[0] || tw < k[1] || p[0] >= k[0] || p[2] >= k[0] || p[1] >= k[1] || p[3] >= k[1] || k.contains(&0) || s.contains(&0) {
            return self.fb.ejecutar(e);
        }
        let (oh, ow) = ((th - k[0]) / s[0] + 1, (tw - k[1]) / s[1] + 1);
        // el trabajo lo pone el núcleo (un atributo), no los datos, y aquí no hay puntos de control del plazo: con
        // relleno K-1 cada salida recorre la entrada entera. Si hay plazo, lo que pasa de ~1.7·10^10 comparaciones va por
        // la referencia, que lo mira por fila; sin plazo sigue aquí. Una cuenta por llamada.
        let costo = (planos * l).saturating_mul(oh).saturating_mul(ow).saturating_mul(k[0].min(h)).saturating_mul(k[1].min(w));
        // en vez de mandarlo a la referencia (que no entiende NCHWc16), las tareas van en grupos de
        // `plazo::BLOQUE` comparaciones con un punto de control entre grupo y grupo.
        let vigilar = crate::plazo::partir(costo as u64);
        let mut out = if c16 {
            Tensor::sin_iniciar_f32(&[f[0], f[1], oh, ow, 16])?.con_layout(Layout::Nchwc16)
        } else {
            Tensor::sin_iniciar_f32(&[f[0], f[1], oh, ow])?
        };
        let xs = x.f32s();
        let (tam_e, tam_s) = (h * w * l, oh * ow * l);
        // filas por tarea: unos 16 K elementos de salida
        let filas = (16384 / (ow * l).max(1)).clamp(1, oh);
        let mut tareas: Vec<(usize, usize, &mut [f32])> = Vec::new();
        for (pl, plano_s) in out.f32s_mut().chunks_mut(tam_s).enumerate().take(planos) {
            for (j, trozo) in plano_s.chunks_mut(filas * ow * l).enumerate() {
                tareas.push((pl, j * filas, trozo));
            }
        }
        let separable = s == [1, 1] && k[0] * k[1] >= 25;
        let trabajo = |pl: usize, y0: usize, trozo: &mut [f32]| {
            let plano = &xs[pl * tam_e..][..tam_e];
            if separable {
                return trozo_separable(plano, trozo, y0, h, w, l, k, p);
            }
            for (i, fila) in trozo.chunks_mut(ow * l).enumerate() {
                fila_pool(plano, fila, y0 + i, h, w, l, k, s, p);
            }
        };
        let correr = |mut tareas: Vec<(usize, usize, &mut [f32])>| {
            if self.hilos <= 1 || tareas.len() <= 1 || planos * tam_s < (1 << 16) {
                for (pl, y0, t) in tareas {
                    trabajo(pl, y0, t);
                }
            } else {
                let np = self.hilos.min(tareas.len());
                tareas.reverse();
                let cola = std::sync::Mutex::new(tareas);
                rutinas::pool::en_paralelo(np, &|| {
                    while let Some((pl, y0, t)) = cola.lock().ok().and_then(|mut c| c.pop()) {
                        trabajo(pl, y0, t);
                    }
                });
            }
        };
        if vigilar {
            let n = tareas.len().max(1) as u64;
            crate::plazo::por_grupos(tareas, (costo as u64).div_ceil(n), correr)?;
        } else {
            correr(tareas);
        }
        Ok(vec![out])
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use ir::{AtribPool, AutoPad};

    fn datos(n: usize) -> Vec<f32> {
        let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f32 / (1u64 << 53) as f32) * 4.0 - 2.0
            })
            .collect()
    }

    #[test]
    fn coincide_con_la_referencia_en_nchw_y_nchwc16() {
        for &(k, s, p, auto, h, w) in &[
            ([2usize, 2], [1usize, 1], [0usize; 4], AutoPad::MismoSuperior, 9usize, 13usize),
            ([2, 2], [1, 1], [0; 4], AutoPad::MismoSuperior, 1, 1),
            ([3, 3], [2, 2], [1, 1, 1, 1], AutoPad::NoUsado, 11, 8),
            ([2, 3], [2, 1], [0, 1, 0, 1], AutoPad::NoUsado, 10, 7),
            ([3, 3], [1, 1], [1, 1, 1, 1], AutoPad::NoUsado, 6, 40),
            ([2, 2], [1, 1], [0; 4], AutoPad::MismoSuperior, 130, 130),
            ([5, 5], [1, 1], [2, 2, 2, 2], AutoPad::NoUsado, 13, 13),
            ([9, 9], [1, 1], [4, 4, 4, 4], AutoPad::NoUsado, 13, 13),
            ([13, 13], [1, 1], [6, 6, 6, 6], AutoPad::NoUsado, 13, 13),
            ([13, 13], [1, 1], [6, 6, 6, 6], AutoPad::NoUsado, 5, 7),
            ([5, 7], [1, 1], [1, 3, 4, 2], AutoPad::NoUsado, 40, 33),
            ([5, 5], [1, 1], [0; 4], AutoPad::NoUsado, 130, 130),
        ] {
            let c = 32usize;
            let xd = datos(2 * c * h * w);
            let x = Tensor::desde_f32(&[2, c, h, w], &xd).unwrap();
            let at = AtribPool { auto_pad: auto, ceil_mode: false, count_include_pad: false, dilaciones: None, kernel: k.to_vec(), pads: (auto == AutoPad::NoUsado).then(|| p.to_vec()), strides: Some(s.to_vec()) };
            let nodo = ir::Nodo { nombre: "t".into(), dominio: String::new(), opset: 13, op: ir::Op::MaxPool(at.clone()), entradas: vec![], salidas: vec![] };
            let esperado = ops_ref::Registro::referencia().crear(&nodo).unwrap().ejecutar(&[Some(&x)]).unwrap().remove(0);
            let pads = at.auto_pad.pads_estaticos(k, s, [1, 1]).unwrap_or(p);
            for hilos in [1usize, 4] {
                let fb = ops_ref::Registro::referencia().crear(&nodo).unwrap();
                let op = MaxPoolRapida { kernel: k, paso: s, pads, hilos, fb };
                let y = op.ejecutar(&[Some(&x)]).unwrap().remove(0);
                assert_eq!(y.forma(), esperado.forma());
                assert_eq!(y.f32s(), esperado.f32s(), "NCHW k={k:?} s={s:?} {h}x{w}");
                // NCHWc16: [n, c/16, h, w, 16]
                let mut x16 = vec![0f32; xd.len()];
                for b in 0..2 {
                    for cc in 0..c {
                        for i in 0..h * w {
                            x16[((b * (c / 16) + cc / 16) * h * w + i) * 16 + cc % 16] = xd[(b * c + cc) * h * w + i];
                        }
                    }
                }
                let t16 = Tensor::desde_f32(&[2, c / 16, h, w, 16], &x16).unwrap().con_layout(Layout::Nchwc16);
                let y16 = op.ejecutar(&[Some(&t16)]).unwrap().remove(0);
                let (oh, ow) = (esperado.forma()[2], esperado.forma()[3]);
                assert_eq!(y16.forma(), &[2, c / 16, oh, ow, 16]);
                for b in 0..2 {
                    for cc in 0..c {
                        for i in 0..oh * ow {
                            assert_eq!(y16.f32s()[((b * (c / 16) + cc / 16) * oh * ow + i) * 16 + cc % 16], esperado.f32s()[(b * c + cc) * oh * ow + i]);
                        }
                    }
                }
            }
        }
    }
}
