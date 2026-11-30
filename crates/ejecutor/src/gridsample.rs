//! GridSample 2D bilinear en f32 con reparto por hilos (modo `bilinear`, relleno `zeros` o `border`).
use nucleo::{DType, ErrorMotor, Resultado, Tensor};
use ops_ref::Operacion;

pub struct GridSampleRapido {
    pub alinear: bool,
    pub borde: bool,
    pub hilos: usize,
}

impl Operacion for GridSampleRapido {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        let dt = e.first().and_then(|x| x.map(|x| x.dtype)).unwrap_or(DType::F32);
        Ok(vec![ir::InfoTensor::desconocido(dt)])
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let (Some(x), Some(grid)) = (e.first().copied().flatten(), e.get(1).copied().flatten()) else {
            return Err(ErrorMotor::Ejecucion("GridSample: faltan entradas".into()));
        };
        if x.rango() != 4 || grid.rango() != 4 || grid.forma()[3] != 2 || x.dtype() != DType::F32 || grid.dtype() != DType::F32 {
            return Err(ErrorMotor::Ejecucion("GridSample: se esperaba X f32 de rango 4 y rejilla f32 [N,Ho,Wo,2]".into()));
        }
        let (n, ch, h, w) = (x.forma()[0], x.forma()[1], x.forma()[2], x.forma()[3]);
        let (ho, wo) = (grid.forma()[1], grid.forma()[2]);
        if grid.forma()[0] != n {
            return Err(ErrorMotor::Ejecucion("GridSample: lotes distintos".into()));
        }
        let (xs, gs) = (x.f32s(), grid.f32s());
        let mut out = Tensor::sin_iniciar_f32(&[n, ch, ho, wo])?;
        // Sin salida no hay trabajo: las tareas reservan n·trozos·ch porciones aunque la salida tenga cero elementos.
        if out.len() == 0 {
            return Ok(vec![out]);
        }
        if h == 0 || w == 0 {
            return Err(ErrorMotor::Ejecucion("GridSample: X sin píxeles que muestrear".into()));
        }
        let ys = out.f32s_mut();
        let porcion = ho.div_ceil(self.hilos * 4).max(1);
        // tareas: un trozo de filas con TODOS los canales, para calcular las coordenadas una vez por píxel
        let ntrozos = ho.div_ceil(porcion);
        let mut tareas: Vec<(usize, usize, Vec<&mut [f32]>)> = Vec::with_capacity(n * ntrozos);
        for b in 0..n {
            for t in 0..ntrozos {
                tareas.push((b, t * porcion, Vec::with_capacity(ch)));
            }
        }
        for (plano, datos) in ys.chunks_mut((ho * wo).max(1)).enumerate().take(n * ch) {
            let b = plano / ch;
            for (t, trozo) in datos.chunks_mut(porcion * wo.max(1)).enumerate() {
                tareas[b * ntrozos + t].2.push(trozo);
            }
        }
        let (alinear, borde) = (self.alinear, self.borde);
        let trabajo = move |(b, y0, mut canales): (usize, usize, Vec<&mut [f32]>)| {
            let mut off = vec![0i32; wo];
            let (mut fxs, mut fys) = (vec![0f32; wo], vec![0f32; wo]);
            let (mut xs0, mut ys0) = (vec![0i32; wo], vec![0i32; wo]);
            let filas = canales.first().map_or(0, |c| c.len() / wo.max(1));
            for r in 0..filas {
                let g = &gs[((b * ho + y0 + r) * wo) * 2..][..wo * 2];
                for ox in 0..wo {
                    let (m, fx, fy, x0, y0) = coordenada(g[ox * 2], g[ox * 2 + 1], h, w, alinear, borde);
                    off[ox] = m;
                    fxs[ox] = fx;
                    fys[ox] = fy;
                    xs0[ox] = x0;
                    ys0[ox] = y0;
                }
                for (c, salida) in canales.iter_mut().enumerate() {
                    let plano = &xs[(b * ch + c) * h * w..][..h * w];
                    let fila = &mut salida[r * wo..][..wo];
                    for ox in 0..wo {
                        let (fx, fy) = (fxs[ox], fys[ox]);
                        fila[ox] = if off[ox] >= 0 {
                            let base = off[ox] as usize;
                            let (f0, f1) = (&plano[base..base + 2], &plano[base + w..base + w + 2]);
                            let r0 = (1.0 - fx) * f0[0] + fx * f0[1];
                            let r1 = (1.0 - fx) * f1[0] + fx * f1[1];
                            (1.0 - fy) * r0 + fy * r1
                        } else if off[ox] == -1 {
                            let (x0, y0) = (xs0[ox] as i64, ys0[ox] as i64);
                            let tomar = |i: i64, j: i64| -> f32 {
                                if i >= 0 && j >= 0 && (i as usize) < h && (j as usize) < w { plano[i as usize * w + j as usize] } else { 0.0 }
                            };
                            let r0 = (1.0 - fx) * tomar(y0, x0) + fx * tomar(y0, x0 + 1);
                            let r1 = (1.0 - fx) * tomar(y0 + 1, x0) + fx * tomar(y0 + 1, x0 + 1);
                            (1.0 - fy) * r0 + fy * r1
                        } else {
                            0.0
                        };
                    }
                }
            }
        };
        if self.hilos <= 1 {
            for t in tareas {
                trabajo(t);
            }
        } else {
            let n = self.hilos.min(tareas.len());
            let cola = std::sync::Mutex::new(tareas);
            rutinas::pool::en_paralelo(n, &|| {
                while let Some(t) = cola.lock().ok().and_then(|mut c| c.pop()) {
                    trabajo(t);
                }
            });
        }
        Ok(vec![out])
    }
}

/// Coordenadas de muestreo de un píxel: (modo, fx, fy, x0, y0). Modo: `>= 0` = interior (índice base de la
/// fila superior), -1 = borde (hay que comprobar cada toma), -2 = coordenada no finita (la muestra vale 0).
#[inline(always)]
fn coordenada(gx: f32, gy: f32, h: usize, w: usize, alinear: bool, borde: bool) -> (i32, f32, f32, i32, i32) {
    let (hf, wf) = (h as f32, w as f32);
    let (mut px, mut py) = if alinear { ((gx + 1.0) * 0.5 * (wf - 1.0), (gy + 1.0) * 0.5 * (hf - 1.0)) } else { (((gx + 1.0) * wf - 1.0) * 0.5, ((gy + 1.0) * hf - 1.0) * 0.5) };
    if borde {
        px = px.clamp(0.0, wf - 1.0);
        py = py.clamp(0.0, hf - 1.0);
    }
    if !(px.is_finite() && py.is_finite()) {
        return (-2, 0.0, 0.0, 0, 0);
    }
    // floor sin la llamada a libm de f32::floor (el binario no asume SSE4.1): truncar y corregir los negativos
    let (x0f, y0f) = (suelo(px), suelo(py));
    let (fx, fy) = (px - x0f, py - y0f);
    let (x0, y0) = (x0f as i64, y0f as i64);
    if x0 >= 0 && y0 >= 0 && ((x0 + 1) as usize) < w && ((y0 + 1) as usize) < h {
        ((y0 as usize * w + x0 as usize) as i32, fx, fy, x0 as i32, y0 as i32)
    } else {
        (-1, fx, fy, x0.clamp(-1 << 30, 1 << 30) as i32, y0.clamp(-1 << 30, 1 << 30) as i32)
    }
}

/// `floor` para |x| < 2^31 (las coordenadas ya son finitas); fuera de ese rango se cae en la rama de borde de todos modos.
#[inline(always)]
fn suelo(x: f32) -> f32 {
    let t = (x as i32) as f32;
    if x < t { t - 1.0 } else { t }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    /// Referencia escalar: la muestra bilineal original con `f32::floor`.
    fn referencia(plano: &[f32], h: usize, w: usize, gx: f32, gy: f32, alinear: bool, borde: bool) -> f32 {
        let (hf, wf) = (h as f32, w as f32);
        let (mut px, mut py) = if alinear { ((gx + 1.0) * 0.5 * (wf - 1.0), (gy + 1.0) * 0.5 * (hf - 1.0)) } else { (((gx + 1.0) * wf - 1.0) * 0.5, ((gy + 1.0) * hf - 1.0) * 0.5) };
        if borde {
            px = px.clamp(0.0, wf - 1.0);
            py = py.clamp(0.0, hf - 1.0);
        }
        if !(px.is_finite() && py.is_finite()) {
            return 0.0;
        }
        let (x0f, y0f) = (px.floor(), py.floor());
        let (fx, fy) = (px - x0f, py - y0f);
        let (x0, y0) = (x0f.clamp(-1e12, 1e12) as i64, y0f.clamp(-1e12, 1e12) as i64);
        let tomar = |i: i64, j: i64| -> f32 { if i >= 0 && j >= 0 && (i as usize) < h && (j as usize) < w { plano[i as usize * w + j as usize] } else { 0.0 } };
        let r0 = (1.0 - fx) * tomar(y0, x0) + fx * tomar(y0, x0 + 1);
        let r1 = (1.0 - fx) * tomar(y0 + 1, x0) + fx * tomar(y0 + 1, x0 + 1);
        (1.0 - fy) * r0 + fy * r1
    }

    #[test]
    fn coincide_bit_a_bit_con_la_referencia() {
        let (n, ch, h, w, ho, wo) = (2usize, 3usize, 17usize, 23usize, 9usize, 31usize);
        let mut s: u64 = 0x9E3779B97F4A7C15;
        let mut aleatorio = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f32 / (1u64 << 53) as f32
        };
        let x: Vec<f32> = (0..n * ch * h * w).map(|_| aleatorio() * 4.0 - 2.0).collect();
        let mut g: Vec<f32> = (0..n * ho * wo * 2).map(|_| aleatorio() * 3.4 - 1.7).collect();
        g[5] = f32::NAN;
        g[40] = f32::INFINITY;
        g[41] = -3.0e9;
        g[100] = 1.0e30;
        for hilos in [1usize, 3] {
            for (alinear, borde) in [(false, false), (true, false), (false, true), (true, true)] {
                let op = GridSampleRapido { alinear, borde, hilos };
                let tx = Tensor::desde_f32(&[n, ch, h, w], &x).unwrap();
                let tg = Tensor::desde_f32(&[n, ho, wo, 2], &g).unwrap();
                let sal = op.ejecutar(&[Some(&tx), Some(&tg)]).unwrap();
                let ys = sal[0].f32s();
                for b in 0..n {
                    for c in 0..ch {
                        let plano = &x[(b * ch + c) * h * w..][..h * w];
                        for p in 0..ho * wo {
                            let gg = &g[(b * ho * wo + p) * 2..][..2];
                            let esperado = referencia(plano, h, w, gg[0], gg[1], alinear, borde);
                            let obtenido = ys[((b * ch + c) * ho * wo) + p];
                            assert_eq!(esperado.to_bits(), obtenido.to_bits(), "b={b} c={c} p={p} alinear={alinear} borde={borde} hilos={hilos}");
                        }
                    }
                }
            }
        }
    }
}
