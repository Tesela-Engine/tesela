//! GridSample (2D: nearest, bilinear/linear, bicubic/cubic) y NonMaxSuppression.

use nucleo::{DType, Resultado, Tensor};

use crate::general::{Ctx, Inf, Sd, enteros_de, reg};
use crate::registro::Registro;
use crate::util::*;
use ir::Nodo;

pub(crate) fn registrar(r: &mut Registro) {
    reg!(r, "GridSample", 16, grid_sample, Inf::Desc(&[Sd::Ent0]));
    reg!(r, "NonMaxSuppression", 10, nms, Inf::Desc(&[Sd::Entero]));
}

fn reflejar(x: f64, x_min: f64, x_max: f64) -> f64 {
    let rng = x_max - x_min;
    if rng == 0.0 {
        return x_min;
    }
    if x < x_min {
        let dx = x_min - x;
        let n = (dx / rng).trunc();
        let r = dx - n * rng;
        if n as i64 % 2 == 0 { x_min + r } else { x_max - r }
    } else if x > x_max {
        let dx = x - x_max;
        let n = (dx / rng).trunc();
        let r = dx - n * rng;
        if n as i64 % 2 == 0 { x_max - r } else { x_min + r }
    } else {
        x
    }
}

fn coef_cubicos(x: f64) -> [f64; 4] {
    let a = -0.75;
    let x = x.abs();
    [
        ((a * (x + 1.0) - 5.0 * a) * (x + 1.0) + 8.0 * a) * (x + 1.0) - 4.0 * a,
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0,
        ((a + 2.0) * (1.0 - x) - (a + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0,
        ((a * (2.0 - x) - 5.0 * a) * (2.0 - x) + 8.0 * a) * (2.0 - x) - 4.0 * a,
    ]
}

fn grid_sample(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let (x, grid) = (entrada(e, 0, "GridSample")?, entrada(e, 1, "GridSample")?);
    if x.rango() != 4 || grid.rango() != 4 || grid.forma()[3] != 2 {
        return Err(ejec("GridSample: solo 2D (X de rango 4 y rejilla [N,Ho,Wo,2])"));
    }
    let modo = match c.g.cadena("mode").unwrap_or("bilinear") {
        "bilinear" | "linear" => 1,
        "nearest" => 0,
        "bicubic" | "cubic" => 2,
        o => return Err(ejec(format!("GridSample: modo '{o}' sin soporte"))),
    };
    let pad = c.g.cadena("padding_mode").unwrap_or("zeros").to_string();
    let alinear = c.g.entero("align_corners").unwrap_or(0) != 0;
    let (n, ch, h, w) = (x.forma()[0], x.forma()[1], x.forma()[2], x.forma()[3]);
    let (ho, wo) = (grid.forma()[1], grid.forma()[2]);
    if grid.forma()[0] != n {
        return Err(ejec(format!("GridSample: X {:?} y rejilla {:?} con lotes distintos", x.forma(), grid.forma())));
    }
    if (h == 0 || w == 0) && n * ch * ho * wo > 0 {
        return Err(ejec("GridSample: X sin píxeles que muestrear"));
    }
    let xs = x.exigir_f32()?;
    let gs = grid.exigir_f32()?;
    let dims = [h, w];
    let desnormalizar = |v: f64, len: usize| -> f64 {
        if alinear { (v + 1.0) / 2.0 * (len as f64 - 1.0) } else { ((v + 1.0) * len as f64 - 1.0) / 2.0 }
    };
    let limites = |len: usize| -> (f64, f64) { if alinear { (0.0, len as f64 - 1.0) } else { (-0.5, len as f64 - 0.5) } };
    // valor del píxel (i, j) del plano `base` con el relleno elegido
    let pixel = |base: usize, i: i64, j: i64| -> f64 {
        let ajustar = |p: i64, len: usize| -> Option<usize> {
            let l = len as i64;
            match pad.as_str() {
                "zeros" => (p >= 0 && p < l).then_some(p as usize),
                "border" => Some(p.clamp(0, l - 1) as usize),
                _ => {
                    let (a, b) = limites(len);
                    Some((reflejar(p as f64, a, b) as i64).clamp(0, l - 1) as usize)
                }
            }
        };
        match (ajustar(i, h), ajustar(j, w)) {
            (Some(a), Some(b)) => xs[base + a * w + b] as f64,
            _ => 0.0,
        }
    };
    // Coordenada a entero acotada: fuera de ±1e15 todo cae en el relleno igual, y los vecinos `i0 ± k` no desbordan
    // (`as i64` satura a i64::MAX con ±Inf o > 9.2e18). NaN sigue dando 0, como antes.
    let entero = |v: f64| v.clamp(-1e15, 1e15) as i64;
    // ho y wo salen de la rejilla y ch de la imagen
    nucleo::comprobar_forma(&[n, ch, ho, wo])?;
    let mut y = vec![0.0f32; n * ch * ho * wo];
    // con plazo, un punto de control cada 2^20 salidas (la bicúbica sobre el tope por tensor tardaba ~3 min)
    let vigilar = y.len() > 1 << 22 && nucleo::presupuesto::vigilado();
    let mut hechas = 0usize;
    for b in 0..n {
        for cc in 0..ch {
            let base = (b * ch + cc) * h * w;
            for oy in 0..ho {
                for ox in 0..wo {
                    if vigilar {
                        hechas += 1;
                        if hechas == 1 << 20 {
                            hechas = 0;
                            nucleo::presupuesto::comprobar()?;
                        }
                    }
                    let g = ((b * ho + oy) * wo + ox) * 2;
                    let nx = [gs[g + 1] as f64, gs[g] as f64];
                    let mut p = [desnormalizar(nx[0], dims[0]), desnormalizar(nx[1], dims[1])];
                    for d in 0..2 {
                        if modo == 0 {
                            p[d] = p[d].round_ties_even();
                        }
                        let (a, bb) = limites(dims[d]);
                        if p[d] < a || p[d] > bb {
                            if pad == "border" {
                                p[d] = p[d].clamp(0.0, dims[d] as f64 - 1.0);
                            } else if pad == "reflection" {
                                p[d] = reflejar(p[d], a, bb);
                            }
                        }
                    }
                    let v = match modo {
                        0 => pixel(base, entero(p[0]), entero(p[1])),
                        1 => {
                            let (i0, j0) = (p[0].floor(), p[1].floor());
                            let (fy, fx) = (p[0] - i0, p[1] - j0);
                            let (i0, j0) = (entero(i0), entero(j0));
                            let r0 = (1.0 - fx) * pixel(base, i0, j0) + fx * pixel(base, i0, j0 + 1);
                            let r1 = (1.0 - fx) * pixel(base, i0 + 1, j0) + fx * pixel(base, i0 + 1, j0 + 1);
                            (1.0 - fy) * r0 + fy * r1
                        }
                        _ => {
                            let (i0, j0) = (p[0].floor(), p[1].floor());
                            let (fy, fx) = (p[0] - i0, p[1] - j0);
                            let (i0, j0) = (entero(i0), entero(j0));
                            let (cx, cy) = (coef_cubicos(fx), coef_cubicos(fy));
                            let mut fila = [0.0f64; 4];
                            for (k, f) in fila.iter_mut().enumerate() {
                                let i = i0 - 1 + k as i64;
                                *f = (0..4).map(|q| cx[q] * pixel(base, i, j0 - 1 + q as i64)).sum();
                            }
                            (0..4).map(|k| cy[k] * fila[k]).sum()
                        }
                    };
                    y[((b * ch + cc) * ho + oy) * wo + ox] = v as f32;
                }
            }
        }
    }
    Ok(vec![Tensor::desde_f32(&[n, ch, ho, wo], &y)?])
}

fn nms(c: &Ctx, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
    let (cajas, puntajes) = (entrada(e, 0, "NonMaxSuppression")?, entrada(e, 1, "NonMaxSuppression")?);
    if cajas.dtype() != DType::F32 || cajas.rango() != 3 || puntajes.rango() != 3 {
        return Err(ejec("NonMaxSuppression: formas inválidas"));
    }
    let max_por_clase = match entrada_opt(e, 2) { Some(t) => escalar_de(&enteros_de(t)?)?, None => 0 };
    let umbral_iou = match entrada_opt(e, 3) { Some(t) => escalar_de(t.exigir_f32()?)? as f64, None => 0.0 };
    let umbral_p = entrada_opt(e, 4).map(|t| t.exigir_f32().and_then(escalar_de).map(|v| v as f64)).transpose()?;
    let centro = c.g.entero("center_point_box").unwrap_or(0) != 0;
    let (nb, ns) = (cajas.forma()[0], cajas.forma()[1]);
    let nc = puntajes.forma()[1];
    if puntajes.forma()[0] != nb || puntajes.forma()[2] != ns || cajas.forma()[2] != 4 {
        return Err(ejec("NonMaxSuppression: formas incompatibles"));
    }
    let (cs, ps) = (cajas.exigir_f32()?, puntajes.exigir_f32()?);
    // esquinas normalizadas (y1, x1, y2, x2)
    let caja = |b: usize, i: usize| -> [f64; 4] {
        let v = &cs[(b * ns + i) * 4..(b * ns + i) * 4 + 4];
        let v = [v[0] as f64, v[1] as f64, v[2] as f64, v[3] as f64];
        if centro {
            let (xc, yc, w, h) = (v[0], v[1], v[2], v[3]);
            [yc - h / 2.0, xc - w / 2.0, yc + h / 2.0, xc + w / 2.0]
        } else {
            [v[0].min(v[2]), v[1].min(v[3]), v[0].max(v[2]), v[1].max(v[3])]
        }
    };
    let iou = |a: [f64; 4], b: [f64; 4]| -> f64 {
        let (aa, ab) = ((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]));
        if aa <= 0.0 || ab <= 0.0 {
            return 0.0;
        }
        let (y1, x1, y2, x2) = (a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3]));
        let inter = (y2 - y1).max(0.0) * (x2 - x1).max(0.0);
        inter / (aa + ab - inter)
    };
    let mut sel: Vec<i64> = Vec::new();
    if max_por_clase > 0 {
        for b in 0..nb {
            for cl in 0..nc {
                let mut cand: Vec<(f64, usize)> = (0..ns)
                    .map(|i| (ps[(b * nc + cl) * ns + i] as f64, i))
                    .filter(|(p, _)| umbral_p.is_none_or(|t| *p > t))
                    .collect();
                cand.sort_by(|a, b2| crate::general::cmp_con_nan(b2.0, a.0, false).then(a.1.cmp(&b2.1)));
                let mut elegidos: Vec<usize> = Vec::new();
                for (_, i) in cand {
                    // n candidatos que no se tapan cuestan n²/2 IoU
                    nucleo::presupuesto::comprobar()?;
                    if elegidos.len() as i64 >= max_por_clase {
                        break;
                    }
                    let bi = caja(b, i);
                    if elegidos.iter().all(|&j| iou(bi, caja(b, j)) <= umbral_iou) {
                        elegidos.push(i);
                        sel.extend_from_slice(&[b as i64, cl as i64, i as i64]);
                    }
                }
            }
        }
    }
    let k = sel.len() / 3;
    Ok(vec![Tensor::desde_i64(&[k, 3], &sel)?])
}

#[allow(dead_code)]
fn _usa(_: &Nodo) {}
