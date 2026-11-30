//! Referencia escalar ingenua (acumula en f64) sobre NCHW plano. Es el respaldo sin AVX-512 y la vara de las pruebas.
use crate::{ErrorRutinas, Geom, Params, chequea};

/// Convolución con grupos sobre NCHW (N = 1), con el epílogo completo.
/// `grupos == 1` es densa (incluye 1x1); `grupos == cin == cout` es depthwise.
pub fn conv_nchw(
    g: &Geom,
    grupos: usize,
    p: &Params,
    h: usize,
    w: usize,
    x: &[f32],
    residual: Option<&[f32]>,
) -> Result<Vec<f32>, ErrorRutinas> {
    conv_nchw_dil(g, grupos, p, h, w, x, residual, (1, 1))
}

/// Como `conv_nchw` con dilatación `(dh, dw)`.
pub fn conv_nchw_dil(
    g: &Geom,
    grupos: usize,
    p: &Params,
    h: usize,
    w: usize,
    x: &[f32],
    residual: Option<&[f32]>,
    (dh, dw): (usize, usize),
) -> Result<Vec<f32>, ErrorRutinas> {
    let (oh, ow) = g.salida_dil(h, w, (dh, dw))?;
    if grupos == 0 || g.cin % grupos != 0 || g.cout % grupos != 0 {
        return Err(ErrorRutinas::Forma("grupos no divide los canales".into()));
    }
    let cpg = g.cin / grupos;
    let opg = g.cout / grupos;
    chequea("entrada", g.cin * h * w, x.len())?;
    chequea("pesos", crate::prod(&[g.cout, cpg, g.kh, g.kw]), p.pesos.len())?;
    for (que, v) in [("sesgo", &p.sesgo), ("escala", &p.escala), ("desplazamiento", &p.desplazamiento)] {
        if let Some(v) = v {
            chequea(que, g.cout, v.len())?;
        }
    }
    if let Some(r) = residual {
        chequea("residual", g.cout * oh * ow, r.len())?;
    }
    let mut y = vec![0.0f32; g.cout * oh * ow];
    for oc in 0..g.cout {
        let grp = oc / opg;
        for oy in 0..oh {
            for ox in 0..ow {
                let mut acc = 0.0f64;
                for ci in 0..cpg {
                    let cin = grp * cpg + ci;
                    for ky in 0..g.kh {
                        let iy = (oy * g.sh + ky * dh) as isize - g.pt as isize;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        for kx in 0..g.kw {
                            let ix = (ox * g.sw + kx * dw) as isize - g.pl as isize;
                            if ix < 0 || ix >= w as isize {
                                continue;
                            }
                            let xv = x[(cin * h + iy as usize) * w + ix as usize] as f64;
                            let wv = p.pesos[((oc * cpg + ci) * g.kh + ky) * g.kw + kx] as f64;
                            acc += xv * wv;
                        }
                    }
                }
                let i = (oc * oh + oy) * ow + ox;
                let mut v = acc + p.sesgo.as_ref().map_or(0.0, |s| s[oc] as f64);
                v = v * p.escala.as_ref().map_or(1.0, |s| s[oc] as f64)
                    + p.desplazamiento.as_ref().map_or(0.0, |s| s[oc] as f64);
                let r = residual.map_or(0.0, |r| r[i] as f64);
                if p.residual_antes {
                    v += r;
                }
                v = p.activacion.aplicar_f64(v);
                if !p.residual_antes {
                    v += r;
                }
                y[i] = v as f32;
            }
        }
    }
    Ok(y)
}
