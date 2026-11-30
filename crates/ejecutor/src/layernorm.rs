//! LayerNorm fundida: `ReduceMean, Sub, Pow(2), ReduceMean, Add(eps), Sqrt, Div, [Mul(gamma)], [Add(beta)]` sobre el
//! último eje en UN nodo que recorre cada fila dos veces (media, varianza y normalización) con la fila en L1, repartido en
//! hilos por filas. Las sumas usan 16 acumuladores f32 (la referencia ya acumula en f32); el resto de la aritmética (resta,
//! cuadrado, raíz, división, producto, suma) es la del grafo original, elemento a elemento.
use nucleo::{DType, ErrorMotor, Resultado, Tensor};
use ops_ref::Operacion;

use crate::elemental::Secuencia;
use crate::rapidas::{repartir, trozo_minimo};

pub(crate) struct LayerNormRapida {
    pub eps: f32,
    pub tiene_g: bool,
    pub tiene_b: bool,
    pub resp: Secuencia,
}

#[inline(always)]
fn suma16(x: &[f32]) -> f32 {
    let mut acc = [0.0f32; 16];
    let mut it = x.chunks_exact(16);
    for c in &mut it {
        for i in 0..16 {
            acc[i] += c[i];
        }
    }
    let mut s = 0.0f32;
    // reducción en árbol de los 16 acumuladores
    let mut w = 16;
    while w > 1 {
        w /= 2;
        for i in 0..w {
            acc[i] += acc[i + w];
        }
    }
    s += acc[0];
    for &v in it.remainder() {
        s += v;
    }
    s
}

#[inline(always)]
fn suma_cuadrados16(x: &[f32], m: f32) -> f32 {
    let mut acc = [0.0f32; 16];
    let mut it = x.chunks_exact(16);
    for c in &mut it {
        for i in 0..16 {
            let d = c[i] - m;
            acc[i] += d * d;
        }
    }
    let mut w = 16;
    while w > 1 {
        w /= 2;
        for i in 0..w {
            acc[i] += acc[i + w];
        }
    }
    let mut s = acc[0];
    for &v in it.remainder() {
        let d = v - m;
        s += d * d;
    }
    s
}

fn fila(x: &[f32], g: Option<&[f32]>, b: Option<&[f32]>, eps: f32, o: &mut [f32]) {
    let l = x.len() as f32;
    let m = suma16(x) / l;
    let var = suma_cuadrados16(x, m) / l;
    let q = (var + eps).sqrt();
    match (g, b) {
        (Some(g), Some(b)) => o.iter_mut().zip(x).zip(g).zip(b).for_each(|(((o, &x), &g), &b)| *o = ((x - m) / q) * g + b),
        (Some(g), None) => o.iter_mut().zip(x).zip(g).for_each(|((o, &x), &g)| *o = ((x - m) / q) * g),
        (None, Some(b)) => o.iter_mut().zip(x).zip(b).for_each(|((o, &x), &b)| *o = ((x - m) / q) + b),
        (None, None) => o.iter_mut().zip(x).for_each(|(o, &x)| *o = (x - m) / q),
    }
}

impl Operacion for LayerNormRapida {
    fn inferir_formas(&self, _e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        Err(ErrorMotor::Ejecucion("LayerNorm fundida: las formas se infirieron antes de fundir".into()))
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = e.first().copied().flatten();
        let g = if self.tiene_g { e.get(1).copied().flatten() } else { None };
        let b = if self.tiene_b { e.get(1 + self.tiene_g as usize).copied().flatten() } else { None };
        if let Some(x) = x
            && x.dtype() == DType::F32
            && x.rango() >= 1
            && x.len() > 0
            && g.is_some() == self.tiene_g
            && b.is_some() == self.tiene_b
        {
            let l = x.forma()[x.rango() - 1];
            let ok = |t: Option<&Tensor>| t.is_none_or(|t| t.dtype() == DType::F32 && t.len() == l && t.forma().last() == Some(&l));
            if l >= 2 && ok(g) && ok(b) {
                let mut out = Tensor::sin_iniciar_f32(x.forma())?;
                let (xs, gs, bs) = (x.f32s(), g.map(|t| t.f32s()), b.map(|t| t.f32s()));
                let filas_por = (trozo_minimo(xs.len(), 1 << 14) / l).max(1);
                let eps = self.eps;
                let trabajos: Vec<(&[f32], &mut [f32])> = xs.chunks(filas_por * l).zip(out.f32s_mut().chunks_mut(filas_por * l)).collect();
                repartir(trabajos, |(xt, ot)| {
                    for (xf, of) in xt.chunks(l).zip(ot.chunks_mut(l)) {
                        fila(xf, gs, bs, eps, of);
                    }
                });
                return Ok(vec![out]);
            }
        }
        self.resp.ejecutar(e)
    }
}
