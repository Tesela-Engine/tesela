//! Normalización L2 fundida: `Abs, Pow(2), ReduceSum(-1, keepdims), Pow(0.5), Clip(min), Div(x, .)` de la atención
//! coseno de Swin2SR en UN nodo que recorre cada fila una vez (cuadrados, suma, norma y división) con la fila en L1.
//! Misma aritmética que el grafo: `|x|*|x|` es `x*x` bit a bit, la suma es la de `ReduceSumRapida` (`suma_fila`), la raíz es
//! `powf(0.5)` como la referencia y el Clip conserva los NaN. El respaldo (`resp`) cubre lo que no sea f32 o filas largas.
use nucleo::{DType, ErrorMotor, Resultado, Tensor};
use ops_ref::Operacion;

use crate::elemental::Secuencia;
use crate::rapidas::{repartir, trozo_minimo};

/// Filas más largas que esto van por el respaldo (el cuadrado de la fila vive en la pila).
const MAX_FILA: usize = 1024;

pub(crate) struct NormaL2 {
    pub minimo: f32,
    pub resp: Secuencia,
}

/// Aplica la normalización a una fila. `sq` es un buffer de al menos `x.len()` elementos.
#[inline(always)]
pub(crate) fn fila(x: &[f32], minimo: f32, sq: &mut [f32], o: &mut [f32]) {
    let sq = &mut sq[..x.len()];
    for (s, &v) in sq.iter_mut().zip(x) {
        *s = v * v;
    }
    let n = crate::varias::suma_fila(sq).powf(0.5);
    let n = if n.is_nan() { n } else { n.max(minimo) };
    for (o, &v) in o.iter_mut().zip(x) {
        *o = v / n;
    }
}

impl Operacion for NormaL2 {
    fn inferir_formas(&self, _e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        Err(ErrorMotor::Ejecucion("NormaL2 fundida: las formas se infirieron antes de fundir".into()))
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        if let Some(x) = e.first().copied().flatten()
            && x.dtype() == DType::F32
            && x.rango() >= 1
            && x.len() > 0
            && x.layout() == nucleo::Layout::Nchw
        {
            let l = x.forma()[x.rango() - 1];
            if l >= 1 && l <= MAX_FILA {
                let mut out = Tensor::sin_iniciar_f32(x.forma())?;
                let xs = x.f32s();
                let filas_por = (trozo_minimo(xs.len(), 1 << 14) / l).max(1);
                let minimo = self.minimo;
                let trabajos: Vec<(&[f32], &mut [f32])> = xs.chunks(filas_por * l).zip(out.f32s_mut().chunks_mut(filas_por * l)).collect();
                repartir(trabajos, |(xt, ot)| {
                    let mut sq = [0f32; MAX_FILA];
                    for (xf, of) in xt.chunks(l).zip(ot.chunks_mut(l)) {
                        fila(xf, minimo, &mut sq, of);
                    }
                });
                return Ok(vec![out]);
            }
        }
        self.resp.ejecutar(e)
    }
}
