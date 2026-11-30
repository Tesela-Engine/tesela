//! Capa Focus de YOLOX/YOLOv5 en un solo paso: cuatro cortes con paso 2 (cada uno en dos `Slice`, uno por eje) unidos por
//! canales con `Concat` equivalen a pasar el mapa a profundidad. Así se lee la entrada una vez y se escribe la salida una vez,
//! sin los siete tensores intermedios. El resultado es una copia: idéntico bit a bit al de los nodos originales.
use nucleo::{DType, ErrorMotor, Resultado, Tensor};
use ops_ref::Operacion;

use crate::rapidas::repartir;

pub struct FocusRapido {
    /// (desplazamiento en alto, desplazamiento en ancho) de cada bloque de canales de la salida, en el orden del `Concat`.
    pub paridades: Vec<(usize, usize)>,
}

impl Operacion for FocusRapido {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        let dt = e.first().and_then(|x| x.map(|x| x.dtype)).unwrap_or(DType::F32);
        Ok(vec![ir::InfoTensor::desconocido(dt)])
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = e.first().copied().flatten().ok_or_else(|| ErrorMotor::Ejecucion("Focus sin entrada".into()))?;
        let f = x.forma();
        if x.dtype() != DType::F32 || f.len() != 4 || f[2] % 2 != 0 || f[3] % 2 != 0 || x.layout() != nucleo::Layout::Nchw {
            return Err(ErrorMotor::Ejecucion(format!("Focus: entrada {f:?} no es un NCHW f32 de alto y ancho pares")));
        }
        let (n, c, h, w) = (f[0], f[1], f[2], f[3]);
        let (oh, ow) = (h / 2, w / 2);
        let b = self.paridades.len();
        let mut out = Tensor::sin_iniciar_f32(&[n, b * c, oh, ow])?;
        if out.len() == 0 {
            return Ok(vec![out]);
        }
        let xs = x.f32s();
        // un trabajo = unas filas de un plano de salida (lote, bloque, canal)
        let filas = oh.div_ceil(4).max(1);
        let mut trabajos: Vec<(usize, usize, &mut [f32])> = Vec::new();
        for (plano, sal) in out.f32s_mut().chunks_mut(oh * ow).enumerate() {
            for (j, trozo) in sal.chunks_mut(filas * ow).enumerate() {
                trabajos.push((plano, j * filas, trozo));
            }
        }
        repartir(trabajos, |(plano, y0, trozo)| {
            let (lote, resto) = (plano / (b * c), plano % (b * c));
            let (bloque, canal) = (resto / c, resto % c);
            let (dy, dx) = self.paridades[bloque];
            let ent = &xs[(lote * c + canal) * h * w..][..h * w];
            for (i, fila) in trozo.chunks_mut(ow).enumerate() {
                let iy = 2 * (y0 + i) + dy;
                let origen = &ent[iy * w..][..w];
                for (o, par) in fila.iter_mut().zip(origen.chunks_exact(2)) {
                    *o = par[dx];
                }
            }
        });
        Ok(vec![out])
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn pasa_a_profundidad_como_los_cuatro_cortes() {
        let (n, c, h, w) = (2usize, 3usize, 8usize, 10usize);
        let datos: Vec<f32> = (0..n * c * h * w).map(|i| i as f32 * 0.5 - 7.0).collect();
        let x = Tensor::desde_f32(&[n, c, h, w], &datos).unwrap();
        let par = vec![(0, 0), (1, 0), (0, 1), (1, 1)];
        let y = FocusRapido { paridades: par.clone() }.ejecutar(&[Some(&x)]).unwrap().remove(0);
        assert_eq!(y.forma(), &[n, 4 * c, h / 2, w / 2]);
        for l in 0..n {
            for (b, &(dy, dx)) in par.iter().enumerate() {
                for ch in 0..c {
                    for yy in 0..h / 2 {
                        for xx in 0..w / 2 {
                            let esperado = datos[((l * c + ch) * h + 2 * yy + dy) * w + 2 * xx + dx];
                            assert_eq!(y.f32s()[((l * 4 * c + b * c + ch) * (h / 2) + yy) * (w / 2) + xx], esperado);
                        }
                    }
                }
            }
        }
    }
}
