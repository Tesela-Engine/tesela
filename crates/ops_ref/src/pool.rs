//! MaxPool y AveragePool 2D (NCHW, f32).

use ir::{AtribPool, InfoTensor, Nodo, Op};
use nucleo::{Resultado, Tensor};

use crate::conv::Geom2D;
use crate::registro::{Operacion, Registro};
use crate::util::*;

pub(crate) fn registrar(r: &mut Registro) {
    r.registrar("", "MaxPool", 1, |n: &Nodo| match &n.op {
        Op::MaxPool(a) => Ok(Box::new(Pool { a: a.clone(), media: false })),
        _ => Err(grafo("MaxPool mal formada")),
    });
    r.registrar("", "AveragePool", 1, |n: &Nodo| match &n.op {
        Op::AveragePool(a) => Ok(Box::new(Pool { a: a.clone(), media: true })),
        _ => Err(grafo("AveragePool mal formada")),
    });
}

struct Pool {
    a: AtribPool,
    media: bool,
}

impl Pool {
    fn nombre(&self) -> &'static str {
        if self.media { "AveragePool" } else { "MaxPool" }
    }

    fn geom(&self) -> Resultado<Geom2D> {
        if self.a.kernel.len() != 2 {
            return Err(nucleo::ErrorMotor::NoSoportado(format!("{} solo 2D", self.nombre())));
        }
        Geom2D::nueva([self.a.kernel[0], self.a.kernel[1]], &self.a.strides, &self.a.dilaciones, &self.a.pads, self.a.auto_pad, self.a.ceil_mode)
    }
}

impl Operacion for Pool {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        aridad(self.nombre(), e.len(), 1, 1)?;
        let x = info(e, 0, self.nombre())?;
        let Some(f) = &x.forma else { return Ok(vec![InfoTensor::desconocido(x.dtype)]) };
        if f.len() != 4 {
            return Err(nucleo::ErrorMotor::NoSoportado(format!("{} solo 2D", self.nombre())));
        }
        let (oh, ow) = self.geom()?.dims_salida(&f[2], &f[3])?;
        Ok(vec![InfoTensor::nuevo(x.dtype, vec![f[0].clone(), f[1].clone(), oh, ow])])
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = entrada(e, 0, self.nombre())?;
        if x.rango() != 4 {
            return Err(nucleo::ErrorMotor::NoSoportado(format!("{} solo 2D", self.nombre())));
        }
        let (n, c, h, w) = (x.forma()[0], x.forma()[1], x.forma()[2], x.forma()[3]);
        let g = self.geom()?;
        let (oh, ow) = g.salida(h, w)?;
        let (pt, pl) = g.pads_ini(h, w);
        let (pb, pr) = (g.pads_eje(0, h).1, g.pads_eje(1, w).1);
        let xs = x.exigir_f32()?;
        let mut out = Tensor::ceros_f32(&[n, c, oh, ow])?;
        let o = out.f32s_mut();
        for plano in 0..n * c {
            let ent = &xs[plano * h * w..][..h * w];
            for i in 0..oh {
                // el costo de una fila lo pone el núcleo (un atributo): con relleno de K-1, cada salida recorre hasta
                // la entrada entera y un solo nodo tardaba horas sin mirar el plazo
                nucleo::presupuesto::comprobar()?;
                for j in 0..ow {
                    let h0 = (i * g.s[0]) as isize - pt as isize;
                    let w0 = (j * g.s[1]) as isize - pl as isize;
                    let (mut mx, mut suma, mut cuenta) = (f32::NEG_INFINITY, 0f64, 0usize);
                    // Solo las posiciones de la ventana que caen dentro de X: el núcleo es un atributo sin datos
                    // detrás, y con `auto_pad` SAME uno de 2^31 cabe en cualquier entrada a fuerza de relleno.
                    let (a0, a1) = dentro(h0, g.d[0], g.k[0], h);
                    let (b0, b1) = dentro(w0, g.d[1], g.k[1], w);
                    for a in a0..a1 {
                        let y = h0 + (a * g.d[0]) as isize;
                        if y < 0 || y >= h as isize {
                            continue;
                        }
                        for b in b0..b1 {
                            let xx = w0 + (b * g.d[1]) as isize;
                            if xx < 0 || xx >= w as isize {
                                continue;
                            }
                            let v = ent[y as usize * w + xx as usize];
                            mx = if v > mx { v } else { mx };
                            suma += v as f64;
                            cuenta += 1;
                        }
                    }
                    o[plano * oh * ow + i * ow + j] = if self.media {
                        let divisor = if self.a.count_include_pad {
                            let hf = (h0 + g.k[0] as isize).min((h + pb) as isize);
                            let wf = (w0 + g.k[1] as isize).min((w + pr) as isize);
                            ((hf - h0) * (wf - w0)) as usize
                        } else {
                            cuenta
                        };
                        if divisor == 0 { 0.0 } else { (suma / divisor as f64) as f32 }
                    } else {
                        mx
                    };
                }
            }
        }
        Ok(vec![out])
    }
}

/// Rango `[desde, hasta)` de los índices `a < k` con `inicio + a·d` dentro de `[0, largo)`.
fn dentro(inicio: isize, d: usize, k: usize, largo: usize) -> (usize, usize) {
    let desde = if inicio < 0 { inicio.unsigned_abs().div_ceil(d) } else { 0 };
    let ultimo = largo as isize - 1 - inicio;
    let hasta = if ultimo < 0 { 0 } else { (ultimo as usize / d + 1).min(k) };
    (desde, hasta.max(desde))
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use ir::AutoPad;

    fn nodo(op: Op) -> Nodo {
        Nodo { nombre: "n".into(), dominio: String::new(), opset: 14, op, entradas: vec![], salidas: vec![] }
    }

    #[test]
    fn maxpool_2x2_stride_1_same_upper() {
        let x = Tensor::desde_f32(&[1, 1, 2, 3], &[1., 5., 2., 3., 4., 9.]).unwrap();
        let a = AtribPool { auto_pad: AutoPad::MismoSuperior, ceil_mode: false, count_include_pad: false, dilaciones: None, kernel: vec![2, 2], pads: None, strides: Some(vec![1, 1]) };
        let o = Registro::referencia().crear(&nodo(Op::MaxPool(a))).unwrap().ejecutar(&[Some(&x)]).unwrap();
        assert_eq!(o[0].forma(), &[1, 1, 2, 3]);
        assert_eq!(o[0].f32s(), &[5., 9., 9., 4., 9., 9.]);
    }

    #[test]
    fn averagepool_3x2() {
        let x = Tensor::desde_f32(&[1, 1, 3, 2], &[1., 2., 3., 4., 5., 6.]).unwrap();
        let a = AtribPool { auto_pad: AutoPad::NoUsado, ceil_mode: false, count_include_pad: false, dilaciones: None, kernel: vec![3, 2], pads: None, strides: Some(vec![3, 2]) };
        let o = Registro::referencia().crear(&nodo(Op::AveragePool(a))).unwrap().ejecutar(&[Some(&x)]).unwrap();
        assert_eq!(o[0].f32s(), &[3.5]);
    }
}
