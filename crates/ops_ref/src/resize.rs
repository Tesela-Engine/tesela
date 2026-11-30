//! Resize (NCHW, f32): `nearest` y `linear`, con las diferencias entre el opset 10 y el 11.

use ir::{AtribResize, CoordResize, Dim, InfoTensor, ModoNearest, ModoResize, Nodo, Op};
use nucleo::{DType, Resultado, Tensor};

use crate::registro::{Operacion, Registro};
use crate::util::*;

pub(crate) fn registrar(r: &mut Registro) {
    // Opset 10: entradas (X, scales); sin modos de coordenada (equivale a asymmetric, nearest = floor).
    r.registrar("", "Resize", 10, |n: &Nodo| match &n.op {
        Op::Resize(a) => {
            let mut a = a.clone();
            a.coord = CoordResize::Asymmetric;
            a.nearest = ModoNearest::Floor;
            Ok(Box::new(Resize { a, v10: true }))
        }
        _ => Err(grafo("Resize mal formada")),
    });
    // Opset 11 en adelante (hasta el 17): entradas (X, roi, scales, sizes).
    r.registrar("", "Resize", 11, |n: &Nodo| match &n.op {
        Op::Resize(a) => Ok(Box::new(Resize { a: a.clone(), v10: false })),
        _ => Err(grafo("Resize mal formada")),
    });
}

struct Resize {
    a: AtribResize,
    v10: bool,
}

impl Resize {
    /// Extrae (scales, sizes) de las entradas según la versión.
    fn auxiliares<'a, T>(&self, e: &[Option<&'a T>]) -> Resultado<(Option<&'a T>, Option<&'a T>)> {
        if self.v10 {
            aridad("Resize", e.len(), 2, 2)?;
            Ok((e[1], None))
        } else {
            aridad("Resize", e.len(), 1, 4)?;
            Ok((e.get(2).copied().flatten(), e.get(3).copied().flatten()))
        }
    }
}

fn coordenada(modo: CoordResize, x_salida: f32, escala: f32, largo_ent: usize, largo_sal: usize) -> f32 {
    match modo {
        CoordResize::HalfPixel => (x_salida + 0.5) / escala - 0.5,
        CoordResize::PytorchHalfPixel => {
            if largo_sal > 1 { (x_salida + 0.5) / escala - 0.5 } else { 0.0 }
        }
        CoordResize::AlignCorners => {
            if largo_sal == 1 { 0.0 } else { x_salida * (largo_ent as f32 - 1.0) / (largo_sal as f32 - 1.0) }
        }
        CoordResize::Asymmetric => x_salida / escala,
    }
}

fn indice_cercano(modo: ModoNearest, x: f32, largo: usize) -> usize {
    let r = match modo {
        ModoNearest::Floor => x.floor(),
        ModoNearest::Ceil => x.ceil(),
        ModoNearest::RoundPreferFloor => {
            if x == x.floor() + 0.5 { x.floor() } else { x.round() }
        }
        ModoNearest::RoundPreferCeil => {
            if x == x.floor() + 0.5 { x.ceil() } else { x.round() }
        }
    };
    (r.max(0.0) as usize).min(largo - 1)
}

impl Operacion for Resize {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        let x = info(e, 0, "Resize")?;
        let (scales, sizes) = self.auxiliares(e)?;
        let Some(f) = &x.forma else { return Ok(vec![InfoTensor::desconocido(x.dtype)]) };
        let mut o = Vec::with_capacity(f.len());
        if let Some(sz) = sizes.filter(|s| s.forma.as_ref().is_none_or(|f| f.iter().all(|d| d.fijo() != Some(0)))) {
            let Some(v) = &sz.valor else { return Ok(vec![InfoTensor::nuevo(x.dtype, vec![Dim::Desconocida; f.len()])]) };
            if v.len() != f.len() {
                return Err(grafo("Resize: 'sizes' con largo distinto del rango"));
            }
            o = v.clone();
        } else if let Some(sc) = scales.filter(|s| s.constante.as_ref().is_some_and(|c| !c.es_vacio())) {
            let c = sc.constante.as_ref().unwrap();
            let esc = c.exigir_f32()?;
            if esc.len() != f.len() {
                return Err(grafo("Resize: 'scales' con largo distinto del rango"));
            }
            for (d, &s) in f.iter().zip(esc) {
                o.push(match d {
                    Dim::Fijo(n) => Dim::Fijo((*n as f32 * s).floor() as usize),
                    _ if s == 1.0 => d.clone(),
                    _ if s >= 1.0 && s.fract() == 0.0 => d.clone().mul(s as i64),
                    _ => Dim::Desconocida,
                });
            }
        } else {
            o = vec![Dim::Desconocida; f.len()];
        }
        Ok(vec![InfoTensor::nuevo(x.dtype, o)])
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = entrada(e, 0, "Resize")?;
        let (scales, sizes) = self.auxiliares(e)?;
        if x.rango() != 4 || x.dtype() != DType::F32 {
            return Err(nucleo::ErrorMotor::NoSoportado("Resize solo para f32 de 4 dimensiones".into()));
        }
        let f = x.forma();
        let salida: Vec<usize>;
        let escalas: Vec<f32>;
        if let Some(sz) = sizes.filter(|s| !s.es_vacio()) {
            let v = sz.exigir_i64()?;
            if v.len() != 4 || v.iter().any(|&d| d <= 0) {
                return Err(ejec("Resize: 'sizes' inválido"));
            }
            salida = v.iter().map(|&d| d as usize).collect();
            escalas = salida.iter().zip(f).map(|(&o, &i)| o as f32 / i as f32).collect();
        } else if let Some(sc) = scales.filter(|s| !s.es_vacio()) {
            let v = sc.exigir_f32()?;
            if v.len() != 4 || v.iter().any(|&s| !(s > 0.0)) {
                return Err(ejec("Resize: 'scales' inválido"));
            }
            escalas = v.to_vec();
            salida = f.iter().zip(&escalas).map(|(&i, &s)| (i as f32 * s).floor() as usize).collect();
        } else {
            return Err(ejec("Resize: ni 'scales' ni 'sizes'"));
        }
        if salida.contains(&0) {
            return Err(ejec("Resize: salida vacía"));
        }
        if (escalas[0] != 1.0 || escalas[1] != 1.0) || salida[0] != f[0] || salida[1] != f[1] {
            return Err(nucleo::ErrorMotor::NoSoportado("Resize que cambia N o C".into()));
        }
        let (h, w, oh, ow) = (f[2], f[3], salida[2], salida[3]);
        let xs = x.exigir_f32()?;
        let mut out = Tensor::ceros_f32(&salida)?;
        let o = out.f32s_mut();
        // Tablas por eje: para `nearest` el índice; para `linear` (i0, i1, peso).
        let xh: Vec<f32> = (0..oh).map(|i| coordenada(self.a.coord, i as f32, escalas[2], h, oh)).collect();
        let xw: Vec<f32> = (0..ow).map(|j| coordenada(self.a.coord, j as f32, escalas[3], w, ow)).collect();
        for plano in 0..f[0] * f[1] {
            let ent = &xs[plano * h * w..][..h * w];
            let sal = &mut o[plano * oh * ow..][..oh * ow];
            for i in 0..oh {
                for j in 0..ow {
                    sal[i * ow + j] = match self.a.modo {
                        ModoResize::Nearest => {
                            let (a, b) = (indice_cercano(self.a.nearest, xh[i], h), indice_cercano(self.a.nearest, xw[j], w));
                            ent[a * w + b]
                        }
                        ModoResize::Linear => {
                            let (y, xx) = (xh[i], xw[j]);
                            if self.a.coord != CoordResize::AlignCorners && (y < 0.0 || y > h as f32 - 1.0 || xx < 0.0 || xx > w as f32 - 1.0) && self.a.excluir_fuera {
                                self.a.extrapolacion
                            } else {
                                let (y, xx) = (y.clamp(0.0, h as f32 - 1.0), xx.clamp(0.0, w as f32 - 1.0));
                                let (y0, x0) = (y.floor() as usize, xx.floor() as usize);
                                let (y1, x1) = ((y0 + 1).min(h - 1), (x0 + 1).min(w - 1));
                                let (dy, dx) = (y - y0 as f32, xx - x0 as f32);
                                let v = |a: usize, b: usize| ent[a * w + b] as f64;
                                ((1.0 - dy as f64) * ((1.0 - dx as f64) * v(y0, x0) + dx as f64 * v(y0, x1))
                                    + dy as f64 * ((1.0 - dx as f64) * v(y1, x0) + dx as f64 * v(y1, x1))) as f32
                            }
                        }
                    };
                }
            }
        }
        Ok(vec![out])
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn nodo(opset: i64) -> Nodo {
        let a = AtribResize { modo: ModoResize::Nearest, coord: CoordResize::Asymmetric, nearest: ModoNearest::Floor, excluir_fuera: false, extrapolacion: 0.0 };
        Nodo { nombre: "n".into(), dominio: String::new(), opset, op: Op::Resize(a), entradas: vec![], salidas: vec![] }
    }

    #[test]
    fn nearest_duplica_x2() {
        let x = Tensor::desde_f32(&[1, 1, 2, 2], &[1., 2., 3., 4.]).unwrap();
        let sc = Tensor::desde_f32(&[4], &[1., 1., 2., 2.]).unwrap();
        let roi = Tensor::desde_f32(&[0], &[]).unwrap();
        let o = Registro::referencia().crear(&nodo(13)).unwrap().ejecutar(&[Some(&x), Some(&roi), Some(&sc)]).unwrap();
        assert_eq!(o[0].forma(), &[1, 1, 4, 4]);
        assert_eq!(&o[0].f32s()[..8], &[1., 1., 2., 2., 1., 1., 2., 2.]);
        let o10 = Registro::referencia().crear(&nodo(10)).unwrap().ejecutar(&[Some(&x), Some(&sc)]).unwrap();
        assert_eq!(o10[0].f32s(), o[0].f32s());
    }
}
