//! ReduceMean, GlobalAveragePool y Softmax, con las diferencias de semántica por opset.

use ir::{Dim, InfoTensor, Nodo, Op};
use nucleo::{DType, Resultado, Tensor, strides_contiguos};

use crate::registro::{Operacion, Registro};
use crate::util::*;

pub(crate) fn registrar(r: &mut Registro) {
    r.registrar("", "GlobalAveragePool", 1, |_| Ok(Box::new(GlobalAvg)));
    // Hasta el opset 17 `axes` es un atributo; desde el 18 es una entrada.
    r.registrar("", "ReduceMean", 1, |n: &Nodo| match &n.op {
        Op::ReduceMean { ejes, mantener_dims, .. } => {
            Ok(Box::new(ReduceMean { ejes: ejes.clone(), mantener: *mantener_dims, noop: false, ejes_como_entrada: false }))
        }
        _ => Err(grafo("ReduceMean mal formada")),
    });
    r.registrar("", "ReduceMean", 18, |n: &Nodo| match &n.op {
        Op::ReduceMean { ejes, mantener_dims, noop_si_vacio } => {
            if ejes.is_some() {
                return Err(grafo("ReduceMean opset 18: 'axes' ya no es atributo"));
            }
            Ok(Box::new(ReduceMean { ejes: None, mantener: *mantener_dims, noop: *noop_si_vacio, ejes_como_entrada: true }))
        }
        _ => Err(grafo("ReduceMean mal formada")),
    });
    // Hasta el opset 12: se aplana a 2D desde `axis` (por defecto 1). Desde el 13: sobre un solo eje (por defecto -1).
    r.registrar("", "Softmax", 1, |n: &Nodo| match n.op {
        Op::Softmax { eje } => Ok(Box::new(Softmax { eje: eje.unwrap_or(1), aplanar: true })),
        _ => Err(grafo("Softmax mal formada")),
    });
    r.registrar("", "Softmax", 13, |n: &Nodo| match n.op {
        Op::Softmax { eje } => Ok(Box::new(Softmax { eje: eje.unwrap_or(-1), aplanar: false })),
        _ => Err(grafo("Softmax mal formada")),
    });
}

struct GlobalAvg;

impl Operacion for GlobalAvg {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        aridad("GlobalAveragePool", e.len(), 1, 1)?;
        let x = info(e, 0, "GlobalAveragePool")?;
        let Some(f) = &x.forma else { return Ok(vec![InfoTensor::desconocido(x.dtype)]) };
        if f.len() < 3 {
            return Err(grafo("GlobalAveragePool necesita rango >= 3"));
        }
        let mut o = f.clone();
        o[2..].iter_mut().for_each(|d| *d = Dim::Fijo(1));
        Ok(vec![InfoTensor::nuevo(x.dtype, o)])
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = entrada(e, 0, "GlobalAveragePool")?;
        let f = x.forma();
        if f.len() < 3 {
            return Err(ejec("GlobalAveragePool necesita rango >= 3"));
        }
        let interior: usize = f[2..].iter().product();
        let mut forma = f.to_vec();
        forma[2..].iter_mut().for_each(|d| *d = 1);
        let mut out = Tensor::ceros_f32(&forma)?;
        let xs = x.exigir_f32()?;
        for (k, o) in out.f32s_mut().iter_mut().enumerate() {
            let s: f64 = xs[k * interior..(k + 1) * interior].iter().map(|&v| v as f64).sum();
            *o = (s / interior as f64) as f32;
        }
        Ok(vec![out])
    }
}

struct ReduceMean {
    ejes: Option<Vec<i64>>,
    mantener: bool,
    noop: bool,
    ejes_como_entrada: bool,
}

impl ReduceMean {
    /// Ejes normalizados, ordenados y sin repetir; `None` = identidad (noop).
    fn resolver_ejes(&self, rango: usize, de_entrada: Option<Vec<i64>>) -> Resultado<Option<Vec<usize>>> {
        let lista = if self.ejes_como_entrada { de_entrada } else { self.ejes.clone() };
        match lista {
            Some(l) if !l.is_empty() => {
                let mut v: Vec<usize> = l.iter().map(|&a| norm_eje(a, rango)).collect::<Resultado<_>>()?;
                v.sort_unstable();
                v.dedup();
                Ok(Some(v))
            }
            _ if self.noop && self.ejes_como_entrada => Ok(None),
            _ => Ok(Some((0..rango).collect())),
        }
    }
}

impl Operacion for ReduceMean {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        aridad("ReduceMean", e.len(), 1, 2)?;
        let x = info(e, 0, "ReduceMean")?;
        let Some(f) = &x.forma else { return Ok(vec![InfoTensor::desconocido(x.dtype)]) };
        let de_entrada = match info_opt(e, 1) {
            Some(i) => match &i.constante {
                Some(c) => Some(c.exigir_i64()?.to_vec()),
                None => return Ok(vec![InfoTensor::desconocido(x.dtype)]),
            },
            None => None,
        };
        let Some(ejes) = self.resolver_ejes(f.len(), de_entrada)? else {
            return Ok(vec![InfoTensor::nuevo(x.dtype, f.clone())]);
        };
        let mut o = Vec::new();
        for (i, d) in f.iter().enumerate() {
            if ejes.contains(&i) {
                if self.mantener {
                    o.push(Dim::Fijo(1));
                }
            } else {
                o.push(d.clone());
            }
        }
        Ok(vec![InfoTensor::nuevo(x.dtype, o)])
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = entrada(e, 0, "ReduceMean")?;
        let de_entrada = entrada_opt(e, 1).map(|t| t.exigir_i64().map(|s| s.to_vec())).transpose()?;
        let f = x.forma();
        let Some(ejes) = self.resolver_ejes(f.len(), de_entrada)? else {
            return Ok(vec![x.clone()]);
        };
        let kept: Vec<usize> = f.iter().enumerate().map(|(i, &d)| if ejes.contains(&i) { 1 } else { d }).collect();
        let so = strides_contiguos(&kept);
        let sob: Vec<usize> = (0..f.len()).map(|i| if ejes.contains(&i) { 0 } else { so[i] }).collect();
        let sin_uso = vec![0usize; f.len()];
        let n_out: usize = kept.iter().product();
        let cuenta: usize = ejes.iter().map(|&a| f[a]).product();
        let mut acc = vec![0f64; n_out];
        let xs = x.exigir_f32()?;
        recorrer2(f, &sin_uso, &sob, |lin, _, ob| acc[ob] += xs[lin] as f64);
        let forma_final: Vec<usize> =
            if self.mantener { kept } else { f.iter().enumerate().filter(|(i, _)| !ejes.contains(i)).map(|(_, &d)| d).collect() };
        let datos: Vec<f32> = acc.iter().map(|&s| (s / cuenta as f64) as f32).collect();
        Ok(vec![Tensor::desde_f32(&forma_final, &datos)?])
    }
}

struct Softmax {
    eje: i64,
    aplanar: bool,
}

impl Operacion for Softmax {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        aridad("Softmax", e.len(), 1, 1)?;
        let x = info(e, 0, "Softmax")?;
        if x.dtype != DType::F32 {
            return Err(grafo("Softmax solo f32"));
        }
        Ok(vec![InfoTensor { dtype: x.dtype, forma: x.forma.clone(), valor: None, constante: None }])
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = entrada(e, 0, "Softmax")?;
        let f = x.forma();
        let eje = norm_eje(self.eje, f.len())?;
        let (fuera, n, dentro) = if self.aplanar {
            (f[..eje].iter().product::<usize>(), f[eje..].iter().product::<usize>(), 1)
        } else {
            (f[..eje].iter().product::<usize>(), f[eje], f[eje + 1..].iter().product::<usize>())
        };
        let xs = x.exigir_f32()?;
        let mut out = Tensor::ceros_f32(f)?;
        let o = out.f32s_mut();
        for a in 0..fuera {
            for c in 0..dentro {
                let idx = |k: usize| (a * n + k) * dentro + c;
                let mx = (0..n).map(|k| xs[idx(k)]).fold(f32::NEG_INFINITY, f32::max) as f64;
                let suma: f64 = (0..n).map(|k| (xs[idx(k)] as f64 - mx).exp()).sum();
                for k in 0..n {
                    o[idx(k)] = ((xs[idx(k)] as f64 - mx).exp() / suma) as f32;
                }
            }
        }
        Ok(vec![out])
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn nodo(op: Op, opset: i64) -> Nodo {
        Nodo { nombre: "n".into(), dominio: String::new(), opset, op, entradas: vec![], salidas: vec![] }
    }

    #[test]
    fn softmax_semantica_por_opset() {
        let x = Tensor::desde_f32(&[2, 2], &[0., 0., 0., (2.0f32).ln()]).unwrap();
        let r = Registro::referencia();
        let o = r.crear(&nodo(Op::Softmax { eje: Some(-1) }, 13)).unwrap().ejecutar(&[Some(&x)]).unwrap();
        assert!((o[0].f32s()[3] - 2.0 / 3.0).abs() < 1e-6);
        // opset 9 con axis=0: aplana todo en una fila de 4
        let o = r.crear(&nodo(Op::Softmax { eje: Some(0) }, 9)).unwrap().ejecutar(&[Some(&x)]).unwrap();
        assert!((o[0].f32s()[3] - 2.0 / 5.0).abs() < 1e-6);
    }

    #[test]
    fn reducemean_atributo_y_entrada() {
        let x = Tensor::desde_f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]).unwrap();
        let r = Registro::referencia();
        let v1 = r.crear(&nodo(Op::ReduceMean { ejes: Some(vec![-1]), mantener_dims: false, noop_si_vacio: false }, 14)).unwrap();
        assert_eq!(v1.ejecutar(&[Some(&x)]).unwrap()[0].f32s(), &[2., 5.]);
        let ejes = Tensor::desde_i64(&[1], &[0]).unwrap();
        let v18 = r.crear(&nodo(Op::ReduceMean { ejes: None, mantener_dims: true, noop_si_vacio: false }, 18)).unwrap();
        let o = v18.ejecutar(&[Some(&x), Some(&ejes)]).unwrap();
        assert_eq!(o[0].forma(), &[1, 3]);
        assert_eq!(o[0].f32s(), &[2.5, 3.5, 4.5]);
        assert!(r.crear(&nodo(Op::ReduceMean { ejes: Some(vec![0]), mantener_dims: true, noop_si_vacio: false }, 18)).is_err());
    }
}
