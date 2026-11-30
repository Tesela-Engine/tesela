//! MatMul con la semántica de numpy (lotes transmitidos, vectores promovidos).

use ir::{Dim, InfoTensor};
use nucleo::{Resultado, Tensor, elementos};

use crate::registro::{Operacion, Registro};
use crate::util::*;

pub(crate) fn registrar(r: &mut Registro) {
    r.registrar("", "MatMul", 1, |_| Ok(Box::new(MatMul)));
}

struct MatMul;

impl Operacion for MatMul {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        aridad("MatMul", e.len(), 2, 2)?;
        let (a, b) = (info(e, 0, "MatMul")?, info(e, 1, "MatMul")?);
        let (Some(fa), Some(fb)) = (&a.forma, &b.forma) else { return Ok(vec![InfoTensor::desconocido(a.dtype)]) };
        if fa.is_empty() || fb.is_empty() {
            return Err(grafo("MatMul con escalares"));
        }
        let pa: Vec<Dim> = if fa.len() == 1 { vec![Dim::Fijo(1), fa[0].clone()] } else { fa.clone() };
        let pb: Vec<Dim> = if fb.len() == 1 { vec![fb[0].clone(), Dim::Fijo(1)] } else { fb.clone() };
        let lote = dims_broadcast(&pa[..pa.len() - 2], &pb[..pb.len() - 2]);
        let mut o = lote;
        if fa.len() > 1 {
            o.push(pa[pa.len() - 2].clone());
        }
        if fb.len() > 1 {
            o.push(pb[pb.len() - 1].clone());
        }
        Ok(vec![InfoTensor::nuevo(a.dtype, o)])
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let (a, b) = (entrada(e, 0, "MatMul")?, entrada(e, 1, "MatMul")?);
        let (da, db) = (a.exigir_f32()?, b.exigir_f32()?);
        let (fa, fb) = (a.forma(), b.forma());
        if fa.is_empty() || fb.is_empty() {
            return Err(ejec("MatMul con escalares"));
        }
        let pa: Vec<usize> = if fa.len() == 1 { vec![1, fa[0]] } else { fa.to_vec() };
        let pb: Vec<usize> = if fb.len() == 1 { vec![fb[0], 1] } else { fb.to_vec() };
        let (m, k) = (pa[pa.len() - 2], pa[pa.len() - 1]);
        let (k2, n) = (pb[pb.len() - 2], pb[pb.len() - 1]);
        if k != k2 {
            return Err(ejec(format!("MatMul: {fa:?} x {fb:?} no encaja")));
        }
        let (la, lb) = (&pa[..pa.len() - 2], &pb[..pb.len() - 2]);
        let lote = forma_broadcast(la, lb)?;
        let (sa, sb) = (strides_transmitidos(la, &lote), strides_transmitidos(lb, &lote));
        let mut forma = lote.clone();
        if fa.len() > 1 {
            forma.push(m);
        }
        if fb.len() > 1 {
            forma.push(n);
        }
        nucleo::comprobar_forma(&forma)?;
        let n_lotes = elementos(&lote).unwrap_or(0);
        let mut out = Tensor::ceros_f32(&[n_lotes * m * n])?;
        let o = out.f32s_mut();
        let mut acc = vec![0f64; n];
        let (mut lote_a, mut lote_b, mut lote_o) = (Vec::new(), Vec::new(), Vec::new());
        recorrer2(&lote, &sa, &sb, |i, oa, ob| {
            lote_o.push(i);
            lote_a.push(oa);
            lote_b.push(ob);
        });
        for ((&i, &oa), &ob) in lote_o.iter().zip(&lote_a).zip(&lote_b) {
            let ma = &da[oa * m * k..][..m * k];
            let mb = &db[ob * k * n..][..k * n];
            for r in 0..m {
                nucleo::presupuesto::comprobar()?;
                acc.iter_mut().for_each(|v| *v = 0.0);
                for kk in 0..k {
                    let av = ma[r * k + kk] as f64;
                    let fila = &mb[kk * n..][..n];
                    for (c, v) in acc.iter_mut().zip(fila) {
                        *c += av * *v as f64;
                    }
                }
                for c in 0..n {
                    o[i * m * n + r * n + c] = acc[c] as f32;
                }
            }
        }
        Ok(vec![out.con_forma(&forma)?])
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use ir::{Nodo, Op};

    #[test]
    fn matmul_con_lote_transmitido() {
        let a = Tensor::desde_f32(&[2, 1, 2], &[1., 2., 3., 4.]).unwrap();
        let b = Tensor::desde_f32(&[2, 2], &[1., 0., 0., 1.]).unwrap();
        let nodo = Nodo { nombre: "n".into(), dominio: String::new(), opset: 14, op: Op::MatMul, entradas: vec![], salidas: vec![] };
        let o = Registro::referencia().crear(&nodo).unwrap().ejecutar(&[Some(&a), Some(&b)]).unwrap();
        assert_eq!(o[0].forma(), &[2, 1, 2]);
        assert_eq!(o[0].f32s(), &[1., 2., 3., 4.]);
        let v = Tensor::desde_f32(&[2], &[5., 6.]).unwrap();
        let o = Registro::referencia().crear(&nodo).unwrap().ejecutar(&[Some(&b), Some(&v)]).unwrap();
        assert_eq!(o[0].forma(), &[2]);
        assert_eq!(o[0].f32s(), &[5., 6.]);
    }
}
