//! Greater y Less rápidos: la referencia compara por elemento con tablas de índices y valores `Val` (11 µs por
//! llamada sobre ~2000 elementos; el cuerpo del NMS de ssd_mobilenet llama 183 veces a Greater). Aquí se compara por filas
//! con la misma transmisión que Equal. Solo f32 o i64 del mismo tipo; lo demás va a la referencia. Mismos bits que ella
//! (NaN compara falso, como en la referencia).
use nucleo::{DType, Layout, Resultado, Tensor};
use ops_ref::{Operacion, forma_broadcast};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Orden {
    Mayor,
    Menor,
}

pub(crate) struct Comparacion {
    pub orden: Orden,
    pub fb: Box<dyn Operacion>,
}

fn comparar<T: Copy, F: Fn(T, T) -> bool + Copy>(a: &[T], b: &[T], forma: &[usize], fa: &[usize], fbb: &[usize], o: &mut [i64], f: F) {
    let mut pos = 0usize;
    crate::varias::por_filas(forma, [fa, fbb], |off, largo, st| {
        let dst = &mut o[pos..pos + largo];
        match (st[0], st[1]) {
            (1, 1) => {
                for ((d, &x), &y) in dst.iter_mut().zip(&a[off[0]..off[0] + largo]).zip(&b[off[1]..off[1] + largo]) {
                    *d = f(x, y) as i64;
                }
            }
            (1, 0) => {
                let y = b[off[1]];
                for (d, &x) in dst.iter_mut().zip(&a[off[0]..off[0] + largo]) {
                    *d = f(x, y) as i64;
                }
            }
            (0, 1) => {
                let x = a[off[0]];
                for (d, &y) in dst.iter_mut().zip(&b[off[1]..off[1] + largo]) {
                    *d = f(x, y) as i64;
                }
            }
            (sa, sb) => {
                for (i, d) in dst.iter_mut().enumerate() {
                    *d = f(a[off[0] + i * sa], b[off[1] + i * sb]) as i64;
                }
            }
        }
        pos += largo;
    });
}

impl Operacion for Comparacion {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let (Some(a), Some(b)) = (e.first().copied().flatten(), e.get(1).copied().flatten()) else { return self.fb.ejecutar(e) };
        if e.len() != 2 || a.dtype() != b.dtype() || !matches!(a.dtype(), DType::F32 | DType::I64) || a.len() == 0 || b.len() == 0 || a.layout() != Layout::Nchw || b.layout() != Layout::Nchw {
            return self.fb.ejecutar(e);
        }
        let Ok(forma) = forma_broadcast(a.forma(), b.forma()) else { return self.fb.ejecutar(e) };
        let mut out = Tensor::ceros_i64(&forma)?;
        let (fa, fb) = (a.forma(), b.forma());
        match (a.dtype(), self.orden) {
            (DType::F32, Orden::Mayor) => comparar(a.f32s(), b.f32s(), &forma, fa, fb, out.i64s_mut(), |x: f32, y: f32| x > y),
            (DType::F32, Orden::Menor) => comparar(a.f32s(), b.f32s(), &forma, fa, fb, out.i64s_mut(), |x: f32, y: f32| x < y),
            (_, Orden::Mayor) => comparar(a.i64s(), b.i64s(), &forma, fa, fb, out.i64s_mut(), |x: i64, y: i64| x > y),
            (_, Orden::Menor) => comparar(a.i64s(), b.i64s(), &forma, fa, fb, out.i64s_mut(), |x: i64, y: i64| x < y),
        }
        Ok(vec![out])
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use ir::Op;

    fn nodo(tipo: &'static str) -> ir::Nodo {
        let op = Op::General(ir::OpGeneral { tipo, atribs: vec![] });
        ir::Nodo { nombre: "t".into(), dominio: String::new(), opset: 13, op, entradas: vec![], salidas: vec![] }
    }

    /// Mismos bits que la referencia en f32 (con NaN e infinitos) e i64, con transmisión y bordes.
    #[test]
    fn greater_y_less_dan_lo_mismo_que_la_referencia() {
        let mut s: u64 = 0x5EED_0021_AAAA_5555;
        let mut al = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let formas: &[(&[usize], &[usize])] = &[
            (&[1917], &[1]),
            (&[1917], &[]),
            (&[1], &[1917]),
            (&[3, 5], &[3, 5]),
            (&[4, 1, 7], &[5, 1]),
            (&[2, 3, 4, 5], &[4, 1]),
            (&[1, 1], &[1, 1]),
            (&[7], &[7]),
            (&[17], &[2, 17]),
            (&[3, 1], &[1, 9]),
        ];
        for tipo in ["Greater", "Less"] {
            let orden = if tipo == "Greater" { Orden::Mayor } else { Orden::Menor };
            for &(fa, fb) in formas {
                let (na, nb): (usize, usize) = (fa.iter().product(), fb.iter().product());
                let mut gen_f = |n: usize| -> Vec<f32> {
                    (0..n)
                        .map(|_| match al() % 11 {
                            0 => f32::NAN,
                            1 => f32::INFINITY,
                            2 => f32::NEG_INFINITY,
                            3 => 0.0,
                            4 => -0.0,
                            v => (v as f32) - 6.0,
                        })
                        .collect()
                };
                let (xa, xb) = (gen_f(na), gen_f(nb));
                let (ta, tb) = (Tensor::desde_f32(fa, &xa).unwrap(), Tensor::desde_f32(fb, &xb).unwrap());
                let ia: Vec<i64> = (0..na).map(|_| (al() % 7) as i64 - 3).collect();
                let ib: Vec<i64> = (0..nb).map(|_| (al() % 7) as i64 - 3).collect();
                let (ua, ub) = (Tensor::desde_i64(fa, &ia).unwrap(), Tensor::desde_i64(fb, &ib).unwrap());
                for (a, b) in [(&ta, &tb), (&ua, &ub)] {
                    let n = nodo(tipo);
                    let refe = ops_ref::Registro::referencia().crear(&n).unwrap().ejecutar(&[Some(a), Some(b)]).unwrap().remove(0);
                    let rap = Comparacion { orden, fb: ops_ref::Registro::referencia().crear(&n).unwrap() }.ejecutar(&[Some(a), Some(b)]).unwrap().remove(0);
                    assert_eq!(rap.forma(), refe.forma(), "{tipo} {fa:?} {fb:?}");
                    assert_eq!(rap.dtype(), refe.dtype());
                    assert_eq!(rap.i64s(), refe.i64s(), "{tipo} {fa:?} {fb:?} {:?}", a.dtype());
                }
            }
        }
    }

    #[test]
    fn tipos_distintos_o_vacios_caen_a_la_referencia() {
        let n = nodo("Greater");
        let a = Tensor::desde_f32(&[2], &[1.0, 2.0]).unwrap();
        let b = Tensor::desde_i64(&[2], &[1, 1]).unwrap();
        let refe = ops_ref::Registro::referencia().crear(&n).unwrap().ejecutar(&[Some(&a), Some(&b)]);
        let rap = Comparacion { orden: Orden::Mayor, fb: ops_ref::Registro::referencia().crear(&n).unwrap() }.ejecutar(&[Some(&a), Some(&b)]);
        assert_eq!(refe.is_err(), rap.is_err());
        let v = Tensor::desde_f32(&[0], &[]).unwrap();
        let w = Tensor::desde_f32(&[1], &[1.0]).unwrap();
        let refe = ops_ref::Registro::referencia().crear(&n).unwrap().ejecutar(&[Some(&v), Some(&w)]).map(|mut t| t.remove(0));
        let rap = Comparacion { orden: Orden::Mayor, fb: ops_ref::Registro::referencia().crear(&n).unwrap() }.ejecutar(&[Some(&v), Some(&w)]).map(|mut t| t.remove(0));
        assert_eq!(refe.as_ref().map(|t| t.forma().to_vec()).ok(), rap.as_ref().map(|t| t.forma().to_vec()).ok());
    }
}
