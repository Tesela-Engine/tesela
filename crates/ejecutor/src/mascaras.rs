//! `Cast`, `Not`, `Equal` y `Where` de las máscaras (tensores i64 que hacen de booleanos). La referencia arma un
//! `Vec` intermedio y lo copia al tensor (Cast, Not) o listas de posiciones del tamaño de la salida (Equal, Where, 24 B por
//! elemento): en swin2sr son 2500 nodos y ~55 ms con 8 hilos. Aquí se escribe directo en la salida, repartido en hilos
//! cuando el tensor es grande. Solo los casos comunes (mismas formas, o un operando escalar); lo demás, a la referencia.
//! Mismos valores que la referencia (las mismas conversiones `as`).
use nucleo::{DType, Resultado, Tensor};
use ops_ref::{Operacion, forma_broadcast};

use crate::expand_abs::repartir_vigilado;
use crate::rapidas::trozo_elementos;

/// Divide `out` en trozos y los reparte; `f(inicio, trozo)` llena el trozo que empieza en `inicio`.
fn llenar<T: Send>(out: &mut [T], f: impl Fn(usize, &mut [T]) + Sync) -> Resultado<()> {
    let t = trozo_elementos(out.len());
    let trabajos: Vec<(usize, &mut [T])> = out.chunks_mut(t).enumerate().map(|(i, c)| (i * t, c)).collect();
    repartir_vigilado(trabajos, t as u64, |(ini, c)| f(ini, c))
}

fn arg<'a>(e: &[Option<&'a Tensor>], i: usize) -> Option<&'a Tensor> {
    e.get(i).copied().flatten()
}

// ------------------------------------------------------------------------------------------------------------- Cast

pub(crate) struct CastRapido {
    pub a: i64,
    pub fb: Box<dyn Operacion>,
}

impl Operacion for CastRapido {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let Some(x) = arg(e, 0).filter(|x| x.len() > 0) else { return self.fb.ejecutar(e) };
        match (self.a, x.dtype()) {
            (1, DType::I64) => {
                let mut o = Tensor::sin_iniciar_f32(x.forma())?;
                let xs = x.i64s();
                llenar(o.f32s_mut(), |i, c| c.iter_mut().zip(&xs[i..]).for_each(|(o, &v)| *o = v as f32))?;
                Ok(vec![o])
            }
            (7 | 9, DType::F32) => {
                let mut o = Tensor::sin_iniciar_i64(x.forma())?;
                let xs = x.f32s();
                let bool_ = self.a == 9;
                llenar(o.i64s_mut(), |i, c| c.iter_mut().zip(&xs[i..]).for_each(|(o, &v)| *o = if bool_ { (v != 0.0) as i64 } else { v as i64 }))?;
                Ok(vec![o])
            }
            (7 | 9, DType::I64) => {
                let mut o = Tensor::sin_iniciar_i64(x.forma())?;
                let xs = x.i64s();
                let bool_ = self.a == 9;
                llenar(o.i64s_mut(), |i, c| c.iter_mut().zip(&xs[i..]).for_each(|(o, &v)| *o = if bool_ { (v != 0) as i64 } else { v }))?;
                Ok(vec![o])
            }
            _ => self.fb.ejecutar(e),
        }
    }
}

// -------------------------------------------------------------------------------------------------------------- Not

pub(crate) struct NotRapido {
    pub fb: Box<dyn Operacion>,
}

impl Operacion for NotRapido {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let Some(x) = arg(e, 0).filter(|x| x.dtype() == DType::I64 && x.len() > 0) else { return self.fb.ejecutar(e) };
        let mut o = Tensor::sin_iniciar_i64(x.forma())?;
        let xs = x.i64s();
        llenar(o.i64s_mut(), |i, c| c.iter_mut().zip(&xs[i..]).for_each(|(o, &v)| *o = (v == 0) as i64))?;
        Ok(vec![o])
    }
}

// ------------------------------------------------------------------------------------------------------------ Equal

pub(crate) struct EqualRapido {
    pub fb: Box<dyn Operacion>,
}

/// ¿`t` se lee como lleno (misma forma que la salida) o como escalar (un solo elemento)?
fn lleno_o_escalar(t: &Tensor, sal: &[usize]) -> Option<bool> {
    if t.forma() == sal {
        Some(true)
    } else if t.len() == 1 {
        Some(false)
    } else {
        None
    }
}

impl Operacion for EqualRapido {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let (Some(a), Some(b)) = (arg(e, 0), arg(e, 1)) else { return self.fb.ejecutar(e) };
        if a.dtype() != b.dtype() || !matches!(a.dtype(), DType::I64 | DType::F32) {
            return self.fb.ejecutar(e);
        }
        let Ok(sal) = forma_broadcast(a.forma(), b.forma()) else { return self.fb.ejecutar(e) };
        let (Some(la), Some(lb)) = (lleno_o_escalar(a, &sal), lleno_o_escalar(b, &sal)) else { return self.fb.ejecutar(e) };
        let mut o = Tensor::sin_iniciar_i64(&sal)?;
        if o.len() == 0 {
            return Ok(vec![o]);
        }
        if a.dtype() == DType::I64 {
            igual(o.i64s_mut(), a.i64s(), la, b.i64s(), lb)?;
        } else {
            igual(o.i64s_mut(), a.f32s(), la, b.f32s(), lb)?;
        }
        Ok(vec![o])
    }
}

/// `o[p] = (a[p] == b[p]) as i64`, con `a` o `b` llenos o escalares. Un bucle propio por combinación: sin el `if` por elemento
/// el compilador lo vectoriza.
fn igual<T: Copy + PartialEq + Send + Sync>(o: &mut [i64], a: &[T], la: bool, b: &[T], lb: bool) -> Resultado<()> {
    llenar(o, |i, c| match (la, lb) {
        (true, true) => c.iter_mut().zip(&a[i..]).zip(&b[i..]).for_each(|((o, &x), &y)| *o = (x == y) as i64),
        (true, false) => {
            let y = b[0];
            c.iter_mut().zip(&a[i..]).for_each(|(o, &x)| *o = (x == y) as i64)
        }
        (false, true) => {
            let x = a[0];
            c.iter_mut().zip(&b[i..]).for_each(|(o, &y)| *o = (x == y) as i64)
        }
        (false, false) => {
            let r = (a[0] == b[0]) as i64;
            c.iter_mut().for_each(|o| *o = r)
        }
    })
}

// ------------------------------------------------------------------------------------------------------------ Where

pub(crate) struct WhereRapido {
    pub fb: Box<dyn Operacion>,
}

fn donde<T: Copy + Send + Sync>(o: &mut [T], c: &[i64], lc: bool, x: &[T], lx: bool, y: &[T], ly: bool) -> Resultado<()> {
    llenar(o, |i, trozo| {
        for (k, v) in trozo.iter_mut().enumerate() {
            let p = i + k;
            *v = if c[if lc { p } else { 0 }] != 0 { x[if lx { p } else { 0 }] } else { y[if ly { p } else { 0 }] };
        }
    })
}

impl Operacion for WhereRapido {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let (Some(c), Some(x), Some(y)) = (arg(e, 0), arg(e, 1), arg(e, 2)) else { return self.fb.ejecutar(e) };
        if c.dtype() != DType::I64 || x.dtype() != y.dtype() || !matches!(x.dtype(), DType::F32 | DType::I64) {
            return self.fb.ejecutar(e);
        }
        let Ok(sal) = forma_broadcast(&forma_broadcast(c.forma(), x.forma())?, y.forma()) else { return self.fb.ejecutar(e) };
        let (Some(lc), Some(lx), Some(ly)) = (lleno_o_escalar(c, &sal), lleno_o_escalar(x, &sal), lleno_o_escalar(y, &sal)) else { return self.fb.ejecutar(e) };
        if sal.iter().product::<usize>() == 0 {
            return self.fb.ejecutar(e);
        }
        if x.dtype() == DType::F32 {
            let mut o = Tensor::sin_iniciar_f32(&sal)?;
            donde(o.f32s_mut(), c.i64s(), lc, x.f32s(), lx, y.f32s(), ly)?;
            Ok(vec![o])
        } else {
            let mut o = Tensor::sin_iniciar_i64(&sal)?;
            donde(o.i64s_mut(), c.i64s(), lc, x.i64s(), lx, y.i64s(), ly)?;
            Ok(vec![o])
        }
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use ir::{Nodo, Op, OpGeneral};
    use ops_ref::Registro;

    fn nodo(tipo: &'static str, a: Option<i64>) -> Nodo {
        let atribs = a.map(|v| vec![("to".to_string(), ir::Atrib::Int(v))]).unwrap_or_default();
        Nodo { nombre: "n".into(), dominio: String::new(), opset: 14, op: Op::General(OpGeneral { tipo, atribs }), entradas: vec![], salidas: vec![] }
    }

    fn enteros(n: usize, m: i64) -> Vec<i64> {
        let mut s = 7u32;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 10) as i64 % (2 * m + 1)) - m
            })
            .collect()
    }

    fn reales(n: usize) -> Vec<f32> {
        enteros(n, 1000).iter().enumerate().map(|(i, &v)| if i % 7 == 0 { 0.0 } else if i % 13 == 0 { f32::NAN } else { v as f32 * 0.37 }).collect()
    }

    const LARGOS: [usize; 8] = [1, 2, 7, 33, 1000, 16383, 16385, 70001];

    #[test]
    fn mascaras_dan_lo_mismo_que_la_referencia() {
        let refe = |n: &Nodo| Registro::referencia().crear(n).unwrap();
        for &len in &LARGOS {
            let xi = Tensor::desde_i64(&[len], &enteros(len, 2)).unwrap();
            let yi = Tensor::desde_i64(&[len], &enteros(len, 2)).unwrap();
            let xf = Tensor::desde_f32(&[len], &reales(len)).unwrap();
            let yf = Tensor::desde_f32(&[len], &reales(len).iter().rev().copied().collect::<Vec<_>>()).unwrap();
            let esc = Tensor::desde_i64(&[1], &[1]).unwrap();
            for a in [1i64, 7, 9] {
                let n = nodo("Cast", Some(a));
                let r = CastRapido { a, fb: refe(&n) };
                for x in [&xi, &xf] {
                    if a == 1 && x.dtype() == DType::F32 {
                        continue;
                    }
                    let (p, q) = (r.ejecutar(&[Some(x)]).unwrap(), refe(&n).ejecutar(&[Some(x)]).unwrap());
                    assert_eq!((p[0].dtype(), p[0].forma()), (q[0].dtype(), q[0].forma()));
                    if p[0].dtype() == DType::F32 {
                        assert_eq!(p[0].f32s().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), q[0].f32s().iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                    } else {
                        assert_eq!(p[0].i64s(), q[0].i64s(), "Cast a={a} len={len}");
                    }
                }
            }
            let n = nodo("Not", None);
            let (p, q) = (NotRapido { fb: refe(&n) }.ejecutar(&[Some(&xi)]).unwrap(), refe(&n).ejecutar(&[Some(&xi)]).unwrap());
            assert_eq!(p[0].i64s(), q[0].i64s());
            let n = nodo("Equal", None);
            let r = EqualRapido { fb: refe(&n) };
            for (a, b) in [(&xi, &yi), (&xi, &esc), (&esc, &yi)] {
                let (p, q) = (r.ejecutar(&[Some(a), Some(b)]).unwrap(), refe(&n).ejecutar(&[Some(a), Some(b)]).unwrap());
                assert_eq!(p[0].forma(), q[0].forma());
                assert_eq!(p[0].i64s(), q[0].i64s(), "Equal len={len}");
            }
            let ne = nodo("Equal", None);
            let re = EqualRapido { fb: refe(&ne) };
            let ef0 = Tensor::desde_f32(&[1], &[0.0]).unwrap();
            for (a, b) in [(&xf, &yf), (&xf, &ef0), (&ef0, &yf), (&xf, &xf)] {
                let (p, q) = (re.ejecutar(&[Some(a), Some(b)]).unwrap(), refe(&ne).ejecutar(&[Some(a), Some(b)]).unwrap());
                assert_eq!(p[0].forma(), q[0].forma());
                assert_eq!(p[0].i64s(), q[0].i64s(), "Equal f32 len={len}");
            }
            let n = nodo("Where", None);
            let r = WhereRapido { fb: refe(&n) };
            let c = Tensor::desde_i64(&[len], &enteros(len, 1)).unwrap();
            let ef = Tensor::desde_f32(&[1], &[3.5]).unwrap();
            for ins in [[&c, &xf, &yf], [&c, &xf, &ef], [&esc, &xf, &yf], [&c, &xi, &yi], [&c, &esc, &yi]] {
                let v: Vec<Option<&Tensor>> = ins.iter().map(|t| Some(*t)).collect();
                let (p, q) = (r.ejecutar(&v).unwrap(), refe(&n).ejecutar(&v).unwrap());
                assert_eq!((p[0].dtype(), p[0].forma()), (q[0].dtype(), q[0].forma()));
                if p[0].dtype() == DType::F32 {
                    assert_eq!(p[0].f32s().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), q[0].f32s().iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                } else {
                    assert_eq!(p[0].i64s(), q[0].i64s());
                }
            }
        }
    }

    #[test]
    fn con_difusion_o_tipos_raros_caen_a_la_referencia() {
        let refe = |n: &Nodo| Registro::referencia().crear(n).unwrap();
        let n = nodo("Equal", None);
        let r = EqualRapido { fb: refe(&n) };
        let a = Tensor::desde_i64(&[3, 1], &[1, 2, 3]).unwrap();
        let b = Tensor::desde_i64(&[1, 4], &[1, 2, 3, 4]).unwrap();
        assert_eq!(r.ejecutar(&[Some(&a), Some(&b)]).unwrap()[0].i64s(), refe(&n).ejecutar(&[Some(&a), Some(&b)]).unwrap()[0].i64s());
        let n = nodo("Where", None);
        let r = WhereRapido { fb: refe(&n) };
        let c = Tensor::desde_i64(&[3, 1], &[1, 0, 1]).unwrap();
        let x = Tensor::desde_f32(&[1, 4], &[1., 2., 3., 4.]).unwrap();
        let y = Tensor::desde_f32(&[3, 4], &[0.5; 12]).unwrap();
        let (p, q) = (r.ejecutar(&[Some(&c), Some(&x), Some(&y)]).unwrap(), refe(&n).ejecutar(&[Some(&c), Some(&x), Some(&y)]).unwrap());
        assert_eq!(p[0].f32s(), q[0].f32s());
        let n = nodo("Cast", Some(2));
        let r = CastRapido { a: 2, fb: refe(&n) };
        let x = Tensor::desde_i64(&[3], &[-1, 300, 5]).unwrap();
        assert_eq!(r.ejecutar(&[Some(&x)]).unwrap()[0].i64s(), refe(&n).ejecutar(&[Some(&x)]).unwrap()[0].i64s());
    }
}

#[cfg(test)]
mod banco_o19 {
    use super::*;
    use ir::{Nodo, Op, OpGeneral};
    use ops_ref::Registro;

    fn nodo(tipo: &'static str, a: Option<i64>) -> Nodo {
        let atribs = a.map(|v| vec![("to".to_string(), ir::Atrib::Int(v))]).unwrap_or_default();
        Nodo { nombre: "n".into(), dominio: String::new(), opset: 14, op: Op::General(OpGeneral { tipo, atribs }), entradas: vec![], salidas: vec![] }
    }

    fn medir(nombre: &str, f: impl Fn()) {
        for _ in 0..20 { f(); }
        let c0 = rutinas::pool::contadores();
        let mut v = Vec::new();
        for _ in 0..200 {
            let t = std::time::Instant::now();
            f();
            v.push(t.elapsed().as_secs_f64() * 1e6);
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let c1 = rutinas::pool::contadores();
        println!("{nombre}: mediana {:.1} us, pool {:.2} llamadas/corrida", v[100], (c1.0 - c0.0) as f64 / 200.0);
    }

    #[test]
    #[ignore]
    fn banco_mascaras() {
        let refe = |n: &Nodo| Registro::referencia().crear(n).unwrap();
        let n = 64 * 64 * 64;
        let x = Tensor::desde_f32(&[64, 64, 64], &(0..n).map(|i| (i % 5) as f32 - 2.0).collect::<Vec<_>>()).unwrap();
        let cero = Tensor::desde_f32(&[], &[0.0]).unwrap();
        let m100 = Tensor::desde_f32(&[], &[-100.0]).unwrap();
        let b = Tensor::desde_i64(&[64, 64, 64], &(0..n as i64).map(|i| i % 2).collect::<Vec<_>>()).unwrap();
        let ne = nodo("Equal", None);
        let ref_eq = refe(&ne);
        medir("Equal f32 ref", || { ref_eq.ejecutar(&[Some(&x), Some(&cero)]).unwrap(); });
        let ra = EqualRapido { fb: refe(&ne) };
        medir("Equal f32 rapido", || { ra.ejecutar(&[Some(&x), Some(&cero)]).unwrap(); });
        let nw = nodo("Where", None);
        let w = WhereRapido { fb: refe(&nw) };
        medir("Where i64,f32esc,f32", || { w.ejecutar(&[Some(&b), Some(&m100), Some(&x)]).unwrap(); });
        let nc = nodo("Cast", Some(9));
        let c = CastRapido { a: 9, fb: refe(&nc) };
        medir("Cast->bool i64", || { c.ejecutar(&[Some(&b)]).unwrap(); });
        let nn = nodo("Not", None);
        let nt = NotRapido { fb: refe(&nn) };
        medir("Not i64", || { nt.ejecutar(&[Some(&b)]).unwrap(); });
        medir("alloc ceros_i64 262144", || { let _ = Tensor::ceros_i64(&[64, 64, 64]).unwrap(); });
        medir("alloc sin_iniciar_f32", || { let _ = Tensor::sin_iniciar_f32(&[64, 64, 64]).unwrap(); });
    }
}
