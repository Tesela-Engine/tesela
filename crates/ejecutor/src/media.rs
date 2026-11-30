//! Media espacial (GlobalAveragePool y ReduceMean sobre los ejes 2 y 3 de un tensor 4D f32) y media del último eje de un
//! tensor f32 de cualquier rango (el LayerNorm de los transformers), por plano o fila y con hilos.
//! Cada plano se suma en bloques de 256 valores con 16 acumuladores f32 y los bloques se juntan en f64.
use nucleo::{DType, Resultado, Tensor};
use ops_ref::Operacion;

pub struct MediaEspacial {
    /// `None` = GlobalAveragePool; `Some` = ReduceMean con los ejes del atributo (o de la segunda entrada si `desde_entrada`).
    pub reduce: Option<ReduceMeanAtrib>,
    pub hilos: usize,
    pub fb: Box<dyn Operacion>,
}

pub struct ReduceMeanAtrib {
    pub ejes: Option<Vec<i64>>,
    pub mantener: bool,
}

fn suma_plano(p: &[f32]) -> f64 {
    let mut total = 0f64;
    for bloque in p.chunks(256) {
        let mut acc = [0f32; 16];
        let mut trozos = bloque.chunks_exact(16);
        for t in &mut trozos {
            for (a, &v) in acc.iter_mut().zip(t) {
                *a += v;
            }
        }
        let mut s: f32 = acc.iter().sum();
        for &v in trozos.remainder() {
            s += v;
        }
        total += s as f64;
    }
    total
}

const BLOQUE_MEDIO: usize = 512;

/// Media sobre un eje intermedio de x[fuera, c, dentro]: llena `o` (la salida plana [fuera, dentro] desde `f0`). Cada salida
/// suma sus `c` valores en f64 en orden y divide en f64, igual que la referencia.
fn media_eje_medio(x: &[f32], c: usize, dentro: usize, f0: usize, o: &mut [f32]) {
    let divisor = c as f64;
    let mut f = f0;
    let fin = f0 + o.len();
    while f < fin {
        let (fu, i) = (f / dentro, f % dentro);
        let n = (dentro - i).min(fin - f).min(BLOQUE_MEDIO);
        let mut acc = [0f64; BLOQUE_MEDIO];
        let acc = &mut acc[..n];
        for ch in 0..c {
            let fila = &x[(fu * c + ch) * dentro + i..][..n];
            for (a, &v) in acc.iter_mut().zip(fila) {
                *a += v as f64;
            }
        }
        for (d, &a) in o[f - f0..][..n].iter_mut().zip(acc.iter()) {
            *d = (a / divisor) as f32;
        }
        f += n;
    }
}

impl Operacion for MediaEspacial {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let Some(x) = e.first().copied().flatten() else { return self.fb.ejecutar(e) };
        let rango = x.rango();
        if x.dtype() != DType::F32 || rango == 0 || x.len() == 0 || x.layout() != nucleo::Layout::Nchw {
            return self.fb.ejecutar(e);
        }
        let f = x.forma();
        // (planos, valores por plano, forma de salida)
        let mut medio: Option<(usize, usize, usize)> = None;
        let (planos, hw, forma) = match &self.reduce {
            None => {
                if rango != 4 {
                    return self.fb.ejecutar(e);
                }
                (f[0] * f[1], f[2] * f[3], vec![f[0], f[1], 1, 1])
            }
            Some(r) => {
                let ejes: Option<Vec<i64>> = match (&r.ejes, e.get(1).copied().flatten()) {
                    (Some(v), _) => Some(v.clone()),
                    (None, Some(t)) => match t.exigir_i64() {
                        Ok(v) => Some(v.to_vec()),
                        Err(_) => return self.fb.ejecutar(e),
                    },
                    _ => None,
                };
                let Some(mut v) = ejes else { return self.fb.ejecutar(e) };
                v.iter_mut().for_each(|a| {
                    if *a < 0 {
                        *a += rango as i64
                    }
                });
                v.sort_unstable();
                v.dedup();
                if rango == 4 && v == [2, 3] {
                    let forma = if r.mantener { vec![f[0], f[1], 1, 1] } else { vec![f[0], f[1]] };
                    (f[0] * f[1], f[2] * f[3], forma)
                } else if v == [rango as i64 - 1] {
                    let mut forma = f.to_vec();
                    if r.mantener {
                        forma[rango - 1] = 1;
                    } else {
                        forma.pop();
                    }
                    (x.len() / f[rango - 1], f[rango - 1], forma)
                } else if v.len() == 1 && v[0] >= 0 && (v[0] as usize) + 1 < rango {
                    // Un solo eje que no es el último (el LayerNorm «canales primero» de ConvNeXt): se suma en f64 en el orden
                    // del eje, como la referencia, así que da los mismos bits.
                    let a = v[0] as usize;
                    let (fuera, c, dentro) = (f[..a].iter().product::<usize>(), f[a], f[a + 1..].iter().product::<usize>());
                    medio = Some((fuera, c, dentro));
                    let mut forma = f.to_vec();
                    if r.mantener {
                        forma[a] = 1;
                    } else {
                        forma.remove(a);
                    }
                    (0, 0, forma)
                } else {
                    return self.fb.ejecutar(e);
                }
            }
        };
        let mut out = Tensor::sin_iniciar_f32(&forma)?;
        let xs = x.f32s();
        if let Some((_, c, dentro)) = medio {
            let o = out.f32s_mut();
            if self.hilos <= 1 || x.len() < (1 << 18) {
                media_eje_medio(xs, c, dentro, 0, o);
            } else {
                let por = o.len().div_ceil(self.hilos * 4).max(1);
                let trozos: Vec<(usize, &mut [f32])> = o.chunks_mut(por).enumerate().map(|(i, t)| (i * por, t)).rev().collect();
                let np = self.hilos.min(trozos.len());
                let cola = std::sync::Mutex::new(trozos);
                rutinas::pool::en_paralelo(np, &|| {
                    while let Some((f0, t)) = cola.lock().ok().and_then(|mut q| q.pop()) {
                        media_eje_medio(xs, c, dentro, f0, t);
                    }
                });
            }
            return Ok(vec![out]);
        }
        let inv = 1.0 / hw as f64;
        let o = out.f32s_mut();
        if self.hilos <= 1 || planos * hw < (1 << 18) || planos < 2 {
            for (k, v) in o.iter_mut().enumerate() {
                *v = (suma_plano(&xs[k * hw..][..hw]) * inv) as f32;
            }
        } else {
            let por = planos.div_ceil(self.hilos * 2).max(1);
            let trozos: Vec<(usize, &mut [f32])> = o.chunks_mut(por).enumerate().map(|(i, c)| (i * por, c)).rev().collect();
            let np = self.hilos.min(trozos.len());
            let cola = std::sync::Mutex::new(trozos);
            rutinas::pool::en_paralelo(np, &|| {
                while let Some((p0, c)) = cola.lock().ok().and_then(|mut q| q.pop()) {
                    for (j, v) in c.iter_mut().enumerate() {
                        *v = (suma_plano(&xs[(p0 + j) * hw..][..hw]) * inv) as f32;
                    }
                }
            });
        }
        Ok(vec![out])
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use ir::Op;

    #[test]
    fn coincide_con_la_referencia() {
        let mut s: u64 = 0x1234_5678_9ABC_DEF1;
        let mut al = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f32 / (1u64 << 53) as f32) * 2.0 - 0.3
        };
        for &(n, c, h, w) in &[(1usize, 32usize, 160usize, 160usize), (2, 3, 7, 9), (1, 1, 1, 1), (1, 64, 40, 40)] {
            let xd: Vec<f32> = (0..n * c * h * w).map(|_| al()).collect();
            let x = Tensor::desde_f32(&[n, c, h, w], &xd).unwrap();
            for mantener in [true, false] {
                let op = Op::ReduceMean { ejes: Some(vec![2, 3]), mantener_dims: mantener, noop_si_vacio: false };
                let nodo = ir::Nodo { nombre: "t".into(), dominio: String::new(), opset: 13, op, entradas: vec![], salidas: vec![] };
                let esperado = ops_ref::Registro::referencia().crear(&nodo).unwrap().ejecutar(&[Some(&x)]).unwrap().remove(0);
                for hilos in [1usize, 4] {
                    let fb = ops_ref::Registro::referencia().crear(&nodo).unwrap();
                    let m = MediaEspacial { reduce: Some(ReduceMeanAtrib { ejes: Some(vec![-2, -1]), mantener }), hilos, fb };
                    let y = m.ejecutar(&[Some(&x)]).unwrap().remove(0);
                    assert_eq!(y.forma(), esperado.forma());
                    let err = y.f32s().iter().zip(esperado.f32s()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    assert!(err < 1e-6, "{n}x{c}x{h}x{w}: {err}");
                }
            }
            let nodo = ir::Nodo { nombre: "t".into(), dominio: String::new(), opset: 13, op: Op::GlobalAveragePool, entradas: vec![], salidas: vec![] };
            let esperado = ops_ref::Registro::referencia().crear(&nodo).unwrap().ejecutar(&[Some(&x)]).unwrap().remove(0);
            let fb = ops_ref::Registro::referencia().crear(&nodo).unwrap();
            let y = MediaEspacial { reduce: None, hilos: 4, fb }.ejecutar(&[Some(&x)]).unwrap().remove(0);
            assert_eq!(y.forma(), esperado.forma());
            let err = y.f32s().iter().zip(esperado.f32s()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(err < 1e-6, "gap {err}");
        }
    }

    /// Eje intermedio: mismos bits que la referencia, con bordes (c = 1, dentro = 1, dentro no múltiplo del bloque,
    /// ejes negativos, sin mantener) y con 1 y 4 hilos (el tamaño grande entra por la ruta paralela).
    #[test]
    fn eje_intermedio_da_los_mismos_bits_que_la_referencia() {
        let mut s: u64 = 0x0BAD_CAFE_1234_5678;
        let mut al = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f32 / (1u64 << 53) as f32) * 200.0 - 70.0
        };
        let casos: &[(&[usize], i64)] =
            &[(&[1, 96, 56, 56], 1), (&[2, 3, 5, 7], 1), (&[2, 3, 5, 7], -3), (&[1, 1, 9], 1), (&[4, 7, 1], 1), (&[3, 5, 511], 1), (&[2, 6, 513], -2), (&[5, 4, 3, 2], 2), (&[1, 2, 1025], 0)];
        for &(forma, eje) in casos {
            let n: usize = forma.iter().product();
            let xd: Vec<f32> = (0..n).map(|_| al()).collect();
            let x = Tensor::desde_f32(forma, &xd).unwrap();
            for mantener in [true, false] {
                let op = Op::ReduceMean { ejes: Some(vec![eje]), mantener_dims: mantener, noop_si_vacio: false };
                let nodo = ir::Nodo { nombre: "t".into(), dominio: String::new(), opset: 13, op, entradas: vec![], salidas: vec![] };
                let esperado = ops_ref::Registro::referencia().crear(&nodo).unwrap().ejecutar(&[Some(&x)]).unwrap().remove(0);
                for hilos in [1usize, 4] {
                    let fb = ops_ref::Registro::referencia().crear(&nodo).unwrap();
                    let m = MediaEspacial { reduce: Some(ReduceMeanAtrib { ejes: Some(vec![eje]), mantener }), hilos, fb };
                    let y = m.ejecutar(&[Some(&x)]).unwrap().remove(0);
                    assert_eq!(y.forma(), esperado.forma(), "{forma:?} eje {eje}");
                    let iguales = y.f32s().iter().zip(esperado.f32s()).all(|(a, b)| a.to_bits() == b.to_bits());
                    assert!(iguales, "{forma:?} eje {eje} hilos {hilos}");
                }
            }
        }
        // ejes fuera de rango: la referencia decide el error
        let x = Tensor::desde_f32(&[2, 3, 4], &[0.0; 24]).unwrap();
        let op = Op::ReduceMean { ejes: Some(vec![-7]), mantener_dims: true, noop_si_vacio: false };
        let nodo = ir::Nodo { nombre: "t".into(), dominio: String::new(), opset: 13, op, entradas: vec![], salidas: vec![] };
        let fb = ops_ref::Registro::referencia().crear(&nodo).unwrap();
        let m = MediaEspacial { reduce: Some(ReduceMeanAtrib { ejes: Some(vec![-7]), mantener: true }), hilos: 1, fb };
        assert!(m.ejecutar(&[Some(&x)]).is_err());
    }

    #[test]
    fn eje_intermedio_vacio_coincide_con_la_referencia() {
        // Con el eje reducido de largo 0 el divisor es 0; con otra dimensión en 0 no hay nada que recorrer.
        for (forma, eje) in [(&[2usize, 0, 3][..], 1i64), (&[0, 2, 3][..], 1), (&[2, 3, 0][..], 1), (&[2, 0, 3, 4][..], 1)] {
            let x = Tensor::desde_f32(forma, &[]).unwrap();
            for mantener in [true, false] {
                let op = Op::ReduceMean { ejes: Some(vec![eje]), mantener_dims: mantener, noop_si_vacio: false };
                let nodo = ir::Nodo { nombre: "t".into(), dominio: String::new(), opset: 13, op, entradas: vec![], salidas: vec![] };
                let esperado = ops_ref::Registro::referencia().crear(&nodo).unwrap().ejecutar(&[Some(&x)]);
                let fb = ops_ref::Registro::referencia().crear(&nodo).unwrap();
                let m = MediaEspacial { reduce: Some(ReduceMeanAtrib { ejes: Some(vec![eje]), mantener }), hilos: 1, fb };
                match (m.ejecutar(&[Some(&x)]), esperado) {
                    (Ok(mut a), Ok(mut b)) => {
                        let (a, b) = (a.remove(0), b.remove(0));
                        assert_eq!(a.forma(), b.forma(), "{forma:?}");
                        assert!(a.f32s().iter().zip(b.f32s()).all(|(u, v)| u.to_bits() == v.to_bits()), "{forma:?}");
                    }
                    (Err(_), Err(_)) => {}
                    (a, b) => panic!("{forma:?}: rápida {:?}, referencia {:?}", a.is_ok(), b.is_ok()),
                }
            }
        }
    }

    #[test]
    fn ultimo_eje_de_cualquier_rango_coincide_con_la_referencia() {
        let mut s: u64 = 0xDEAD_BEEF_1234_5678;
        let mut al = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f32 / (1u64 << 53) as f32) * 4.0 - 1.0
        };
        for forma in [vec![1usize, 197, 192], vec![2, 3, 5, 17], vec![9], vec![4, 768], vec![2, 300, 1100]] {
            let n: usize = forma.iter().product();
            let x = Tensor::desde_f32(&forma, &(0..n).map(|_| al()).collect::<Vec<_>>()).unwrap();
            for mantener in [true, false] {
                for eje in [-1i64, forma.len() as i64 - 1] {
                    let op = Op::ReduceMean { ejes: Some(vec![eje]), mantener_dims: mantener, noop_si_vacio: false };
                    let nodo = ir::Nodo { nombre: "t".into(), dominio: String::new(), opset: 13, op, entradas: vec![], salidas: vec![] };
                    let esperado = ops_ref::Registro::referencia().crear(&nodo).unwrap().ejecutar(&[Some(&x)]).unwrap().remove(0);
                    for hilos in [1usize, 4] {
                        let fb = ops_ref::Registro::referencia().crear(&nodo).unwrap();
                        let m = MediaEspacial { reduce: Some(ReduceMeanAtrib { ejes: Some(vec![eje]), mantener }), hilos, fb };
                        let y = m.ejecutar(&[Some(&x)]).unwrap().remove(0);
                        assert_eq!(y.forma(), esperado.forma(), "{forma:?}");
                        let err = y.f32s().iter().zip(esperado.f32s()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                        assert!(err < 1e-6, "{forma:?}: {err}");
                    }
                }
            }
        }
    }
}
