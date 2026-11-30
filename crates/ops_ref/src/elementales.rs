//! Operaciones elemento a elemento: unarias, binarias con transmisión y BatchNormalization (inferencia).

use ir::{InfoTensor, Nodo, Op};
use nucleo::{DType, Resultado, Tensor};

use crate::registro::{Operacion, Registro};
use crate::util::*;

pub(crate) fn registrar(r: &mut Registro) {
    r.registrar("", "Add", 7, |_| Ok(Box::new(Binaria::new("Add", |a, b| a + b, Some(|a, b| a.wrapping_add(b))))));
    r.registrar("", "Sub", 7, |_| Ok(Box::new(Binaria::new("Sub", |a, b| a - b, Some(|a, b| a.wrapping_sub(b))))));
    r.registrar("", "Mul", 7, |_| Ok(Box::new(Binaria::new("Mul", |a, b| a * b, Some(|a, b| a.wrapping_mul(b))))));
    r.registrar("", "Div", 7, |_| {
        Ok(Box::new(Binaria::new("Div", |a, b| a / b, Some(|a, b| if b == 0 { 0 } else { a.wrapping_div(b) }))))
    });
    r.registrar("", "Relu", 6, |_| Ok(Box::new(Unaria::nueva("Relu", |x| if x > 0.0 { x } else { 0.0 }))));
    r.registrar("", "Sigmoid", 6, |_| Ok(Box::new(Unaria::nueva("Sigmoid", |x| (1.0 / (1.0 + (-(x as f64)).exp())) as f32))));
    r.registrar("", "Sqrt", 6, |_| Ok(Box::new(Unaria::nueva("Sqrt", f32::sqrt))));
    r.registrar("", "Erf", 9, |_| Ok(Box::new(Unaria::nueva("Erf", |x| erf(x as f64) as f32))));
    r.registrar("", "HardSwish", 14, |_| {
        Ok(Box::new(Unaria::nueva("HardSwish", |x| x * (x * (1.0f32 / 6.0) + 0.5).clamp(0.0, 1.0))))
    });
    r.registrar("", "HardSigmoid", 6, |n: &Nodo| match n.op {
        Op::HardSigmoid { alfa, beta } => {
            Ok(Box::new(Unaria { nombre: "HardSigmoid", f: Box::new(move |x| (alfa * x + beta).clamp(0.0, 1.0)) }))
        }
        _ => Err(grafo("HardSigmoid mal formada")),
    });
    r.registrar("", "BatchNormalization", 7, |n: &Nodo| match n.op {
        Op::BatchNormalization { epsilon } => Ok(Box::new(BatchNorm { epsilon })),
        _ => Err(grafo("BatchNormalization mal formada")),
    });
}

/// Función de error con error relativo < 1e-12 (serie de Taylor hasta |x| = 4; fuera de ahí vale ±1 a 1.5e-8).
pub(crate) fn erf(x: f64) -> f64 {
    let a = x.abs();
    if a >= 4.0 {
        return x.signum();
    }
    let x2 = x * x;
    let mut termino = x;
    let mut suma = x;
    let mut n = 0.0f64;
    loop {
        n += 1.0;
        termino *= -x2 / n;
        let t = termino / (2.0 * n + 1.0);
        suma += t;
        if t.abs() < 1e-17 * suma.abs().max(1e-300) || n > 200.0 {
            break;
        }
    }
    suma * 2.0 / std::f64::consts::PI.sqrt()
}

struct Unaria {
    nombre: &'static str,
    f: Box<dyn Fn(f32) -> f32 + Send + Sync>,
}

impl Unaria {
    fn nueva(nombre: &'static str, f: impl Fn(f32) -> f32 + Send + Sync + 'static) -> Unaria {
        Unaria { nombre, f: Box::new(f) }
    }
}

impl Operacion for Unaria {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        aridad(self.nombre, e.len(), 1, 1)?;
        let x = info(e, 0, self.nombre)?;
        Ok(vec![InfoTensor { dtype: x.dtype, forma: x.forma.clone(), valor: None, constante: None }])
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = entrada(e, 0, self.nombre)?;
        let x_ = x.exigir_f32()?;
        let datos: crate::util::Lista<f32> = crate::general::mapear(x_.len(), |i| (self.f)(x_[i]))?;
        Ok(vec![Tensor::desde_f32(x.forma(), &datos)?])
    }
}

struct Binaria {
    nombre: &'static str,
    f: fn(f32, f32) -> f32,
    g: Option<fn(i64, i64) -> i64>,
}

impl Binaria {
    fn new(nombre: &'static str, f: fn(f32, f32) -> f32, g: Option<fn(i64, i64) -> i64>) -> Binaria {
        Binaria { nombre, f, g }
    }
}

impl Operacion for Binaria {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        aridad(self.nombre, e.len(), 2, 2)?;
        let (a, b) = (info(e, 0, self.nombre)?, info(e, 1, self.nombre)?);
        if a.dtype != b.dtype {
            return Err(grafo(format!("{}: tipos distintos {:?} y {:?}", self.nombre, a.dtype, b.dtype)));
        }
        let forma = match (&a.forma, &b.forma) {
            (Some(x), Some(y)) => Some(dims_broadcast(x, y)),
            _ => None,
        };
        Ok(vec![InfoTensor { dtype: a.dtype, forma, valor: None, constante: None }])
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let (a, b) = (entrada(e, 0, self.nombre)?, entrada(e, 1, self.nombre)?);
        if a.dtype() != b.dtype() {
            return Err(ejec(format!("{}: tipos distintos", self.nombre)));
        }
        let forma = forma_broadcast(a.forma(), b.forma())?;
        let (sa, sb) = (strides_transmitidos(a.forma(), &forma), strides_transmitidos(b.forma(), &forma));
        match a.dtype() {
            DType::F32 => {
                let (da, db) = (a.f32s(), b.f32s());
                let mut out = Tensor::ceros_f32(&forma)?;
                let o = out.f32s_mut();
                if a.forma() == b.forma() {
                    for i in 0..o.len() {
                        o[i] = (self.f)(da[i], db[i]);
                    }
                } else {
                    recorrer2(&forma, &sa, &sb, |i, ia, ib| o[i] = (self.f)(da[ia], db[ib]));
                }
                Ok(vec![out])
            }
            DType::I64 => {
                let g = self.g.ok_or_else(|| ejec(format!("{} no admite i64", self.nombre)))?;
                let (da, db) = (a.i64s(), b.i64s());
                let mut out = Tensor::ceros_i64(&forma)?;
                let o = out.i64s_mut();
                recorrer2(&forma, &sa, &sb, |i, ia, ib| o[i] = g(da[ia], db[ib]));
                Ok(vec![out])
            }
            t => Err(ejec(format!("{} no soporta {t:?}", self.nombre))),
        }
    }
}

struct BatchNorm {
    epsilon: f32,
}

impl Operacion for BatchNorm {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        aridad("BatchNormalization", e.len(), 5, 5)?;
        let x = info(e, 0, "BatchNormalization")?;
        Ok(vec![InfoTensor { dtype: x.dtype, forma: x.forma.clone(), valor: None, constante: None }])
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = entrada(e, 0, "BatchNormalization")?;
        let (escala, sesgo, media, var) = (
            entrada(e, 1, "BatchNormalization")?.exigir_f32()?,
            entrada(e, 2, "BatchNormalization")?.exigir_f32()?,
            entrada(e, 3, "BatchNormalization")?.exigir_f32()?,
            entrada(e, 4, "BatchNormalization")?.exigir_f32()?,
        );
        let f = x.forma();
        if f.len() < 2 {
            return Err(ejec("BatchNormalization necesita rango >= 2"));
        }
        let c = f[1];
        if [escala.len(), sesgo.len(), media.len(), var.len()].iter().any(|&l| l != c) {
            return Err(ejec("BatchNormalization: parámetros de largo distinto del número de canales"));
        }
        let interior: usize = f[2..].iter().product();
        let mut out = Tensor::ceros_f32(f)?;
        let (xs, o) = (x.exigir_f32()?, out.f32s_mut());
        for n in 0..f[0] {
            for ch in 0..c {
                let k = (escala[ch] as f64 / (var[ch] as f64 + self.epsilon as f64).sqrt()) as f32;
                let b = sesgo[ch] - media[ch] * k;
                let base = (n * c + ch) * interior;
                for i in 0..interior {
                    o[base + i] = xs[base + i] * k + b;
                }
            }
        }
        Ok(vec![out])
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn erf_valores_conocidos() {
        assert!((erf(0.0)).abs() < 1e-15);
        assert!((erf(1.0) - 0.8427007929497149).abs() < 1e-14);
        assert!((erf(-0.5) + 0.5204998778130465).abs() < 1e-14);
        assert!((erf(3.0) - 0.9999779095030014).abs() < 1e-13);
        assert_eq!(erf(5.0), 1.0);
    }

    #[test]
    fn suma_con_transmision() {
        let a = Tensor::desde_f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]).unwrap();
        let b = Tensor::desde_f32(&[3], &[10., 20., 30.]).unwrap();
        let r = Registro::referencia();
        let nodo = Nodo { nombre: "n".into(), dominio: String::new(), opset: 14, op: Op::Add, entradas: vec![], salidas: vec![] };
        let o = r.crear(&nodo).unwrap().ejecutar(&[Some(&a), Some(&b)]).unwrap();
        assert_eq!(o[0].f32s(), &[11., 22., 33., 14., 25., 36.]);
        let c = Tensor::desde_f32(&[2, 1], &[100., 200.]).unwrap();
        let o = r.crear(&nodo).unwrap().ejecutar(&[Some(&a), Some(&c)]).unwrap();
        assert_eq!(o[0].f32s(), &[101., 102., 103., 204., 205., 206.]);
        let mala = Tensor::desde_f32(&[4], &[0.; 4]).unwrap();
        assert!(r.crear(&nodo).unwrap().ejecutar(&[Some(&a), Some(&mala)]).is_err());
    }
}
