use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use nucleo::{DType, Tensor};

/// Operaciones aritméticas con una constante que una dimensión simbólica puede acumular.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpDim {
    Suma,
    Mul,
    /// División entera hacia abajo (la divisoria es positiva).
    DivPiso,
}

/// Dimensión de un tensor: fija, un símbolo (`DynamicDimension.0`), una expresión simple sobre un símbolo
/// (por ejemplo `(W - 1) / 2 + 1`) o desconocida.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Dim {
    Fijo(usize),
    Simbolo(String),
    Expr(Box<Dim>, OpDim, i64),
    Desconocida,
}

impl Dim {
    pub fn fijo(&self) -> Option<usize> {
        match self {
            Dim::Fijo(n) => Some(*n),
            _ => None,
        }
    }

    /// Entero con signo como valor de un vector de forma (los negativos, como -1 de Reshape, se codifican `0 + k`).
    pub fn entero(v: i64) -> Dim {
        if v >= 0 { Dim::Fijo(v as usize) } else { Dim::Expr(Box::new(Dim::Fijo(0)), OpDim::Suma, v) }
    }

    /// Inversa de [`Dim::entero`].
    pub fn como_i64(&self) -> Option<i64> {
        match self {
            Dim::Fijo(n) => i64::try_from(*n).ok(),
            Dim::Expr(b, OpDim::Suma, k) if **b == Dim::Fijo(0) => Some(*k),
            _ => None,
        }
    }

    pub fn es_fijo(&self) -> bool {
        matches!(self, Dim::Fijo(_))
    }

    fn con(self, op: OpDim, k: i64) -> Dim {
        match (self, op) {
            (Dim::Desconocida, _) => Dim::Desconocida,
            // las dimensiones vienen del modelo (hostil); una suma o un producto que desborda da `Desconocida`
            (Dim::Fijo(n), OpDim::Suma) => match i64::try_from(n).ok().and_then(|n| n.checked_add(k)) {
                Some(v) if v >= 0 => Dim::Fijo(v as usize),
                _ => Dim::Desconocida,
            },
            (Dim::Fijo(n), OpDim::Mul) => {
                let v = i64::try_from(n).ok().and_then(|n| n.checked_mul(k));
                match v {
                    Some(v) if v >= 0 => Dim::Fijo(v as usize),
                    _ => Dim::Desconocida,
                }
            }
            (Dim::Fijo(n), OpDim::DivPiso) => {
                if k > 0 { Dim::Fijo(n / k as usize) } else { Dim::Desconocida }
            }
            (d, OpDim::Suma) if k == 0 => d,
            (d, OpDim::Mul) if k == 1 => d,
            (d, OpDim::DivPiso) if k == 1 => d,
            (Dim::Expr(b, OpDim::Suma, a), OpDim::Suma) => match a.checked_add(k) {
                Some(s) => (*b).con(OpDim::Suma, s),
                None => Dim::Desconocida,
            },
            (Dim::Expr(b, OpDim::Mul, a), OpDim::Mul) => match a.checked_mul(k) {
                Some(p) => (*b).con(OpDim::Mul, p),
                None => Dim::Desconocida,
            },
            (d, op) => Dim::Expr(Box::new(d), op, k),
        }
    }

    pub fn suma(self, k: i64) -> Dim {
        self.con(OpDim::Suma, k)
    }
    pub fn mul(self, k: i64) -> Dim {
        self.con(OpDim::Mul, k)
    }
    pub fn div_piso(self, k: i64) -> Dim {
        self.con(OpDim::DivPiso, k)
    }

    /// Suma de dos dimensiones; solo es simbólica si una de ellas es fija.
    pub fn mas(&self, otra: &Dim) -> Dim {
        match (self, otra) {
            (Dim::Fijo(a), d) | (d, Dim::Fijo(a)) => match i64::try_from(*a) {
                Ok(a) => d.clone().suma(a),
                Err(_) => Dim::Desconocida,
            },
            _ => Dim::Desconocida,
        }
    }

    /// Producto de dos dimensiones; simbólico solo si una es fija.
    pub fn por(&self, otra: &Dim) -> Dim {
        match (self, otra) {
            (Dim::Fijo(a), d) | (d, Dim::Fijo(a)) => match i64::try_from(*a) {
                Ok(a) => d.clone().mul(a),
                Err(_) => Dim::Desconocida,
            },
            _ => Dim::Desconocida,
        }
    }

    /// Valor concreto dados los valores de los símbolos.
    pub fn evaluar(&self, simbolos: &HashMap<String, usize>) -> Option<usize> {
        match self {
            Dim::Fijo(n) => Some(*n),
            Dim::Simbolo(s) => simbolos.get(s).copied(),
            Dim::Desconocida => None,
            Dim::Expr(b, op, k) => {
                let v = i64::try_from(b.evaluar(simbolos)?).ok()?;
                let r = match op {
                    OpDim::Suma => v.checked_add(*k)?,
                    OpDim::Mul => v.checked_mul(*k)?,
                    OpDim::DivPiso => v.checked_div(*k)?,
                };
                usize::try_from(r).ok()
            }
        }
    }
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Dim::Fijo(n) => write!(f, "{n}"),
            Dim::Simbolo(s) => write!(f, "{s}"),
            Dim::Desconocida => write!(f, "?"),
            Dim::Expr(b, OpDim::Suma, k) => write!(f, "({b}{k:+})"),
            Dim::Expr(b, OpDim::Mul, k) => write!(f, "({b}*{k})"),
            Dim::Expr(b, OpDim::DivPiso, k) => write!(f, "({b}/{k})"),
        }
    }
}

pub fn formato_forma(f: &[Dim]) -> String {
    let v: Vec<String> = f.iter().map(|d| d.to_string()).collect();
    format!("[{}]", v.join(", "))
}

pub fn forma_fija(f: &[usize]) -> Vec<Dim> {
    f.iter().map(|&n| Dim::Fijo(n)).collect()
}

/// Lo que se sabe de un tensor al inferir formas.
#[derive(Debug, Clone)]
pub struct InfoTensor {
    pub dtype: DType,
    /// `None`: ni el rango se conoce.
    pub forma: Option<Vec<Dim>>,
    /// Si es un vector entero pequeño (típicamente una forma), sus valores simbólicos.
    pub valor: Option<Vec<Dim>>,
    /// Si es constante, el tensor.
    pub constante: Option<Arc<Tensor>>,
}

impl InfoTensor {
    pub fn nuevo(dtype: DType, forma: Vec<Dim>) -> InfoTensor {
        InfoTensor { dtype, forma: Some(forma), valor: None, constante: None }
    }

    pub fn desconocido(dtype: DType) -> InfoTensor {
        InfoTensor { dtype, forma: None, valor: None, constante: None }
    }

    pub fn con_valor(mut self, v: Option<Vec<Dim>>) -> InfoTensor {
        self.valor = v;
        self
    }

    pub fn desde_constante(t: Arc<Tensor>) -> InfoTensor {
        let valor = if t.dtype() == DType::I64 && t.rango() <= 1 && t.len() <= 64 {
            Some(t.i64s().iter().map(|&x| Dim::entero(x)).collect())
        } else {
            None
        };
        InfoTensor { dtype: t.dtype(), forma: Some(forma_fija(t.forma())), valor, constante: Some(t) }
    }

    pub fn rango(&self) -> Option<usize> {
        self.forma.as_ref().map(|f| f.len())
    }
}

#[cfg(test)]
mod pruebas {
    #[test]
    fn aritmetica_que_desborda_da_desconocida() {
        use super::Dim;
        assert_eq!(Dim::Fijo(usize::MAX).suma(1), Dim::Desconocida);
        assert_eq!(Dim::Fijo(i64::MAX as usize).suma(1), Dim::Desconocida);
        assert_eq!(Dim::Fijo(1 << 62).mul(4), Dim::Desconocida);
        assert_eq!(Dim::Fijo(usize::MAX).mul(1), Dim::Desconocida);
        let s = Dim::Simbolo("W".into());
        assert_eq!(s.clone().suma(i64::MAX).suma(1), Dim::Desconocida);
        assert_eq!(s.clone().mul(i64::MAX).mul(2), Dim::Desconocida);
        assert_eq!(Dim::Fijo(usize::MAX).mas(&s), Dim::Desconocida);
        assert_eq!(Dim::Fijo(usize::MAX).como_i64(), None);
        let e = Dim::Simbolo("W".into()).suma(-1);
        let mut v = std::collections::HashMap::new();
        v.insert("W".to_string(), usize::MAX);
        assert_eq!(e.evaluar(&v), None);
        assert_eq!(Dim::Fijo(5).suma(-2), Dim::Fijo(3));
    }

    use super::*;

    #[test]
    fn aritmetica_simbolica_y_evaluacion() {
        let w = Dim::Simbolo("W".into());
        let salida = w.clone().suma(-1).div_piso(2).suma(1);
        let mut m = HashMap::new();
        m.insert("W".to_string(), 320usize);
        assert_eq!(salida.evaluar(&m), Some(160));
        assert_eq!(Dim::Fijo(7).suma(3).mul(2).div_piso(4), Dim::Fijo(5));
        assert_eq!(w.clone().suma(2).suma(3), Dim::Expr(Box::new(w.clone()), OpDim::Suma, 5));
        assert_eq!(w.por(&Dim::Simbolo("H".into())), Dim::Desconocida);
        assert_eq!(Dim::Fijo(3).suma(-5), Dim::Desconocida);
    }
}
