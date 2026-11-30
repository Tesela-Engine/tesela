//! Operaciones de forma y movimiento de datos: Reshape, Transpose, Squeeze, Unsqueeze, Slice, Shape, Gather,
//! Concat, Identity y Constant. Propagan además los «vectores de forma» simbólicos (`InfoTensor::valor`).

use std::sync::Arc;

use ir::{Dim, InfoTensor, Nodo, Op};
use nucleo::{DType, ErrorMotor, Resultado, Tensor, strides_contiguos};

use crate::registro::{Operacion, Registro};
use crate::util::*;

pub(crate) fn registrar(r: &mut Registro) {
    r.registrar("", "Identity", 1, |_| Ok(Box::new(Identidad)));
    r.registrar("", "Constant", 1, |n: &Nodo| match &n.op {
        Op::Constant(t) => Ok(Box::new(Constante { t: Arc::new(t.clone()) })),
        _ => Err(grafo("Constant mal formada")),
    });
    r.registrar("", "Shape", 1, |n: &Nodo| match n.op {
        Op::Shape { inicio, fin } => Ok(Box::new(ShapeOp { inicio, fin })),
        _ => Err(grafo("Shape mal formada")),
    });
    r.registrar("", "Reshape", 5, |n: &Nodo| match n.op {
        Op::Reshape { permitir_cero } => Ok(Box::new(Reshape { permitir_cero })),
        _ => Err(grafo("Reshape mal formada")),
    });
    r.registrar("", "Transpose", 1, |n: &Nodo| match &n.op {
        Op::Transpose { perm } => Ok(Box::new(Transpose { perm: perm.clone() })),
        _ => Err(grafo("Transpose mal formada")),
    });
    // Squeeze y Unsqueeze: `axes` es atributo hasta el opset 12 y entrada desde el 13.
    r.registrar("", "Squeeze", 1, |n: &Nodo| match &n.op {
        Op::Squeeze { ejes } => Ok(Box::new(Squeeze { ejes: ejes.clone(), entrada: false })),
        _ => Err(grafo("Squeeze mal formada")),
    });
    r.registrar("", "Squeeze", 13, |n: &Nodo| match &n.op {
        Op::Squeeze { ejes: None } => Ok(Box::new(Squeeze { ejes: None, entrada: true })),
        _ => Err(grafo("Squeeze (opset 13): 'axes' es una entrada, no un atributo")),
    });
    r.registrar("", "Unsqueeze", 1, |n: &Nodo| match &n.op {
        Op::Unsqueeze { ejes: Some(e) } => Ok(Box::new(Unsqueeze { ejes: Some(e.clone()), entrada: false })),
        _ => Err(grafo("Unsqueeze (opset < 13) necesita el atributo 'axes'")),
    });
    r.registrar("", "Unsqueeze", 13, |n: &Nodo| match &n.op {
        Op::Unsqueeze { ejes: None } => Ok(Box::new(Unsqueeze { ejes: None, entrada: true })),
        _ => Err(grafo("Unsqueeze (opset 13): 'axes' es una entrada, no un atributo")),
    });
    // Slice: atributos hasta el opset 9, entradas desde el 10.
    r.registrar("", "Slice", 1, |n: &Nodo| match &n.op {
        Op::Slice { inicios: Some(i), fines: Some(f), ejes } => {
            Ok(Box::new(Slice { atrib: Some((i.clone(), f.clone(), ejes.clone())) }))
        }
        _ => Err(grafo("Slice (opset < 10) necesita 'starts' y 'ends'")),
    });
    r.registrar("", "Slice", 10, |n: &Nodo| match &n.op {
        Op::Slice { inicios: None, fines: None, ejes: None } => Ok(Box::new(Slice { atrib: None })),
        _ => Err(grafo("Slice (opset >= 10): starts, ends y axes son entradas, no atributos")),
    });
    r.registrar("", "Gather", 1, |n: &Nodo| match n.op {
        Op::Gather { eje } => Ok(Box::new(Gather { eje })),
        _ => Err(grafo("Gather mal formada")),
    });
    r.registrar("", "Concat", 4, |n: &Nodo| match n.op {
        Op::Concat { eje } => Ok(Box::new(Concat { eje })),
        _ => Err(grafo("Concat mal formada")),
    });
}

fn copia_info(x: &InfoTensor) -> InfoTensor {
    InfoTensor { dtype: x.dtype, forma: x.forma.clone(), valor: x.valor.clone(), constante: None }
}

fn enteros_const(i: &InfoTensor) -> Option<Vec<i64>> {
    i.constante.as_ref().and_then(|c| c.exigir_i64().ok().map(|s| s.to_vec()))
}

/// Toma elementos de `x`: la salida tiene `forma` y su elemento (i0, i1, ...) es `x[Σ listas[d][i_d] * strides[d]]`.
fn tomar(x: &Tensor, forma: &[usize], listas: &[Vec<usize>], strides: &[usize]) -> Resultado<Tensor> {
    crate::util::cargar_listas(listas.iter().map(|l| l.len()))?;
    let offs: Vec<Vec<usize>> = listas.iter().zip(strides).map(|(l, &st)| l.iter().map(|&p| p * st).collect()).collect();
    match x.dtype() {
        DType::F32 => Tensor::desde_f32(forma, &reunir(x.f32s(), forma, &offs)?),
        DType::I64 => Tensor::desde_i64(forma, &reunir(x.i64s(), forma, &offs)?),
        t => Err(ErrorMotor::NoSoportado(format!("movimiento de datos para {t:?}"))),
    }
}

struct Identidad;
impl Operacion for Identidad {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        aridad("Identity", e.len(), 1, 1)?;
        let x = info(e, 0, "Identity")?;
        Ok(vec![InfoTensor { constante: x.constante.clone(), ..copia_info(x) }])
    }
    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        Ok(vec![entrada(e, 0, "Identity")?.clone()])
    }
}

struct Constante {
    t: Arc<Tensor>,
}
impl Operacion for Constante {
    fn inferir_formas(&self, _: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        Ok(vec![InfoTensor::desde_constante(self.t.clone())])
    }
    fn ejecutar(&self, _: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        Ok(vec![(*self.t).clone()])
    }
}

fn rango_shape(rango: usize, inicio: Option<i64>, fin: Option<i64>) -> (usize, usize) {
    let r = rango as i64;
    let ajustar = |v: i64| if v < 0 { (v + r).max(0) } else { v.min(r) };
    let i = ajustar(inicio.unwrap_or(0));
    let f = ajustar(fin.unwrap_or(r));
    (i as usize, f.max(i) as usize)
}

struct ShapeOp {
    inicio: Option<i64>,
    fin: Option<i64>,
}
impl Operacion for ShapeOp {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        aridad("Shape", e.len(), 1, 1)?;
        let x = info(e, 0, "Shape")?;
        let Some(f) = &x.forma else { return Ok(vec![InfoTensor::nuevo(DType::I64, vec![Dim::Desconocida])]) };
        let (i, j) = rango_shape(f.len(), self.inicio, self.fin);
        let v: Vec<Dim> = f[i..j].to_vec();
        Ok(vec![InfoTensor::nuevo(DType::I64, vec![Dim::Fijo(v.len())]).con_valor(Some(v))])
    }
    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = entrada(e, 0, "Shape")?;
        let (i, j) = rango_shape(x.rango(), self.inicio, self.fin);
        let v: Vec<i64> = x.forma()[i..j].iter().map(|&d| d as i64).collect();
        Ok(vec![Tensor::desde_i64(&[v.len()], &v)?])
    }
}

struct Reshape {
    permitir_cero: bool,
}
/// Rango máximo que la inferencia materializa a partir de un largo declarado (el cargador acepta hasta 8).
const MAX_RANGO_INFERIDO: usize = 64;

impl Operacion for Reshape {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        aridad("Reshape", e.len(), 2, 2)?;
        let (x, s) = (info(e, 0, "Reshape")?, info(e, 1, "Reshape")?);
        let objetivo = match (&s.constante, &s.valor) {
            (Some(c), _) => Some(c.exigir_i64()?.iter().map(|&v| Dim::entero(v)).collect::<Vec<_>>()),
            (None, Some(v)) => Some(v.clone()),
            _ => None,
        };
        let Some(obj) = objetivo else {
            // el largo declarado de la forma es dato del modelo (`int64[2^41]` reservaba 32 TiB de `Dim`): por encima de
            // cualquier rango real, la salida queda sin forma y la ejecución resuelve con los datos.
            let rango = s.forma.as_ref().and_then(|f| f.first()).and_then(|d| d.fijo()).filter(|&r| r <= MAX_RANGO_INFERIDO);
            return Ok(vec![match rango {
                Some(r) => InfoTensor::nuevo(x.dtype, vec![Dim::Desconocida; r]),
                None => InfoTensor::desconocido(x.dtype),
            }]);
        };
        let entrada_forma = x.forma.clone();
        let mut out: Vec<Dim> = Vec::with_capacity(obj.len());
        let mut pos_menos1 = None;
        for (i, d) in obj.iter().enumerate() {
            match d.como_i64() {
                Some(-1) => {
                    pos_menos1 = Some(i);
                    out.push(Dim::Desconocida);
                }
                Some(0) if !self.permitir_cero => {
                    out.push(entrada_forma.as_ref().and_then(|f| f.get(i)).cloned().unwrap_or(Dim::Desconocida));
                }
                _ => out.push(d.clone()),
            }
        }
        if let (Some(p), Some(f)) = (pos_menos1, &entrada_forma)
            && f.iter().all(Dim::es_fijo)
            && out.iter().enumerate().all(|(i, d)| i == p || d.es_fijo())
        {
            // Productos comprobados: las dimensiones pedidas son datos (`[0, -1, 2^63 − 1, 8]`); si desbordan, el -1 queda
            // sin resolver y la ejecución da el error.
            let total = f.iter().filter_map(Dim::fijo).try_fold(1usize, |a, d| a.checked_mul(d));
            let resto = out.iter().enumerate().filter(|(i, _)| *i != p).filter_map(|(_, d)| d.fijo()).try_fold(1usize, |a, d| a.checked_mul(d));
            if let (Some(total), Some(resto)) = (total, resto)
                && resto != 0
                && total % resto == 0
            {
                out[p] = Dim::Fijo(total / resto);
            }
        }
        Ok(vec![InfoTensor::nuevo(x.dtype, out)])
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let (x, s) = (entrada(e, 0, "Reshape")?, entrada(e, 1, "Reshape")?);
        let forma = resolver_reshape(x.forma(), s.exigir_i64()?, self.permitir_cero)?;
        Ok(vec![x.clone().con_forma(&forma)?])
    }
}

struct Transpose {
    perm: Option<Vec<i64>>,
}
impl Transpose {
    fn permutacion(&self, rango: usize) -> Resultado<Vec<usize>> {
        let p: Vec<usize> = match &self.perm {
            None => (0..rango).rev().collect(),
            Some(p) => p.iter().map(|&a| norm_eje(a, rango)).collect::<Resultado<_>>()?,
        };
        let mut vistos = vec![false; rango];
        if p.len() != rango || p.iter().any(|&a| std::mem::replace(&mut vistos[a], true)) {
            return Err(grafo("Transpose: 'perm' no es una permutación del rango"));
        }
        Ok(p)
    }
}
impl Operacion for Transpose {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        aridad("Transpose", e.len(), 1, 1)?;
        let x = info(e, 0, "Transpose")?;
        let Some(f) = &x.forma else { return Ok(vec![InfoTensor::desconocido(x.dtype)]) };
        let p = self.permutacion(f.len())?;
        Ok(vec![InfoTensor::nuevo(x.dtype, p.iter().map(|&a| f[a].clone()).collect())])
    }
    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = entrada(e, 0, "Transpose")?;
        let p = self.permutacion(x.rango())?;
        let forma: Vec<usize> = p.iter().map(|&a| x.forma()[a]).collect();
        let st = strides_contiguos(x.forma());
        let strides: Vec<usize> = p.iter().map(|&a| st[a]).collect();
        let listas = listas_completas(&forma);
        Ok(vec![tomar(x, &forma, &listas, &strides)?])
    }
}

fn ejes_de_entrada(entrada_ejes: Option<&InfoTensor>) -> Option<Vec<i64>> {
    entrada_ejes.and_then(enteros_const)
}

struct Squeeze {
    ejes: Option<Vec<i64>>,
    entrada: bool,
}
impl Squeeze {
    fn quitar(&self, rango: usize, de_entrada: Option<Vec<i64>>) -> Resultado<Option<Vec<usize>>> {
        let lista = if self.entrada { de_entrada } else { self.ejes.clone() };
        match lista {
            None => Ok(None),
            Some(l) => {
                let mut v: Vec<usize> = l.iter().map(|&a| norm_eje(a, rango)).collect::<Resultado<_>>()?;
                v.sort_unstable();
                v.dedup();
                Ok(Some(v))
            }
        }
    }
}
impl Operacion for Squeeze {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        aridad("Squeeze", e.len(), 1, 2)?;
        let x = info(e, 0, "Squeeze")?;
        let Some(f) = &x.forma else { return Ok(vec![InfoTensor::desconocido(x.dtype)]) };
        if self.entrada && e.len() == 2 && ejes_de_entrada(info_opt(e, 1)).is_none() {
            return Ok(vec![InfoTensor::desconocido(x.dtype)]);
        }
        let ejes = self.quitar(f.len(), ejes_de_entrada(info_opt(e, 1)))?;
        let forma: Vec<Dim> = match ejes {
            Some(ej) => f.iter().enumerate().filter(|(i, _)| !ej.contains(i)).map(|(_, d)| d.clone()).collect(),
            None => {
                if f.iter().any(|d| !d.es_fijo()) {
                    return Ok(vec![InfoTensor::desconocido(x.dtype)]);
                }
                f.iter().filter(|d| **d != Dim::Fijo(1)).cloned().collect()
            }
        };
        Ok(vec![InfoTensor::nuevo(x.dtype, forma).con_valor(x.valor.clone())])
    }
    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = entrada(e, 0, "Squeeze")?;
        let de_entrada = entrada_opt(e, 1).map(|t| t.exigir_i64().map(|s| s.to_vec())).transpose()?;
        let ejes = self.quitar(x.rango(), de_entrada)?;
        let forma: Vec<usize> = match ejes {
            Some(ej) => {
                if ej.iter().any(|&a| x.forma()[a] != 1) {
                    return Err(ejec("Squeeze de un eje cuyo tamaño no es 1"));
                }
                x.forma().iter().enumerate().filter(|(i, _)| !ej.contains(i)).map(|(_, &d)| d).collect()
            }
            None => x.forma().iter().copied().filter(|&d| d != 1).collect(),
        };
        Ok(vec![x.clone().con_forma(&forma)?])
    }
}

struct Unsqueeze {
    ejes: Option<Vec<i64>>,
    entrada: bool,
}
impl Unsqueeze {
    fn ejes_salida(&self, rango: usize, de_entrada: Option<Vec<i64>>) -> Resultado<Vec<usize>> {
        let lista = if self.entrada { de_entrada } else { self.ejes.clone() }.ok_or_else(|| grafo("Unsqueeze sin 'axes'"))?;
        let r = rango + lista.len();
        let mut v: Vec<usize> = lista.iter().map(|&a| norm_eje(a, r)).collect::<Resultado<_>>()?;
        v.sort_unstable();
        if v.windows(2).any(|w| w[0] == w[1]) {
            return Err(grafo("Unsqueeze con ejes repetidos"));
        }
        Ok(v)
    }
}
fn insertar<T: Clone>(v: &[T], ejes: &[usize], uno: T) -> Vec<T> {
    let total = v.len() + ejes.len();
    let mut it = v.iter();
    (0..total).map(|i| if ejes.contains(&i) { uno.clone() } else { it.next().cloned().unwrap_or_else(|| uno.clone()) }).collect()
}
impl Operacion for Unsqueeze {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        aridad("Unsqueeze", e.len(), 1, 2)?;
        let x = info(e, 0, "Unsqueeze")?;
        let Some(f) = &x.forma else { return Ok(vec![InfoTensor::desconocido(x.dtype)]) };
        let de_entrada = ejes_de_entrada(info_opt(e, 1));
        if self.entrada && de_entrada.is_none() {
            return Ok(vec![InfoTensor::desconocido(x.dtype)]);
        }
        let ejes = self.ejes_salida(f.len(), de_entrada)?;
        Ok(vec![InfoTensor::nuevo(x.dtype, insertar(f, &ejes, Dim::Fijo(1))).con_valor(x.valor.clone())])
    }
    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = entrada(e, 0, "Unsqueeze")?;
        let de_entrada = entrada_opt(e, 1).map(|t| t.exigir_i64().map(|s| s.to_vec())).transpose()?;
        let ejes = self.ejes_salida(x.rango(), de_entrada)?;
        Ok(vec![x.clone().con_forma(&insertar(x.forma(), &ejes, 1usize))?])
    }
}

/// Primera posición y número de posiciones que toma un Slice sobre un eje de tamaño `dim`, sin enumerarlas: al inferir
/// formas, `dim` sale del grafo y puede declarar un eje de 2^40 sin datos detrás.
fn tramo_slice(dim: usize, inicio: i64, fin: i64, paso: i64) -> Resultado<(i64, usize)> {
    if paso == 0 {
        return Err(grafo("Slice con paso 0"));
    }
    let d = i64::try_from(dim).map_err(|_| grafo("Slice sobre un eje demasiado grande"))?;
    if d == 0 {
        return Ok((0, 0));
    }
    let norm = |v: i64| if v < 0 { v.saturating_add(d) } else { v };
    let (inicio, fin) = (norm(inicio), norm(fin));
    let (primero, distancia) = if paso > 0 {
        let (i, f) = (inicio.clamp(0, d), fin.clamp(0, d));
        (i, f - i)
    } else {
        let (i, f) = (inicio.clamp(0, d - 1), fin.clamp(-1, d - 1));
        (i, i - f)
    };
    if distancia <= 0 {
        return Ok((primero, 0));
    }
    Ok((primero, ((distancia as u64 - 1) / paso.unsigned_abs() + 1) as usize))
}

/// Posiciones que toma un Slice sobre un eje de tamaño `dim`.
fn posiciones_slice(dim: usize, inicio: i64, fin: i64, paso: i64) -> Resultado<Vec<usize>> {
    let (primero, cuenta) = tramo_slice(dim, inicio, fin, paso)?;
    Ok((0..cuenta as i64).map(|k| (primero + k * paso) as usize).collect())
}

/// `0..d` por eje. Con la forma vacía no hay nada que recorrer, y un tensor vacío puede declarar un eje de 2^30 sin
/// datos detrás: armar esa lista serían 8 GiB.
fn listas_completas(forma: &[usize]) -> Vec<Vec<usize>> {
    if forma.contains(&0) {
        return vec![Vec::new(); forma.len()];
    }
    forma.iter().map(|&d| (0..d).collect()).collect()
}


struct Slice {
    atrib: Option<(Vec<i64>, Vec<i64>, Option<Vec<i64>>)>,
}
struct ParamsSlice {
    inicios: Vec<i64>,
    fines: Vec<i64>,
    ejes: Vec<i64>,
    pasos: Vec<i64>,
}
impl Slice {
    fn params(&self, rango: usize, entradas: Option<[Option<Vec<i64>>; 4]>) -> Resultado<ParamsSlice> {
        let (inicios, fines, ejes, pasos) = match (&self.atrib, entradas) {
            (Some((i, f, e)), _) => (i.clone(), f.clone(), e.clone(), None),
            (None, Some([i, f, e, p])) => (i.ok_or_else(|| grafo("Slice sin 'starts'"))?, f.ok_or_else(|| grafo("Slice sin 'ends'"))?, e, p),
            (None, None) => return Err(grafo("Slice sin parámetros constantes")),
        };
        if inicios.len() != fines.len() {
            return Err(grafo("Slice: 'starts' y 'ends' de distinto largo"));
        }
        let ejes = ejes.unwrap_or_else(|| (0..inicios.len() as i64).collect());
        let pasos = pasos.unwrap_or_else(|| vec![1; inicios.len()]);
        if ejes.len() != inicios.len() || pasos.len() != inicios.len() {
            return Err(grafo("Slice: 'axes' o 'steps' de largo incoherente"));
        }
        let ejes: Vec<i64> = ejes.iter().map(|&a| norm_eje(a, rango).map(|x| x as i64)).collect::<Resultado<_>>()?;
        Ok(ParamsSlice { inicios, fines, ejes, pasos })
    }

    fn listas(&self, forma: &[usize], p: &ParamsSlice) -> Resultado<Vec<Vec<usize>>> {
        // las listas por eje (y las que reemplaza el corte) cuentan antes de armarse.
        crate::util::cargar_listas(forma.iter().copied().chain(p.ejes.iter().map(|&a| forma.get(a as usize).copied().unwrap_or(0))))?;
        let mut listas: Vec<Vec<usize>> = forma.iter().map(|&d| (0..d).collect()).collect();
        for k in 0..p.ejes.len() {
            let a = p.ejes[k] as usize;
            listas[a] = posiciones_slice(forma[a], p.inicios[k], p.fines[k], p.pasos[k])?;
        }
        Ok(listas)
    }
}
impl Operacion for Slice {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        if self.atrib.is_some() {
            aridad("Slice", e.len(), 1, 1)?;
        } else {
            aridad("Slice", e.len(), 3, 5)?;
        }
        let x = info(e, 0, "Slice")?;
        let Some(f) = &x.forma else { return Ok(vec![InfoTensor::desconocido(x.dtype)]) };
        let entradas = if self.atrib.is_none() {
            let c: Vec<Option<Vec<i64>>> = (1..5).map(|i| info_opt(e, i).and_then(enteros_const)).collect();
            if (0..3).any(|i| info_opt(e, i + 1).is_some() && c[i].is_none()) {
                return Ok(vec![InfoTensor::nuevo(x.dtype, vec![Dim::Desconocida; f.len()])]);
            }
            Some([c[0].clone(), c[1].clone(), c[2].clone(), c[3].clone()])
        } else {
            None
        };
        let p = self.params(f.len(), entradas)?;
        let mut forma = f.clone();
        let mut valor = None;
        for k in 0..p.ejes.len() {
            let a = p.ejes[k] as usize;
            match &f[a] {
                Dim::Fijo(n) => forma[a] = Dim::Fijo(tramo_slice(*n, p.inicios[k], p.fines[k], p.pasos[k])?.1),
                d => {
                    let completo = p.pasos[k] == 1 && p.inicios[k] == 0 && p.fines[k] >= i64::MAX / 2;
                    forma[a] = if completo { d.clone() } else { Dim::Desconocida };
                }
            }
        }
        if f.len() == 1
            && let Some(v) = &x.valor
            && p.ejes.len() == 1
        {
            let pos = posiciones_slice(v.len(), p.inicios[0], p.fines[0], p.pasos[0])?;
            valor = Some(pos.iter().map(|&i| v[i].clone()).collect());
        }
        Ok(vec![InfoTensor::nuevo(x.dtype, forma).con_valor(valor)])
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = entrada(e, 0, "Slice")?;
        let entradas = if self.atrib.is_none() {
            let g = |i: usize| entrada_opt(e, i).map(|t| t.exigir_i64().map(|s| s.to_vec())).transpose();
            Some([g(1)?, g(2)?, g(3)?, g(4)?])
        } else {
            None
        };
        let p = self.params(x.rango(), entradas)?;
        let mut forma = x.forma().to_vec();
        for k in 0..p.ejes.len() {
            let a = p.ejes[k] as usize;
            forma[a] = tramo_slice(x.forma()[a], p.inicios[k], p.fines[k], p.pasos[k])?.1;
        }
        let st = strides_contiguos(x.forma());
        // Con salida no vacía la entrada tiene datos, y cada eje está acotado por ellos.
        if forma.contains(&0) {
            return Ok(vec![tomar(x, &forma, &vec![Vec::new(); forma.len()], &st)?]);
        }
        let listas = self.listas(x.forma(), &p)?;
        Ok(vec![tomar(x, &forma, &listas, &st)?])
    }
}

struct Gather {
    eje: i64,
}
impl Operacion for Gather {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        aridad("Gather", e.len(), 2, 2)?;
        let (x, idx) = (info(e, 0, "Gather")?, info(e, 1, "Gather")?);
        let (Some(fx), Some(fi)) = (&x.forma, &idx.forma) else { return Ok(vec![InfoTensor::desconocido(x.dtype)]) };
        let a = norm_eje(self.eje, fx.len())?;
        let mut forma: Vec<Dim> = fx[..a].to_vec();
        forma.extend(fi.iter().cloned());
        forma.extend(fx[a + 1..].iter().cloned());
        let mut valor = None;
        if let (Some(v), Some(ix), 1, 0) = (&x.valor, enteros_const(idx), fx.len(), a) {
            let n = v.len() as i64;
            let sel: Option<Vec<Dim>> = ix.iter().map(|&i| v.get((if i < 0 { i + n } else { i }) as usize).cloned()).collect();
            valor = sel;
        }
        Ok(vec![InfoTensor::nuevo(x.dtype, forma).con_valor(valor)])
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let (x, idx) = (entrada(e, 0, "Gather")?, entrada(e, 1, "Gather")?);
        let a = norm_eje(self.eje, x.rango())?;
        let dim = x.forma()[a] as i64;
        // `pos`, su copia en las listas y las listas de los demás ejes cuentan antes de armarse.
        crate::util::cargar_listas([idx.len(), idx.len()].into_iter().chain(x.forma().iter().enumerate().filter(|&(d, _)| d != a).map(|(_, &n)| n)))?;
        let pos: Vec<usize> = idx
            .exigir_i64()?
            .iter()
            .map(|&i| {
                let j = if i < 0 { i + dim } else { i };
                if j < 0 || j >= dim { Err(ejec(format!("Gather: índice {i} fuera de rango para el eje de tamaño {dim}"))) } else { Ok(j as usize) }
            })
            .collect::<Resultado<_>>()?;
        let mut forma_plana: Vec<usize> = x.forma().to_vec();
        forma_plana[a] = pos.len();
        nucleo::comprobar_forma(&forma_plana)?;
        let st = strides_contiguos(x.forma());
        let mut listas = listas_completas(&forma_plana);
        if !forma_plana.contains(&0) {
            listas[a] = pos;
        }
        let t = tomar(x, &forma_plana, &listas, &st)?;
        let mut forma: Vec<usize> = x.forma()[..a].to_vec();
        forma.extend_from_slice(idx.forma());
        forma.extend_from_slice(&x.forma()[a + 1..]);
        Ok(vec![t.con_forma(&forma)?])
    }
}

struct Concat {
    eje: i64,
}
impl Operacion for Concat {
    fn inferir_formas(&self, e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        if e.is_empty() {
            return Err(grafo("Concat sin entradas"));
        }
        let infos: Vec<&InfoTensor> = (0..e.len()).map(|i| info(e, i, "Concat")).collect::<Resultado<_>>()?;
        let dtype = infos[0].dtype;
        if infos.iter().any(|i| i.forma.is_none()) {
            return Ok(vec![InfoTensor::desconocido(dtype)]);
        }
        let rango = infos[0].forma.as_ref().map(|f| f.len()).unwrap_or(0);
        let a = norm_eje(self.eje, rango)?;
        let mut forma = infos[0].forma.clone().unwrap_or_default();
        for i in &infos[1..] {
            let f = i.forma.as_ref().unwrap();
            if f.len() != rango {
                return Err(grafo("Concat con rangos distintos"));
            }
            forma[a] = forma[a].mas(&f[a]);
        }
        let valor = if rango == 1 && infos.iter().all(|i| i.valor.is_some()) {
            Some(infos.iter().flat_map(|i| i.valor.clone().unwrap()).collect())
        } else {
            None
        };
        Ok(vec![InfoTensor::nuevo(dtype, forma).con_valor(valor)])
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let ts: Vec<&Tensor> = (0..e.len()).map(|i| entrada(e, i, "Concat")).collect::<Resultado<_>>()?;
        let primero = ts.first().ok_or_else(|| ejec("Concat sin entradas"))?;
        let rango = primero.rango();
        let a = norm_eje(self.eje, rango)?;
        let mut forma = primero.forma().to_vec();
        forma[a] = 0;
        for t in &ts {
            if t.rango() != rango || t.dtype() != primero.dtype() {
                return Err(ejec("Concat con rangos o tipos distintos"));
            }
            for d in 0..rango {
                if d != a && t.forma()[d] != primero.forma()[d] {
                    return Err(ejec(format!("Concat: {:?} y {:?} difieren fuera del eje", primero.forma(), t.forma())));
                }
            }
            forma[a] = forma[a].checked_add(t.forma()[a]).ok_or_else(|| ejec("Concat: la forma desborda"))?;
        }
        nucleo::comprobar_forma(&forma)?;
        let fuera: usize = forma[..a].iter().product();
        let dentro: usize = forma[a + 1..].iter().product();
        match primero.dtype() {
            DType::F32 => {
                let mut v = Vec::with_capacity(fuera * forma[a] * dentro);
                for o in 0..fuera {
                    for t in &ts {
                        let bloque = t.forma()[a] * dentro;
                        v.extend_from_slice(&t.f32s()[o * bloque..(o + 1) * bloque]);
                    }
                }
                Ok(vec![Tensor::desde_f32(&forma, &v)?])
            }
            DType::I64 => {
                let mut v = Vec::with_capacity(fuera * forma[a] * dentro);
                for o in 0..fuera {
                    for t in &ts {
                        let bloque = t.forma()[a] * dentro;
                        v.extend_from_slice(&t.i64s()[o * bloque..(o + 1) * bloque]);
                    }
                }
                Ok(vec![Tensor::desde_i64(&forma, &v)?])
            }
            t => Err(ErrorMotor::NoSoportado(format!("Concat de {t:?}"))),
        }
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn tramo_slice_coincide_con_enumerar() {
        fn enumerar(dim: usize, inicio: i64, fin: i64, paso: i64) -> Vec<usize> {
            let d = dim as i64;
            if d == 0 {
                return Vec::new();
            }
            let norm = |v: i64| if v < 0 { v.saturating_add(d) } else { v };
            let mut v = Vec::new();
            if paso > 0 {
                let mut p = norm(inicio).clamp(0, d);
                while p < norm(fin).clamp(0, d) {
                    v.push(p as usize);
                    let Some(q) = p.checked_add(paso) else { break };
                    p = q;
                }
            } else {
                let mut p = norm(inicio).clamp(0, d - 1);
                while p > norm(fin).clamp(-1, d - 1) && p >= 0 {
                    v.push(p as usize);
                    let Some(q) = p.checked_add(paso) else { break };
                    p = q;
                }
            }
            v
        }
        let extremos = [i64::MIN, -9, -3, -1, 0, 1, 2, 5, 9, i64::MAX];
        for dim in [0usize, 1, 2, 3, 7, 8, 17] {
            for &i in &extremos {
                for &f in &extremos {
                    for paso in [i64::MIN, -9, -3, -2, -1, 1, 2, 3, 9, i64::MAX] {
                        assert_eq!(posiciones_slice(dim, i, f, paso).unwrap(), enumerar(dim, i, f, paso), "dim {dim} {i}:{f}:{paso}");
                    }
                }
            }
        }
    }

    #[test]
    fn contar_un_eje_enorme_no_reserva() {
        assert_eq!(tramo_slice(1 << 40, 0, i64::MAX, 1).unwrap(), (0, 1 << 40));
        assert_eq!(tramo_slice(1 << 40, i64::MAX, i64::MIN, -2).unwrap().1, 1 << 39);
        assert!(tramo_slice(usize::MAX, 0, 1, 1).is_err());
        assert!(tramo_slice(3, 0, 1, 0).is_err());
    }

    /// Un tensor vacío declara un eje de 2^30 sin datos: con 1 MiB de presupuesto, armar sus listas (8 GiB) daría error.
    #[test]
    fn tensor_vacio_con_eje_enorme_no_enumera() {
        let x = Tensor::desde_f32(&[1 << 30, 0], &[]).unwrap();
        let lim = nucleo::presupuesto::Limites { memoria: Some(1 << 20), ..nucleo::presupuesto::Limites::del_entorno() };
        nucleo::presupuesto::con_limites(&lim, || {
            let t = run(Op::Transpose { perm: None }, 14, &[&x]);
            assert_eq!(t[0].forma(), &[0, 1 << 30]);
            let ini = Tensor::desde_i64(&[1], &[1]).unwrap();
            let fin = Tensor::desde_i64(&[1], &[i64::MAX]).unwrap();
            let s = run(Op::Slice { inicios: None, fines: None, ejes: None }, 13, &[&x, &ini, &fin]);
            assert_eq!(s[0].forma(), &[(1 << 30) - 1, 0]);
            let idx = Tensor::desde_i64(&[1], &[3]).unwrap();
            let g = run(Op::Gather { eje: 0 }, 13, &[&x, &idx]);
            assert_eq!(g[0].forma(), &[1, 0]);
        });
    }

    fn nodo(op: Op, opset: i64) -> Nodo {
        Nodo { nombre: "n".into(), dominio: String::new(), opset, op, entradas: vec![], salidas: vec![] }
    }
    fn run(op: Op, opset: i64, ins: &[&Tensor]) -> Vec<Tensor> {
        let v: Vec<Option<&Tensor>> = ins.iter().map(|t| Some(*t)).collect();
        Registro::referencia().crear(&nodo(op, opset)).unwrap().ejecutar(&v).unwrap()
    }

    #[test]
    fn transpose_y_reshape() {
        let x = Tensor::desde_f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]).unwrap();
        let t = run(Op::Transpose { perm: None }, 14, &[&x]);
        assert_eq!(t[0].forma(), &[3, 2]);
        assert_eq!(t[0].f32s(), &[1., 4., 2., 5., 3., 6.]);
        let s = Tensor::desde_i64(&[2], &[0, -1]).unwrap();
        let r = run(Op::Reshape { permitir_cero: false }, 14, &[&x, &s]);
        assert_eq!(r[0].forma(), &[2, 3]);
        let s2 = Tensor::desde_i64(&[2], &[3, -1]).unwrap();
        assert_eq!(run(Op::Reshape { permitir_cero: false }, 14, &[&x, &s2])[0].forma(), &[3, 2]);
    }

    #[test]
    fn slice_con_pasos_y_negativos() {
        let x = Tensor::desde_i64(&[6], &[0, 1, 2, 3, 4, 5]).unwrap();
        let i = |v: &[i64]| Tensor::desde_i64(&[v.len()], v).unwrap();
        let r = run(Op::Slice { inicios: None, fines: None, ejes: None }, 13, &[&x, &i(&[1]), &i(&[i64::MAX]), &i(&[0]), &i(&[2])]);
        assert_eq!(r[0].i64s(), &[1, 3, 5]);
        let r = run(Op::Slice { inicios: None, fines: None, ejes: None }, 13, &[&x, &i(&[-1]), &i(&[i64::MIN]), &i(&[0]), &i(&[-2])]);
        assert_eq!(r[0].i64s(), &[5, 3, 1]);
        // forma de atributos (opset 9)
        let r = run(Op::Slice { inicios: Some(vec![2]), fines: Some(vec![4]), ejes: Some(vec![0]) }, 9, &[&x]);
        assert_eq!(r[0].i64s(), &[2, 3]);
    }

    #[test]
    fn squeeze_unsqueeze_gather_concat() {
        let x = Tensor::desde_f32(&[1, 3], &[1., 2., 3.]).unwrap();
        let ax = Tensor::desde_i64(&[1], &[0]).unwrap();
        let s = run(Op::Squeeze { ejes: None }, 13, &[&x, &ax]);
        assert_eq!(s[0].forma(), &[3]);
        let u = run(Op::Unsqueeze { ejes: None }, 13, &[&s[0], &ax]);
        assert_eq!(u[0].forma(), &[1, 3]);
        let u1 = run(Op::Unsqueeze { ejes: Some(vec![-1]) }, 11, &[&s[0]]);
        assert_eq!(u1[0].forma(), &[3, 1]);
        let idx = Tensor::desde_i64(&[2], &[2, -3]).unwrap();
        let g = run(Op::Gather { eje: 0 }, 13, &[&s[0], &idx]);
        assert_eq!(g[0].f32s(), &[3., 1.]);
        let c = run(Op::Concat { eje: 1 }, 13, &[&x, &x]);
        assert_eq!(c[0].forma(), &[1, 6]);
    }

    #[test]
    fn gather_fuera_de_rango_es_error() {
        let x = Tensor::desde_f32(&[3], &[1., 2., 3.]).unwrap();
        let idx = Tensor::desde_i64(&[1], &[3]).unwrap();
        let op = Registro::referencia().crear(&nodo(Op::Gather { eje: 0 }, 13)).unwrap();
        assert!(op.ejecutar(&[Some(&x), Some(&idx)]).is_err());
    }
}
