//! Cadenas elementales fundidas: una sucesión de operaciones por elemento (Add, Sub, Mul, Div con un escalar, un
//! vector por fila o por columna, otro tensor del mismo tamaño o el propio valor de partida; Erf, Sigmoid, Tanh, Relu,
//! Sqrt, cuadrado) se evalúa en UNA pasada por trozos de 1024 elementos que caben en L1, repartida en hilos, en vez de un
//! nodo (con su búfer de salida y su despacho al pool) por operación. Cada paso usa la misma aritmética f32 que el nodo
//! suelto (mismas rutinas vectoriales para Erf/Sigmoid/Tanh), así que el resultado es idéntico bit a bit.
//! La misma evaluación sirve de epílogo del MatMul (el tramo recién calculado de C aún está en caché).
use nucleo::{DType, ErrorMotor, Resultado, Tensor};
use ops_ref::{Operacion, forma_broadcast};
use rutinas::{Unaria, unaria_f32};

use crate::rapidas::{Aritm, repartir, trozo_elementos};

/// Elementos por segmento (4 KB en f32).
pub(crate) const SEG: usize = 1024;

#[derive(Clone, Debug)]
pub(crate) enum Rhs {
    Const(f32),
    /// Entrada externa (la 0 es el valor de partida; en un MatMul con epílogo, la 0 es su salida).
    Ent(usize),
    /// El valor de partida de la cadena.
    Cabeza,
}

#[derive(Clone, Debug)]
pub(crate) enum Paso {
    /// `acc = f(acc, rhs)` si `acc_izq`, si no `acc = f(rhs, acc)`.
    Bin { f: Aritm, rhs: Rhs, acc_izq: bool },
    Un(Unaria),
    Relu,
    Raiz,
    Cuadrado,
    Abs,
}

#[derive(Clone, Debug)]
pub(crate) struct Programa {
    pub pasos: Vec<Paso>,
    /// Entradas externas, contando la 0 (el valor de partida).
    pub n_ent: usize,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Clase {
    /// Misma forma que la salida.
    Lleno,
    /// Un vector del largo de la última dimensión, igual para todas las filas.
    Fila,
    /// Un valor por fila (última dimensión 1).
    Col,
    Escalar,
    /// (difusión general) Un tramo contiguo de `l` elementos por fila de salida, en un desplazamiento propio.
    Tramo,
    /// (difusión general) Un solo valor por fila de salida, en un desplazamiento propio.
    Cte,
}

/// Rango máximo de la salida y número máximo de entradas de la difusión general.
const MAXR: usize = 8;
const MAXE: usize = 16;
/// Tramo mínimo de la difusión general. Medido: con tramos de 121 y 512 (t5_small_enc) la cadena fundida regresa
/// 2 a 4 % frente a las operaciones sueltas; con 4096 (swin2sr) gana 5 a 8 %. Las pruebas lo bajan para cubrir bordes.
#[cfg(not(test))]
const MIN_TRAMO: usize = 1024;
#[cfg(test)]
const MIN_TRAMO: usize = 8;

/// Difusión general por tramos: la salida se parte en filas de `l` elementos (el tramo final de ejes que todas las entradas
/// recorren a la vez contiguos o a la vez difundidos); el desplazamiento de cada entrada en cada fila sale de sus zancadas.
pub(crate) struct General {
    nfuera: usize,
    dims: [usize; MAXR],
    zancadas: Vec<[usize; MAXR]>,
}

impl General {
    #[inline]
    fn desplazamientos(&self, fila: usize, offs: &mut [usize; MAXE]) {
        let mut resto = fila;
        for j in (0..self.nfuera).rev() {
            let idx = resto % self.dims[j];
            resto /= self.dims[j];
            for (o, z) in offs.iter_mut().zip(&self.zancadas) {
                *o += idx * z[j];
            }
        }
    }
}

/// Entradas ya clasificadas respecto de la forma de salida.
pub(crate) struct Entradas<'a> {
    datos: Vec<&'a [f32]>,
    clases: Vec<Clase>,
    /// Largo de la última dimensión efectiva.
    l: usize,
    general: Option<General>,
}

pub(crate) fn clasificar(t: &Tensor, sal: &[usize]) -> Option<Clase> {
    if t.dtype() != DType::F32 {
        return None;
    }
    if t.len() == 1 {
        return Some(Clase::Escalar);
    }
    if t.forma() == sal {
        return Some(Clase::Lleno);
    }
    let (f, r) = (t.forma(), sal.len());
    if f.len() > r || r == 0 {
        return None;
    }
    let mut p = vec![1usize; r - f.len()];
    p.extend_from_slice(f);
    let l = sal[r - 1];
    if p[..r - 1].iter().all(|&d| d == 1) && p[r - 1] == l {
        return Some(Clase::Fila);
    }
    if p[r - 1] == 1 && p[..r - 1] == sal[..r - 1] {
        return Some(Clase::Col);
    }
    None
}

#[derive(Clone, Copy)]
enum Rv<'a> {
    Sl(&'a [f32]),
    Esc(f32),
}

#[inline(always)]
fn aplica(d: &mut [f32], r: Rv, izq: bool, f: impl Fn(f32, f32) -> f32 + Copy) {
    match (r, izq) {
        (Rv::Sl(s), true) => d.iter_mut().zip(s).for_each(|(a, &b)| *a = f(*a, b)),
        (Rv::Sl(s), false) => d.iter_mut().zip(s).for_each(|(a, &b)| *a = f(b, *a)),
        (Rv::Esc(v), true) => d.iter_mut().for_each(|a| *a = f(*a, v)),
        (Rv::Esc(v), false) => d.iter_mut().for_each(|a| *a = f(v, *a)),
    }
}

impl Programa {
    pub(crate) fn usa_cabeza(&self) -> bool {
        self.pasos.iter().any(|p| matches!(p, Paso::Bin { rhs: Rhs::Cabeza, .. }))
    }

    /// Clasifica las entradas `1..` (la 0 se pasa aparte, o vacía en el epílogo del MatMul) contra la forma de salida.
    /// `None` si alguna no encaja (el llamador cae a las operaciones sueltas).
    pub(crate) fn preparar<'a>(&self, cabeza: &'a [f32], otras: &[&'a Tensor], sal: &[usize]) -> Option<Entradas<'a>> {
        let mut datos: Vec<&[f32]> = vec![cabeza];
        let mut clases = vec![Clase::Lleno];
        for t in otras {
            clases.push(clasificar(t, sal)?);
            datos.push(t.f32s());
        }
        let n: usize = sal.iter().product();
        let l = sal.last().copied().unwrap_or(1).max(1);
        let mut e = Entradas { datos, clases, l, general: None };
        if !e.clases.iter().any(|c| matches!(c, Clase::Fila | Clase::Col)) {
            e.l = n.max(1);
        } else if l < 8 {
            return None;
        }
        Some(e)
    }

    /// Difusión general: clasifica TODAS las entradas (la 0 incluida, que puede ser más chica que la salida)
    /// por tramos. `None` si no encaja (rango, tipo, forma incompatible o tramo < 8).
    pub(crate) fn preparar_general<'a>(&self, ts: &[&'a Tensor], sal: &[usize]) -> Option<Entradas<'a>> {
        let r = sal.len();
        if r == 0 || r > MAXR || ts.len() > MAXE || ts.iter().any(|t| t.dtype() != DType::F32) {
            return None;
        }
        // formas rellenadas a la izquierda con 1; Escalar (len 1) ocupa toda forma de 1
        let mut pads: Vec<[usize; MAXR]> = Vec::with_capacity(ts.len());
        for t in ts {
            let mut p = [1usize; MAXR];
            if t.len() != 1 {
                let f = t.forma();
                if f.len() > r {
                    return None;
                }
                p[r - f.len()..r].copy_from_slice(f);
                if (0..r).any(|k| p[k] != 1 && p[k] != sal[k]) {
                    return None;
                }
            }
            pads.push(p);
        }
        // modo por entrada: 0 sin fijar, 1 contigua (llena), 2 difundida
        let mut modo = vec![0u8; ts.len()];
        let mut k = r; // los ejes k.. forman el tramo
        while k > 0 {
            let a = k - 1;
            if sal[a] != 1 {
                let mut nuevo = modo.clone();
                let mut ok = true;
                for (m, p) in nuevo.iter_mut().zip(&pads) {
                    let q = if p[a] == sal[a] { 1 } else { 2 };
                    if *m == 0 {
                        *m = q;
                    } else if *m != q {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
                modo = nuevo;
            }
            k = a;
        }
        let l: usize = sal[k..].iter().product();
        if l < MIN_TRAMO {
            return None;
        }
        let mut dims = [1usize; MAXR];
        dims[..k].copy_from_slice(&sal[..k]);
        let mut zancadas = Vec::with_capacity(ts.len());
        for p in &pads {
            let mut z = [0usize; MAXR];
            let mut acc = 1usize;
            for j in (0..r).rev() {
                if p[j] != 1 {
                    if j < k {
                        z[j] = acc;
                    }
                    acc = acc.checked_mul(p[j])?;
                }
            }
            zancadas.push(z);
        }
        let clases = modo.iter().map(|&m| if m == 1 { Clase::Tramo } else { Clase::Cte }).collect();
        let datos = ts.iter().map(|t| t.f32s()).collect();
        Some(Entradas { datos, clases, l, general: Some(General { nfuera: k, dims, zancadas }) })
    }

    /// Aplica los pasos in situ a `d` (que ya trae el valor de partida) para las posiciones `col..col + d.len()` de la
    /// fila `fila`. `d.len() <= SEG`.
    pub(crate) fn segmento(&self, en: &Entradas, fila: usize, col: usize, d: &mut [f32]) {
        // Los tramos del epílogo del MatMul son de a lo sumo 32 elementos: no se pone a cero un búfer de 8 KB por llamada.
        // La difusión general va fuera de línea: el epílogo llama aquí cientos de miles de veces por nodo y, con ella en
        // línea, su camino se volvía más lento (whisper_tiny_enc bf16 1 h: +20 % en los MatMul de atención).
        if en.general.is_some() {
            return self.segmento_general(en, fila, col, d);
        }
        if d.len() <= 64 {
            self.segmento_cap::<64, false>(en, fila, &[], col, d)
        } else {
            self.segmento_cap::<SEG, false>(en, fila, &[], col, d)
        }
    }

    #[inline(never)]
    fn segmento_general(&self, en: &Entradas, fila: usize, col: usize, d: &mut [f32]) {
        let mut offs = [0usize; MAXE];
        if let Some(g) = &en.general {
            g.desplazamientos(fila, &mut offs);
        }
        self.segmento_cap::<SEG, true>(en, fila, &offs, col, d)
    }

    /// `GEN`: entradas de la difusión general (`Tramo`/`Cte`, con `offs`); sin ella esas clases no existen.
    fn segmento_cap<const CAP: usize, const GEN: bool>(&self, en: &Entradas, fila: usize, offs: &[usize], col: usize, d: &mut [f32]) {
        let len = d.len();
        let mut cab = [0.0f32; CAP];
        if self.usa_cabeza() {
            cab[..len].copy_from_slice(d);
        }
        let mut tmp = [0.0f32; CAP];
        for p in &self.pasos {
            match p {
                Paso::Bin { f, rhs, acc_izq } => {
                    let r = match rhs {
                        Rhs::Const(c) => Rv::Esc(*c),
                        Rhs::Cabeza => Rv::Sl(&cab[..len]),
                        Rhs::Ent(i) => match en.clases[*i] {
                            Clase::Lleno => Rv::Sl(&en.datos[*i][fila * en.l + col..][..len]),
                            Clase::Fila => Rv::Sl(&en.datos[*i][col..][..len]),
                            Clase::Col => Rv::Esc(en.datos[*i][fila]),
                            Clase::Escalar => Rv::Esc(en.datos[*i][0]),
                            Clase::Tramo if GEN => Rv::Sl(&en.datos[*i][offs[*i] + col..][..len]),
                            Clase::Cte if GEN => Rv::Esc(en.datos[*i][offs[*i]]),
                            Clase::Tramo | Clase::Cte => unreachable!("difusión general sin desplazamientos"),
                        },
                    };
                    let izq = *acc_izq;
                    match f {
                        Aritm::Suma => aplica(d, r, izq, |a, b| a + b),
                        Aritm::Resta => aplica(d, r, izq, |a, b| a - b),
                        Aritm::Producto => aplica(d, r, izq, |a, b| a * b),
                        Aritm::Division => aplica(d, r, izq, |a, b| a / b),
                    }
                }
                Paso::Un(u) => {
                    tmp[..len].copy_from_slice(d);
                    unaria_f32(*u, &tmp[..len], d);
                }
                Paso::Relu => d.iter_mut().for_each(|v| *v = if *v > 0.0 { *v } else { 0.0 }),
                Paso::Raiz => d.iter_mut().for_each(|v| *v = v.sqrt()),
                Paso::Cuadrado => d.iter_mut().for_each(|v| *v = *v * *v),
                Paso::Abs => d.iter_mut().for_each(|v| *v = v.abs()),
            }
        }
    }

    /// Valor de partida del segmento (fila, col) en la difusión general.
    fn cargar_cabeza(en: &Entradas, fila: usize, col: usize, d: &mut [f32]) {
        let mut offs = [0usize; MAXE];
        if let Some(g) = &en.general {
            g.desplazamientos(fila, &mut offs);
        }
        match en.clases[0] {
            Clase::Cte => d.fill(en.datos[0][offs[0]]),
            _ => d.copy_from_slice(&en.datos[0][offs[0] + col..][..d.len()]),
        }
    }

    /// Cadena autónoma: `ts[0]` es el valor de partida. `None` si las formas no encajan.
    pub(crate) fn correr(&self, ts: &[&Tensor]) -> Option<Resultado<Tensor>> {
        if ts.len() != self.n_ent || ts.iter().any(|t| t.dtype() != DType::F32) {
            return None;
        }
        let mut sal = ts[0].forma().to_vec();
        for t in &ts[1..] {
            sal = forma_broadcast(&sal, t.forma()).ok()?;
        }
        let simple = if sal == ts[0].forma() { self.preparar(ts[0].f32s(), &ts[1..], &sal) } else { None };
        let en = match simple {
            Some(e) => e,
            None => self.preparar_general(ts, &sal)?,
        };
        let mut out = match Tensor::sin_iniciar_f32(&sal) {
            Ok(o) => o,
            Err(e) => return Some(Err(e)),
        };
        let n = out.len();
        if n == 0 {
            return Some(Ok(out));
        }
        // la fusión quita los puntos de control que había entre los nodos de la cadena (hasta max_nodos eslabones
        // sobre el tope por tensor en un solo nodo). Con plazo y trabajo grande, trozos más chicos en grupos de
        // `plazo::BLOQUE` pasos por elemento, con un punto de control entre grupo y grupo.
        // (un paso por elemento cuesta como 8 MAC de un GEMM: el bloque se mide en MAC)
        let pasos = self.pasos.len().max(1) as u64 * 8;
        let vigilar = crate::plazo::partir((n as u64).saturating_mul(pasos));
        let t = if vigilar { trozo_elementos(n).min((crate::plazo::BLOQUE / pasos / crate::rapidas::hilos() as u64).max(SEG as u64) as usize) } else { trozo_elementos(n) };
        let cabeza = ts[0].f32s();
        let trabajos: Vec<(usize, &mut [f32])> = out.f32s_mut().chunks_mut(t).enumerate().map(|(i, c)| (i * t, c)).collect();
        let tramo = |(ini, c): (usize, &mut [f32])| {
            let mut p = 0;
            while p < c.len() {
                let g = ini + p;
                let (fila, col) = (g / en.l, g % en.l);
                let len = SEG.min(en.l - col).min(c.len() - p);
                let d = &mut c[p..p + len];
                if en.general.is_some() {
                    Self::cargar_cabeza(&en, fila, col, d);
                } else {
                    d.copy_from_slice(&cabeza[g..g + len]);
                }
                self.segmento(&en, fila, col, d);
                p += len;
            }
        };
        if vigilar {
            if let Err(e) = crate::plazo::por_grupos(trabajos, t as u64 * pasos, |g| repartir(g, &tramo)) {
                return Some(Err(e));
            }
        } else {
            repartir(trabajos, tramo);
        }
        Some(Ok(out))
    }
}

// ------------------------------------------------------------------------------------------ secuencia de respaldo

/// De dónde sale una entrada de un nodo del respaldo.
#[derive(Clone)]
pub(crate) enum Fuente {
    Ext(usize),
    Prev(usize),
    Cte(Tensor),
}

/// Los nodos originales de lo que se fundió, para correrlos uno a uno cuando las formas no encajan en la ruta fundida.
pub(crate) struct Secuencia {
    pub nodos: Vec<(Box<dyn Operacion>, Vec<Option<Fuente>>)>,
}

impl Secuencia {
    pub(crate) fn ejecutar(&self, ext: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let mut previos: Vec<Vec<Tensor>> = Vec::with_capacity(self.nodos.len());
        for (op, ins) in &self.nodos {
            // el punto de control que cada nodo tenía antes de fundirse
            nucleo::presupuesto::comprobar()?;
            let r = {
                let v: Vec<Option<&Tensor>> = ins
                    .iter()
                    .map(|f| match f {
                        None => None,
                        Some(Fuente::Ext(i)) => ext.get(*i).copied().flatten(),
                        Some(Fuente::Prev(j)) => previos[*j].first(),
                        Some(Fuente::Cte(t)) => Some(t),
                    })
                    .collect();
                op.ejecutar(&v)?
            };
            previos.push(r);
        }
        previos.pop().ok_or_else(|| ErrorMotor::Ejecucion("secuencia vacía".into()))
    }
}

/// Cadena elemental autónoma.
pub(crate) struct OpCadena {
    pub prog: Programa,
    pub resp: Secuencia,
}

impl Operacion for OpCadena {
    fn inferir_formas(&self, _e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        Err(ErrorMotor::Ejecucion("cadena elemental: las formas se infirieron antes de fundir".into()))
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        if e.len() == self.prog.n_ent && e.iter().all(|t| t.is_some()) {
            let ts: Vec<&Tensor> = e.iter().flatten().copied().collect();
            if let Some(r) = self.prog.correr(&ts) {
                return Ok(vec![r?]);
            }
        }
        self.resp.ejecutar(e)
    }
}

#[cfg(test)]
mod pruebas_general {
    use super::*;

    struct Azar(u64);
    impl Azar {
        fn sig(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn f(&mut self) -> f32 {
            (self.sig() % 2001) as f32 / 500.0 - 2.0
        }
    }

    /// Expande `t` (con difusión) a la forma `sal` por índice general.
    fn expandir(t: &Tensor, sal: &[usize]) -> Vec<f32> {
        let n: usize = sal.iter().product();
        let r = sal.len();
        let mut p = vec![1usize; r - t.forma().len()];
        p.extend_from_slice(t.forma());
        let mut out = Vec::with_capacity(n);
        for g in 0..n {
            let (mut rest, mut off, mut acc) = (g, 0usize, 1usize);
            for j in (0..r).rev() {
                let idx = rest % sal[j];
                rest /= sal[j];
                if p[j] != 1 {
                    off += idx * acc;
                }
                acc *= p[j];
            }
            out.push(t.f32s()[off]);
        }
        out
    }

    fn referencia(prog: &Programa, ts: &[&Tensor], sal: &[usize]) -> Vec<f32> {
        let full: Vec<Vec<f32>> = ts.iter().map(|t| expandir(t, sal)).collect();
        let mut acc = full[0].clone();
        let cab = acc.clone();
        for p in &prog.pasos {
            match p {
                Paso::Bin { f, rhs, acc_izq } => {
                    for k in 0..acc.len() {
                        let b = match rhs {
                            Rhs::Const(c) => *c,
                            Rhs::Cabeza => cab[k],
                            Rhs::Ent(i) => full[*i][k],
                        };
                        let (x, y) = if *acc_izq { (acc[k], b) } else { (b, acc[k]) };
                        acc[k] = match f {
                            Aritm::Suma => x + y,
                            Aritm::Resta => x - y,
                            Aritm::Producto => x * y,
                            Aritm::Division => x / y,
                        };
                    }
                }
                Paso::Un(u) => {
                    let t = acc.clone();
                    unaria_f32(*u, &t, &mut acc);
                }
                Paso::Relu => acc.iter_mut().for_each(|v| *v = if *v > 0.0 { *v } else { 0.0 }),
                Paso::Raiz => acc.iter_mut().for_each(|v| *v = v.sqrt()),
                Paso::Cuadrado => acc.iter_mut().for_each(|v| *v = *v * *v),
                Paso::Abs => acc.iter_mut().for_each(|v| *v = v.abs()),
            }
        }
        acc
    }

    fn forma_azar(az: &mut Azar, sal: &[usize]) -> Vec<usize> {
        let mut f: Vec<usize> = sal.iter().map(|&d| if d == 1 || az.sig() % 2 == 0 { d } else { 1 }).collect();
        // recorta ceros iniciales de unos con probabilidad
        while f.len() > 1 && f[0] == 1 && az.sig() % 2 == 0 {
            f.remove(0);
        }
        f
    }

    fn comprobar(az: &mut Azar, sal: &[usize], cabeza_llena: bool) -> bool {
        let prog = Programa {
            pasos: vec![
                Paso::Bin { f: Aritm::Producto, rhs: Rhs::Ent(1), acc_izq: true },
                Paso::Bin { f: Aritm::Suma, rhs: Rhs::Ent(2), acc_izq: true },
                Paso::Un(Unaria::Tanh),
                Paso::Bin { f: Aritm::Resta, rhs: Rhs::Ent(3), acc_izq: false },
                Paso::Bin { f: Aritm::Suma, rhs: Rhs::Cabeza, acc_izq: true },
                Paso::Bin { f: Aritm::Division, rhs: Rhs::Const(3.0), acc_izq: true },
            ],
            n_ent: 4,
        };
        let mut formas: Vec<Vec<usize>> = (0..4).map(|_| forma_azar(az, sal)).collect();
        if cabeza_llena {
            formas[0] = sal.to_vec();
        }
        // la salida es el broadcast de todas
        let mut s = formas[0].clone();
        for f in &formas[1..] {
            s = forma_broadcast(&s, f).unwrap();
        }
        if cabeza_llena {
            assert_eq!(s, sal);
        }
        let ts: Vec<Tensor> = formas
            .iter()
            .map(|f| {
                let n: usize = f.iter().product();
                let d: Vec<f32> = (0..n).map(|_| az.f()).collect();
                Tensor::desde_f32(f, &d).unwrap()
            })
            .collect();
        let refs: Vec<&Tensor> = ts.iter().collect();
        let esperado = referencia(&prog, &refs, &s);
        match prog.correr(&refs) {
            None => false,
            Some(r) => {
                let r = r.unwrap();
                assert_eq!(r.forma(), &s[..], "forma");
                for (k, (a, b)) in r.f32s().iter().zip(&esperado).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "elemento {k} salida {s:?} formas {formas:?}");
                }
                true
            }
        }
    }

    #[test]
    fn general_bordes_y_azar() {
        let mut az = Azar(7);
        let dimsp = [1usize, 2, 3, 5, 8, 9, 17];
        let (mut hechos, mut caidas) = (0, 0);
        for rango in 1..=6usize {
            for _ in 0..150 {
                let mut sal: Vec<usize> = (0..rango).map(|_| dimsp[(az.sig() % 7) as usize]).collect();
                // limita el tamaño total
                while sal.iter().product::<usize>() > 6000 {
                    let j = (az.sig() as usize) % rango;
                    sal[j] = 1.max(sal[j] / 2);
                }
                for llena in [true, false] {
                    if comprobar(&mut az, &sal, llena) {
                        hechos += 1;
                    } else {
                        caidas += 1;
                    }
                }
            }
        }
        assert!(hechos > 300, "hechos {hechos} caidas {caidas}");
    }

    #[test]
    fn general_formas_de_swin() {
        let mut az = Azar(11);
        // escala [6,1,1], sesgo [1,6,16,16] contra [4,6,16,16]; máscara [1,4,1,16,16] contra [1,4,6,16,16]
        for (sal, a, b, c) in [
            (vec![4usize, 6, 16, 16], vec![6usize, 1, 1], vec![1usize, 6, 16, 16], vec![4usize, 6, 16, 16]),
            (vec![1, 4, 6, 16, 16], vec![6, 1, 1], vec![1, 4, 1, 16, 16], vec![1, 4, 6, 16, 16]),
            (vec![1, 121, 512], vec![1, 121, 1], vec![512], vec![1, 121, 512]),
        ] {
            let prog = Programa {
                pasos: vec![
                    Paso::Bin { f: Aritm::Producto, rhs: Rhs::Ent(1), acc_izq: true },
                    Paso::Bin { f: Aritm::Suma, rhs: Rhs::Ent(2), acc_izq: true },
                    Paso::Bin { f: Aritm::Suma, rhs: Rhs::Ent(3), acc_izq: true },
                ],
                n_ent: 4,
            };
            let mk = |f: &Vec<usize>, az: &mut Azar| {
                let n: usize = f.iter().product();
                let d: Vec<f32> = (0..n).map(|_| az.f()).collect();
                Tensor::desde_f32(f, &d).unwrap()
            };
            let ts = vec![mk(&sal, &mut az), mk(&a, &mut az), mk(&b, &mut az), mk(&c, &mut az)];
            let refs: Vec<&Tensor> = ts.iter().collect();
            let esperado = referencia(&prog, &refs, &sal);
            let r = prog.correr(&refs).expect("debe encajar").unwrap();
            assert!(r.f32s().iter().zip(&esperado).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }
}
