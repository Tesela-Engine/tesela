//! Pasada de fusión de pasos elementales, después de la de convoluciones: reconoce las cadenas de operaciones por
//! elemento (`elemental`) y la LayerNorm de nueve nodos (`layernorm`) y las sustituye por un solo nodo. Cada nodo fundido
//! conserva los originales como respaldo para las formas que la ruta fundida no cubre.
use std::collections::HashMap;

use ir::{Grafo, Nodo, Op, OpGeneral, ValorId};
use nucleo::{DType, Resultado, Tensor};
use ops_ref::{Operacion, Registro};
use rutinas::Unaria;

use crate::elemental::{Fuente, OpCadena, Paso, Programa, Rhs, Secuencia};
use crate::layernorm::LayerNormRapida;
use crate::norma_l2::NormaL2;
use crate::atencion::AtencionTeselas;
use crate::rapidas::{Aritm, MatMulEpi, ParteProy, PasoEpi, ProyeccionesJuntas, Vistas};

/// Cuántos nodos se fundieron y en cuántos nodos nuevos.
#[derive(Default, Debug, Clone, Copy)]
pub struct InformeFusion {
    pub cadenas: usize,
    pub layernorm: usize,
    pub norma_l2: usize,
    pub matmul_sesgo: usize,
    pub nodos_quitados: usize,
}

struct Ctx<'a> {
    g: &'a Grafo,
    usos: Vec<usize>,
    usuarios: Vec<Vec<usize>>,
}

impl Ctx<'_> {
    fn cte(&self, v: ValorId) -> Option<&Tensor> {
        self.g.constantes.get(&v)
    }
    fn escalar(&self, v: ValorId) -> Option<f32> {
        // Rango <= 1: con rango mayor la constante sube el rango de la salida y deja de ser un escalar para la fusión.
        self.cte(v).filter(|t| t.dtype() == DType::F32 && t.len() == 1 && t.rango() <= 1).map(|t| t.f32s()[0])
    }
    fn es_f32(&self, v: ValorId) -> bool {
        self.g.valores[v].dtype == Some(DType::F32) || self.cte(v).is_some_and(|t| t.dtype() == DType::F32)
    }
    /// Elementos si la forma es toda fija.
    fn elems(&self, v: ValorId) -> Option<usize> {
        if let Some(t) = self.cte(v) {
            return Some(t.len());
        }
        let f = self.g.valores[v].forma.as_ref()?;
        f.iter().map(|d| d.fijo()).try_fold(1usize, |a, d| d.map(|d| a * d))
    }
    /// Único consumidor de `v` (y que `v` no sea salida del grafo).
    fn unico_uso(&self, v: ValorId) -> Option<usize> {
        (self.usos[v] == 1 && self.usuarios[v].len() == 1).then(|| self.usuarios[v][0])
    }
}

fn exponente_dos(c: &Ctx, n: &Nodo) -> bool {
    n.entradas.len() == 2
        && n.entradas[1].and_then(|e| c.cte(e)).is_some_and(|t| {
            t.len() == 1
                && match t.dtype() {
                    DType::F32 => t.f32s()[0] == 2.0,
                    DType::I64 => t.i64s()[0] == 2,
                    _ => false,
                }
        })
}

fn es_tanh(n: &Nodo) -> bool {
    matches!(&n.op, Op::General(og) if og.tipo == "Tanh")
}

fn es_abs(n: &Nodo) -> bool {
    matches!(&n.op, Op::General(og) if og.tipo == "Abs")
}

/// ¿Es un paso elemental fundible? Devuelve su clase.
fn elegible(c: &Ctx, n: &Nodo) -> bool {
    if n.salidas.len() != 1 || !c.es_f32(n.salidas[0]) {
        return false;
    }
    match &n.op {
        Op::Add | Op::Sub | Op::Mul | Op::Div => n.entradas.len() == 2 && n.entradas[0].is_some() && n.entradas[1].is_some() && n.entradas[0] != n.entradas[1],
        Op::Erf | Op::Sigmoid | Op::Relu | Op::Sqrt => n.entradas.len() == 1 && n.entradas[0].is_some(),
        Op::Pow => exponente_dos(c, n),
        _ => (es_tanh(n) || es_abs(n)) && n.entradas.len() == 1 && n.entradas[0].is_some(),
    }
}

fn aritm(op: &Op) -> Option<Aritm> {
    match op {
        Op::Add => Some(Aritm::Suma),
        Op::Sub => Some(Aritm::Resta),
        Op::Mul => Some(Aritm::Producto),
        Op::Div => Some(Aritm::Division),
        _ => None,
    }
}

fn construir_secuencia(g: &Grafo, reg: &Registro, miembros: &[usize], ext: &[ValorId]) -> Option<Secuencia> {
    let mut nodos = Vec::new();
    let mut pos: HashMap<ValorId, usize> = HashMap::new();
    for (j, &k) in miembros.iter().enumerate() {
        let n = &g.nodos[k];
        let op = reg.crear(n).ok()?;
        let mut ins = Vec::new();
        for e in &n.entradas {
            ins.push(match e {
                None => None,
                Some(v) => Some(if let Some(&p) = pos.get(v) {
                    Fuente::Prev(p)
                } else if let Some(i) = ext.iter().position(|x| x == v) {
                    Fuente::Ext(i)
                } else if let Some(t) = g.constantes.get(v) {
                    Fuente::Cte(t.clone())
                } else {
                    return None;
                }),
            });
        }
        nodos.push((op, ins));
        pos.insert(n.salidas[0], j);
    }
    Some(Secuencia { nodos })
}

/// Cadena que parte del nodo `k`: índices de los nodos, valor de partida, entradas externas y programa.
fn cadena_desde(c: &Ctx, ocupado: &[bool], ops: &[Option<Box<dyn Operacion>>], k: usize) -> Option<(Vec<usize>, Vec<ValorId>, Programa)> {
    let g = c.g;
    let libre = |i: usize| !ocupado[i] && ops[i].is_none() && elegible(c, &g.nodos[i]);
    if !libre(k) {
        return None;
    }
    let mut miembros = vec![k];
    let mut cur = g.nodos[k].salidas[0];
    while let Some(sig) = c.unico_uso(cur) {
        if !libre(sig) || g.nodos[sig].entradas.iter().filter(|e| **e == Some(cur)).count() != 1 {
            break;
        }
        miembros.push(sig);
        cur = g.nodos[sig].salidas[0];
    }
    if miembros.len() < 2 {
        return None;
    }
    let primero = &g.nodos[k];
    let (cabeza, mut pasos) = if primero.entradas.len() == 1 {
        (primero.entradas[0].unwrap(), Vec::new())
    } else {
        let (a, b) = (primero.entradas[0].unwrap(), primero.entradas[1].unwrap());
        let es_cte = |v: ValorId| c.cte(v).is_some();
        let a_cabeza = if es_cte(a) != es_cte(b) {
            !es_cte(a)
        } else {
            match (c.elems(a), c.elems(b)) {
                (Some(x), Some(y)) => x >= y,
                (None, Some(_)) => true,
                (Some(_), None) => false,
                _ => true,
            }
        };
        (if a_cabeza { a } else { b }, Vec::new())
    };
    let mut ext: Vec<ValorId> = vec![cabeza];
    let mut cur = cabeza;
    for (idx, &m) in miembros.iter().enumerate() {
        let n = &g.nodos[m];
        let paso = match &n.op {
            Op::Erf => Paso::Un(Unaria::Erf),
            Op::Sigmoid => Paso::Un(Unaria::Sigmoide),
            Op::Relu => Paso::Relu,
            Op::Sqrt => Paso::Raiz,
            Op::Pow => Paso::Cuadrado,
            _ if es_tanh(n) => Paso::Un(Unaria::Tanh),
            _ if es_abs(n) => Paso::Abs,
            op => {
                let f = aritm(op)?;
                let (a, b) = (n.entradas[0].unwrap(), n.entradas[1].unwrap());
                let (otro, acc_izq) = if idx == 0 {
                    if a == cabeza { (b, true) } else { (a, false) }
                } else if a == cur {
                    (b, true)
                } else {
                    (a, false)
                };
                let rhs = if otro == cabeza {
                    Rhs::Cabeza
                } else if let Some(v) = c.escalar(otro) {
                    Rhs::Const(v)
                } else {
                    let i = match ext.iter().position(|x| *x == otro) {
                        Some(i) => i,
                        None => {
                            ext.push(otro);
                            ext.len() - 1
                        }
                    };
                    Rhs::Ent(i)
                };
                Paso::Bin { f, rhs, acc_izq }
            }
        };
        pasos.push(paso);
        cur = n.salidas[0];
    }
    let n_ent = ext.len();
    Some((miembros, ext, Programa { pasos, n_ent }))
}

fn ejes_ultimo(c: &Ctx, n: &Nodo, rango: Option<usize>) -> bool {
    let Op::ReduceMean { ejes, mantener_dims, .. } = &n.op else { return false };
    if !*mantener_dims {
        return false;
    }
    let ult = rango.map_or(i64::MIN, |r| r as i64 - 1);
    match ejes {
        Some(e) => e.len() == 1 && (e[0] == -1 || e[0] == ult),
        None => n.entradas.get(1).copied().flatten().and_then(|v| c.cte(v)).is_some_and(|t| t.dtype() == DType::I64 && t.len() == 1 && (t.i64s()[0] == -1 || t.i64s()[0] == ult)),
    }
}

struct Ln {
    miembros: Vec<usize>,
    ext: Vec<ValorId>,
    eps: f32,
    g: bool,
    b: bool,
}

fn ln_desde(c: &Ctx, ocupado: &[bool], ops: &[Option<Box<dyn Operacion>>], k: usize) -> Option<Ln> {
    let g = c.g;
    let libre = |i: usize| !ocupado[i] && ops[i].is_none();
    let n1 = &g.nodos[k];
    if !libre(k) || !matches!(n1.op, Op::ReduceMean { .. }) {
        return None;
    }
    let x = n1.entradas.first().copied().flatten()?;
    if !c.es_f32(x) {
        return None;
    }
    let rango = g.valores[x].forma.as_ref().map(|f| f.len());
    if !ejes_ultimo(c, n1, rango) {
        return None;
    }
    let m = n1.salidas[0];
    let s = c.unico_uso(m)?;
    let ns = &g.nodos[s];
    if !libre(s) || !matches!(ns.op, Op::Sub) || ns.entradas != [Some(x), Some(m)] {
        return None;
    }
    let so = ns.salidas[0];
    if c.usos[so] != 2 || c.usuarios[so].len() != 2 {
        return None;
    }
    let (u0, u1) = (c.usuarios[so][0], c.usuarios[so][1]);
    let (p, d) = if matches!(g.nodos[u0].op, Op::Pow) { (u0, u1) } else { (u1, u0) };
    let (np, nd) = (&g.nodos[p], &g.nodos[d]);
    if !libre(p) || !libre(d) || !matches!(np.op, Op::Pow) || !matches!(nd.op, Op::Div) || np.entradas.first() != Some(&Some(so)) || !exponente_dos(c, np) {
        return None;
    }
    let po = np.salidas[0];
    let v = c.unico_uso(po)?;
    let nv = &g.nodos[v];
    if !libre(v) || nv.entradas.first() != Some(&Some(po)) || !ejes_ultimo(c, nv, rango) {
        return None;
    }
    let vo = nv.salidas[0];
    let a = c.unico_uso(vo)?;
    let na = &g.nodos[a];
    if !libre(a) || !matches!(na.op, Op::Add) || na.entradas.len() != 2 {
        return None;
    }
    let eps_id = if na.entradas[0] == Some(vo) { na.entradas[1]? } else { na.entradas[0]? };
    let eps = c.escalar(eps_id)?;
    let ao = na.salidas[0];
    let q = c.unico_uso(ao)?;
    let nq = &g.nodos[q];
    if !libre(q) || !matches!(nq.op, Op::Sqrt) {
        return None;
    }
    let qo = nq.salidas[0];
    if c.unico_uso(qo)? != d || nd.entradas != [Some(so), Some(qo)] {
        return None;
    }
    let mut miembros = vec![k, s, p, v, a, q, d];
    let mut cur = nd.salidas[0];
    let mut ext = vec![x];
    let (mut tg, mut tb) = (false, false);
    let afin = |idx: usize, cur: ValorId, op_ok: fn(&Op) -> bool| -> Option<ValorId> {
        let n = &g.nodos[idx];
        if !libre(idx) || !op_ok(&n.op) || n.entradas.len() != 2 || !c.es_f32(n.salidas[0]) {
            return None;
        }
        let otro = if n.entradas[0] == Some(cur) { n.entradas[1]? } else if n.entradas[1] == Some(cur) { n.entradas[0]? } else { return None };
        let t = c.cte(otro)?;
        (t.dtype() == DType::F32 && t.rango() == 1 && t.len() >= 2).then_some(otro)
    };
    if let Some(mu) = c.unico_uso(cur)
        && let Some(gm) = afin(mu, cur, |o| matches!(o, Op::Mul))
    {
        ext.push(gm);
        miembros.push(mu);
        cur = g.nodos[mu].salidas[0];
        tg = true;
    }
    if let Some(au) = c.unico_uso(cur)
        && let Some(bt) = afin(au, cur, |o| matches!(o, Op::Add))
    {
        ext.push(bt);
        miembros.push(au);
        tb = true;
    }
    Some(Ln { miembros, ext, eps, g: tg, b: tb })
}


struct L2 {
    miembros: Vec<usize>,
    x: ValorId,
    minimo: f32,
}

fn es_general(n: &Nodo, tipo: &str) -> bool {
    matches!(&n.op, Op::General(og) if og.tipo == tipo)
}

/// `Abs, Pow(2), ReduceSum(-1), Pow(0.5), Clip(min), Div(x, .)` (normalización L2 de la atención coseno).
fn l2_desde(c: &Ctx, ocupado: &[bool], ops: &[Option<Box<dyn Operacion>>], k: usize) -> Option<L2> {
    let g = c.g;
    let libre = |i: usize| !ocupado[i] && ops[i].is_none();
    let n0 = &g.nodos[k];
    if !libre(k) || !es_abs(n0) || n0.entradas.len() != 1 || n0.salidas.len() != 1 {
        return None;
    }
    let x = n0.entradas[0]?;
    if !c.es_f32(x) || c.cte(x).is_some() {
        return None;
    }
    let rango = g.valores[x].forma.as_ref().map(|f| f.len())?;
    let p = c.unico_uso(n0.salidas[0])?;
    let np = &g.nodos[p];
    if !libre(p) || !matches!(np.op, Op::Pow) || np.entradas.first() != Some(&Some(n0.salidas[0])) || !exponente_dos(c, np) {
        return None;
    }
    let r = c.unico_uso(np.salidas[0])?;
    let nr = &g.nodos[r];
    let Op::General(og) = &nr.op else { return None };
    let ultimo_eje = |a: i64| a == -1 || a == rango as i64 - 1;
    let eje_ok = if nr.opset >= 13 {
        nr.entradas.len() == 2 && nr.entradas[1].and_then(|e| c.cte(e)).is_some_and(|t| t.dtype() == DType::I64 && t.len() == 1 && ultimo_eje(t.i64s()[0]))
    } else {
        nr.entradas.len() == 1 && og.enteros("axes").is_some_and(|a| a.len() == 1 && ultimo_eje(a[0]))
    };
    if !libre(r) || og.tipo != "ReduceSum" || nr.salidas.len() != 1 || !eje_ok || og.entero("keepdims").unwrap_or(1) == 0 {
        return None;
    }
    let w = c.unico_uso(nr.salidas[0])?;
    let nw = &g.nodos[w];
    let medio = nw.entradas.get(1).copied().flatten().and_then(|v| c.escalar(v));
    if !libre(w) || !matches!(nw.op, Op::Pow) || nw.entradas.len() != 2 || nw.entradas[0] != Some(nr.salidas[0]) || medio != Some(0.5) {
        return None;
    }
    let cl = c.unico_uso(nw.salidas[0])?;
    let ncl = &g.nodos[cl];
    if !libre(cl) || !es_general(ncl, "Clip") || ncl.entradas.first() != Some(&Some(nw.salidas[0])) || ncl.salidas.len() != 1 {
        return None;
    }
    if ncl.entradas.len() > 3 || ncl.entradas.get(2).copied().flatten().is_some() {
        return None;
    }
    let minimo = ncl.entradas.get(1).copied().flatten().and_then(|v| c.escalar(v))?;
    let d = c.unico_uso(ncl.salidas[0])?;
    let nd = &g.nodos[d];
    if !libre(d) || !matches!(nd.op, Op::Div) || nd.entradas != [Some(x), Some(ncl.salidas[0])] || !c.es_f32(nd.salidas[0]) {
        return None;
    }
    Some(L2 { miembros: vec![k, p, r, w, cl, d], x, minimo })
}

/// `TESELA_SIN_CADENA_EPI=1`: no absorbe la cadena elemental en el epílogo del MatMul (para comparar).
fn sin_cadena_epi() -> bool {
    // Con un solo hilo no hay llamadas al pool que ahorrar y el epílogo interpretado cuesta más que la pasada suelta (medido).
    entorno::var_os("SIN_CADENA_EPI").is_some() || crate::rapidas::hilos() <= 1
}

/// Pasos por escalar constante o por vector constante que cuelgan de `cur` (único uso en cada eslabón): los agrega a
/// `miembros` y los vectores a `ext` (los de `ext[base..]` son los que indexa `PasoEpi::fila`). Devuelve los pasos y el
/// último valor.
fn recoger_pasos(c: &Ctx, g: &Grafo, ocupado: &[bool], ops: &[Option<Box<dyn Operacion>>], miembros: &mut Vec<usize>, ext: &mut Vec<ValorId>, base: usize, mut cur: ValorId) -> (Vec<PasoEpi>, ValorId) {
    let mut pasos: Vec<PasoEpi> = Vec::new();
    while let Some(u) = c.unico_uso(cur) {
        let nu = &g.nodos[u];
        if ocupado[u] || ops[u].is_some() || nu.entradas.len() != 2 || nu.entradas[0] == nu.entradas[1] || !c.es_f32(nu.salidas[0]) {
            break;
        }
        let Some(f) = aritm(&nu.op) else { break };
        let (otro, acc_izq) = if nu.entradas[0] == Some(cur) { (nu.entradas[1], true) } else { (nu.entradas[0], false) };
        let Some(otro) = otro else { break };
        if let Some(v) = c.escalar(otro) {
            pasos.push(PasoEpi { f, fila: None, c: v, acc_izq });
        } else if c.cte(otro).is_some_and(|t| t.dtype() == DType::F32 && t.rango() == 1 && t.len() >= 2) {
            let i = match ext[base..].iter().position(|x| *x == otro) {
                Some(i) => i,
                None => {
                    ext.push(otro);
                    ext.len() - 1 - base
                }
            };
            pasos.push(PasoEpi { f, fila: Some(i), c: 0.0, acc_izq });
        } else {
            break;
        }
        miembros.push(u);
        cur = nu.salidas[0];
    }
    (pasos, cur)
}

/// `B` mínima (elementos) de una proyección para juntarla con otras de la misma entrada.
const MIN_B_JUNTA: usize = 1 << 12;

/// `TESELA_SIN_QKV=1`: no junta las proyecciones que comparten entrada.
fn sin_qkv() -> bool {
    entorno::var_os("SIN_QKV").is_some()
}

struct ParteCand {
    miembros: Vec<usize>,
    pasos: Vec<PasoEpi>,
    filas: Vec<Vec<f32>>,
    cur: ValorId,
    b: Tensor,
}

/// `TESELA_SIN_EPI_BF16=1`: el MatMul bf16 de B constante no se funde con su epílogo (para comparar).
fn sin_epi_bf16() -> bool {
    entorno::var_os("SIN_EPI_BF16").is_some() || crate::bf16::Bordes::de_env() != crate::bf16::Bordes::default()
}

/// `TESELA_SIN_VISTAS=1`: no lee los operandos del MatMul con pasos de fila (conserva los Transpose).
fn sin_vistas() -> bool {
    entorno::var_os("SIN_VISTAS").is_some()
}

/// `perm` (de un Transpose) como permutación válida de `rango` ejes (el rango debe conocerse).
fn perm_valida(p: &[i64], rango: Option<usize>) -> Option<Vec<usize>> {
    let r = rango?;
    let v: Vec<usize> = p.iter().map(|&i| usize::try_from(i).ok()).collect::<Option<_>>()?;
    crate::rapidas::es_permutacion(&v, r).then_some(v)
}

/// Si `v` sale de un Transpose f32 de un solo uso (el de este MatMul) y libre, devuelve (nodo, permutación, fuente).
fn transposicion(c: &Ctx, productor: &[Option<usize>], ocupado: &[bool], ops: &[Option<Box<dyn Operacion>>], v: ValorId, otros: [ValorId; 2]) -> Option<(usize, Vec<usize>, ValorId)> {
    if otros[0] == otros[1] {
        return None;
    }
    let nt = productor[v]?;
    let n = &c.g.nodos[nt];
    let Op::Transpose { perm: Some(p) } = &n.op else { return None };
    if ocupado[nt] || ops[nt].is_some() || n.entradas.len() != 1 || n.salidas.len() != 1 || c.unico_uso(v) != Some(c.usuarios[v][0]) {
        return None;
    }
    let src = n.entradas[0]?;
    if !c.es_f32(src) || c.cte(src).is_some() {
        return None;
    }
    let perm = perm_valida(p, c.g.valores[src].forma.as_ref().map(|f| f.len()))?;
    Some((nt, perm, src))
}

/// `TESELA_SIN_ATENCION=1`: no funde la atención en `AtencionTeselas` (para comparar).
fn sin_atencion() -> bool {
    entorno::var_os("SIN_ATENCION").is_some()
}

/// Una atención reconocida: nodos miembros en orden de ejecución, entradas externas (Q, K, V), pasos de escala entre
/// `Q·Kᵀ` y el Softmax, vistas y el índice del nodo que produce la salida.
struct AtencionHallada {
    miembros: Vec<usize>,
    ext: Vec<ValorId>,
    pasos: Vec<PasoEpi>,
    vistas: Vistas,
    perm_v: Option<Vec<usize>>,
    ultimo: usize,
    eje: i64,
    muertos: Vec<usize>,
    n_reshapes: usize,
    grupo_qk: Vec<usize>,
    grupo_pv: Vec<usize>,
    softmax: usize,
    reshapes: Vec<usize>,
}

/// `MatMul(Q, Kᵀ)` → pasos por escalar constante → `Softmax(-1)` → `MatMul(·, V)` (con Transpose de un solo uso en los
/// operandos y en la salida), todo de un solo uso y f32, partiendo del Softmax `s`. Nada más que la salida final puede
/// consumir `S`. Una máscara (suma de un tensor) o cualquier otro paso no lo cubre: no se funde.
fn atencion_desde(c: &Ctx, productor: &[Option<usize>], ocupado: &[bool], ops: &[Option<Box<dyn Operacion>>], s: usize) -> Option<AtencionHallada> {
    let g = c.g;
    let libre = |i: usize| !ocupado[i] && ops[i].is_none();
    let ns = &g.nodos[s];
    let Op::Softmax { eje } = &ns.op else { return None };
    if !libre(s) || ns.entradas.len() != 1 || ns.salidas.len() != 1 || !c.es_f32(ns.salidas[0]) {
        return None;
    }
    // El eje debe ser el último: -1, o el rango menos uno si la forma lo dice (p. ej. `axis = 2` en `[B·h, S, S]`).
    let rango = g.valores[ns.entradas[0]?].forma.as_ref().map(|f| f.len() as i64);
    // Antes del opset 13 el eje por omisión es 1 y el Softmax aplana desde el eje: solo vale el último, explícito.
    let ultimo_eje = match (*eje, rango) {
        (None, _) => ns.opset >= 13,
        (Some(-1), _) => true,
        (Some(e), Some(r)) => e == r - 1,
        // Rango desconocido: se comprueba al ejecutar (`AtencionTeselas::eje`).
        (Some(e), None) => e >= 0,
    };
    if !ultimo_eje {
        return None;
    }
    // Hacia atrás: pasos por escalar hasta el MatMul de Q·Kᵀ.
    let mut cur = ns.entradas[0]?;
    let mut pasos_rev: Vec<(usize, PasoEpi)> = Vec::new();
    let qk = loop {
        c.unico_uso(cur)?;
        let p = productor[cur]?;
        let np = &g.nodos[p];
        if !libre(p) || np.salidas.len() != 1 || !c.es_f32(np.salidas[0]) {
            return None;
        }
        if matches!(np.op, Op::MatMul) {
            break p;
        }
        let f = aritm(&np.op)?;
        if np.entradas.len() != 2 || np.entradas[0] == np.entradas[1] {
            return None;
        }
        let (e0, e1) = (np.entradas[0]?, np.entradas[1]?);
        let (src, k, acc_izq) = match (c.escalar(e0), c.escalar(e1)) {
            (None, Some(k)) => (e0, k, true),
            (Some(k), None) => (e1, k, false),
            _ => return None,
        };
        pasos_rev.push((p, PasoEpi { f, fila: None, c: k, acc_izq }));
        cur = src;
    };
    let nq = &g.nodos[qk];
    if nq.entradas.len() != 2 || nq.salidas.len() != 1 {
        return None;
    }
    let (a, b) = (nq.entradas[0]?, nq.entradas[1]?);
    if a == b || !c.es_f32(a) || !c.es_f32(b) || c.cte(a).is_some() || c.cte(b).is_some() {
        return None;
    }
    // Softmax -> MatMul(S, V)
    // Entre el Softmax y el MatMul de V puede haber Reshape de un solo uso (Whisper exporta los pesos de atención en 4D y los
    // vuelve a 3D). Otros consumidores solo valen si están muertos (ninguna salida usada ni del grafo): se quitan con la fusión.
    let muerto = |u: usize| libre(u) && !g.nodos[u].salidas.is_empty() && g.nodos[u].salidas.iter().all(|&o| c.usos[o] == 0);
    let mut cur_v = ns.salidas[0];
    let mut reshapes: Vec<usize> = Vec::new();
    let mut muertos: Vec<usize> = Vec::new();
    let pv = loop {
        if c.usos[cur_v] != c.usuarios[cur_v].len() {
            return None;
        }
        let (vivos, md): (Vec<usize>, Vec<usize>) = c.usuarios[cur_v].iter().copied().partition(|&u| !muerto(u));
        muertos.extend(md);
        let &[u] = vivos.as_slice() else { return None };
        let nu = &g.nodos[u];
        if libre(u) && matches!(nu.op, Op::Reshape { .. }) && nu.entradas.first() == Some(&Some(cur_v)) && nu.salidas.len() == 1 && c.es_f32(nu.salidas[0]) && !reshapes.contains(&u) {
            reshapes.push(u);
            cur_v = nu.salidas[0];
        } else {
            break u;
        }
    };
    let npv = &g.nodos[pv];
    if !libre(pv) || !matches!(npv.op, Op::MatMul) || npv.entradas.len() != 2 || npv.salidas.len() != 1 || !c.es_f32(npv.salidas[0]) {
        return None;
    }
    let (so, vv) = (npv.entradas[0]?, npv.entradas[1]?);
    if so != cur_v || vv == so || !c.es_f32(vv) || c.cte(vv).is_some() {
        return None;
    }
    let mut vistas = Vistas::default();
    let mut miembros: Vec<usize> = Vec::new();
    let mut grupo_qk: Vec<usize> = Vec::new();
    let mut grupo_pv: Vec<usize> = Vec::new();
    let (mut q_src, mut k_src, mut v_src) = (a, b, vv);
    let mut perm_v = None;
    if let Some((nt, perm, src)) = transposicion(c, productor, ocupado, ops, a, [a, b]) {
        miembros.push(nt);
        grupo_qk.push(nt);
        vistas.a = Some(perm);
        q_src = src;
    }
    if let Some((nt, perm, src)) = transposicion(c, productor, ocupado, ops, b, [a, b]) {
        miembros.push(nt);
        grupo_qk.push(nt);
        vistas.b = Some(perm);
        k_src = src;
    }
    if let Some((nt, perm, src)) = transposicion(c, productor, ocupado, ops, vv, [so, vv]) {
        miembros.push(nt);
        grupo_pv.push(nt);
        perm_v = Some(perm);
        v_src = src;
    }
    miembros.push(qk);
    grupo_qk.push(qk);
    let mut pasos = Vec::new();
    for (p, paso) in pasos_rev.into_iter().rev() {
        miembros.push(p);
        grupo_qk.push(p);
        pasos.push(paso);
    }
    miembros.push(s);
    miembros.extend(&reshapes);
    miembros.push(pv);
    grupo_pv.push(pv);
    let mut ultimo = pv;
    let salida = npv.salidas[0];
    if let Some(u) = c.unico_uso(salida)
        && libre(u)
        && !miembros.contains(&u)
        && let Op::Transpose { perm: Some(p) } = &g.nodos[u].op
        && g.nodos[u].entradas.len() == 1
        && g.nodos[u].salidas.len() == 1
        && c.es_f32(g.nodos[u].salidas[0])
        && let Some(perm) = perm_valida(p, g.valores[salida].forma.as_ref().map(|f| f.len()))
    {
        vistas.c = Some(perm);
        miembros.push(u);
        grupo_pv.push(u);
        ultimo = u;
    }
    let mut ext = vec![q_src, k_src, v_src];
    // La forma destino de cada Reshape entra como entrada externa: la ruta fundida comprueba en ejecución que el último
    // devuelva `S` tal cual (los Reshape son transparentes), y la secuencia de respaldo los necesita.
    for &r in &reshapes {
        ext.push(g.nodos[r].entradas.get(1).copied().flatten()?);
    }
    if (0..ext.len()).any(|i| (0..i).any(|j| ext[i] == ext[j])) {
        return None;
    }
    Some(AtencionHallada { miembros, ext, pasos, vistas, perm_v, ultimo, eje: eje.unwrap_or(-1), muertos, n_reshapes: reshapes.len(), grupo_qk, grupo_pv, softmax: s, reshapes })
}

/// Respaldo de `AtencionTeselas`: los mismos nodos que la ruta rápida habría producido sin esta fusión (un `MatMulEpi` para
/// `Q·Kᵀ` con su escala, el Softmax, los Reshape y un `MatMulEpi` para `·V`), para que las atenciones chicas no pierdan las
/// vistas ni el epílogo.
fn respaldo_atencion(g: &Grafo, reg: &Registro, at: &AtencionHallada) -> Option<Secuencia> {
    let ns = &g.nodos[at.softmax];
    let qk = *at.grupo_qk.iter().find(|&&k| matches!(g.nodos[k].op, Op::MatMul))?;
    let pv = *at.grupo_pv.iter().find(|&&k| matches!(g.nodos[k].op, Op::MatMul))?;
    let (q_src, k_src, v_src) = (at.ext[0], at.ext[1], at.ext[2]);
    let s_in = g.nodos[*at.reshapes.last().unwrap_or(&at.softmax)].salidas[0];
    let r1 = construir_secuencia(g, reg, &at.grupo_qk, &[q_src, k_src])?;
    let r2 = construir_secuencia(g, reg, &at.grupo_pv, &[s_in, v_src])?;
    let v1 = Vistas { a: at.vistas.a.clone(), b: at.vistas.b.clone(), c: None };
    let v2 = Vistas { a: None, b: at.perm_v.clone(), c: at.vistas.c.clone() };
    let mm1 = MatMulEpi::nuevo(reg.crear(&g.nodos[qk]).ok()?, at.pasos.clone(), None, 0, r1).con_vistas(v1);
    let mm2 = MatMulEpi::nuevo(reg.crear(&g.nodos[pv]).ok()?, Vec::new(), None, 0, r2).con_vistas(v2);
    let mut nodos: Vec<(Box<dyn Operacion>, Vec<Option<Fuente>>)> = vec![(Box::new(mm1), vec![Some(Fuente::Ext(0)), Some(Fuente::Ext(1))])];
    nodos.push((reg.crear(ns).ok()?, vec![Some(Fuente::Prev(0))]));
    for (i, &r) in at.reshapes.iter().enumerate() {
        nodos.push((reg.crear(&g.nodos[r]).ok()?, vec![Some(Fuente::Prev(nodos.len() - 1)), Some(Fuente::Ext(3 + i))]));
    }
    nodos.push((Box::new(mm2), vec![Some(Fuente::Prev(nodos.len() - 1)), Some(Fuente::Ext(2))]));
    Some(Secuencia { nodos })
}

/// `Expand(n, Shape)` cuyo único consumidor es una aritmética binaria con `y` sobra: la difusión de la
/// aritmética da la misma forma y los mismos valores (`broadcast(y, broadcast(n, y)) == broadcast(n, y)`), y se ahorra
/// la copia expandida (tiempo y RAM). Es la normalización L2 de la atención coseno (`x / norma.expand_as(x)`). Devuelve
/// cuántos `Expand` quitó; `ops` queda alineado con `g.nodos`.
fn quitar_expand_sobrante(g: &mut Grafo, ops: &mut Vec<Option<Box<dyn Operacion>>>) -> usize {
    if sin_quitar_expand() {
        return 0;
    }
    let mut usos = vec![0usize; g.valores.len()];
    let mut productor: Vec<Option<usize>> = vec![None; g.valores.len()];
    let mut consumidor: Vec<Option<usize>> = vec![None; g.valores.len()];
    for (k, nodo) in g.nodos.iter().enumerate() {
        for e in nodo.entradas.iter().flatten() {
            usos[*e] += 1;
            consumidor[*e] = Some(k);
        }
        for &o in &nodo.salidas {
            productor[o] = Some(k);
        }
    }
    for &s in &g.salidas {
        usos[s] += 1;
    }
    let mut quitar: Vec<usize> = Vec::new();
    let mut cambios: Vec<(usize, usize, ValorId)> = Vec::new();
    for (k, nodo) in g.nodos.iter().enumerate() {
        if !matches!(&nodo.op, Op::General(og) if og.tipo == "Expand") || nodo.entradas.len() != 2 || nodo.salidas.len() != 1 {
            continue;
        }
        let (Some(n), Some(forma)) = (nodo.entradas[0], nodo.entradas[1]) else { continue };
        let Some(ps) = productor[forma] else { continue };
        let Op::Shape { inicio: None, fin: None } = g.nodos[ps].op else { continue };
        let Some(Some(y)) = g.nodos[ps].entradas.first().copied() else { continue };
        let sal = nodo.salidas[0];
        let Some(u) = consumidor[sal].filter(|_| usos[sal] == 1) else { continue };
        let nu = &g.nodos[u];
        if !matches!(nu.op, Op::Add | Op::Sub | Op::Mul | Op::Div) || nu.entradas.len() != 2 || nu.salidas.len() != 1 {
            continue;
        }
        let pos = if nu.entradas[0] == Some(sal) && nu.entradas[1] == Some(y) {
            0
        } else if nu.entradas[1] == Some(sal) && nu.entradas[0] == Some(y) {
            1
        } else {
            continue;
        };
        if n == y || cambios.iter().any(|c| c.0 == u) {
            continue;
        }
        cambios.push((u, pos, n));
        quitar.push(k);
    }
    for &(u, pos, n) in &cambios {
        g.nodos[u].entradas[pos] = Some(n);
    }
    if quitar.is_empty() {
        return 0;
    }
    let viejos = std::mem::take(&mut g.nodos);
    let viejas_ops = std::mem::take(ops);
    for (k, (nodo, op)) in viejos.into_iter().zip(viejas_ops).enumerate() {
        if quitar.binary_search(&k).is_err() {
            g.nodos.push(nodo);
            ops.push(op);
        }
    }
    quitar.len()
}

fn sin_norma_l2() -> bool {
    entorno::var_os("SIN_NORMA_L2").is_some()
}

/// `TESELA_SIN_QUITAR_EXPAND=1`: deja los `Expand` (para comparar).
fn sin_quitar_expand() -> bool {
    entorno::var_os("SIN_QUITAR_EXPAND").is_some()
}

/// Aplica la pasada. `ops` va alineado con `g.nodos` (se completa con `None` si falta).
/// Con `respetar_bf16`, el MatMul de `B` constante no se fusiona con su epílogo: lo toma el camino bf16.
pub fn pasar(g: &mut Grafo, ops: &mut Vec<Option<Box<dyn Operacion>>>, reg: &Registro, respetar_bf16: bool) -> Resultado<InformeFusion> {
    ops.resize_with(g.nodos.len(), || None);
    let expand_quitados = quitar_expand_sobrante(g, ops);
    let n = g.nodos.len();
    let mut usos = vec![0usize; g.valores.len()];
    let mut usuarios: Vec<Vec<usize>> = vec![Vec::new(); g.valores.len()];
    for (k, nodo) in g.nodos.iter().enumerate() {
        for e in nodo.entradas.iter().flatten() {
            usos[*e] += 1;
            usuarios[*e].push(k);
        }
    }
    for &s in &g.salidas {
        usos[s] += 1;
    }
    let mut productor: Vec<Option<usize>> = vec![None; g.valores.len()];
    for (k, nodo) in g.nodos.iter().enumerate() {
        for &o in &nodo.salidas {
            productor[o] = Some(k);
        }
    }
    let mut ocupado = vec![false; n];
    // (índice del nodo donde se coloca el fundido, nodo, operación)
    let mut nuevos: HashMap<usize, (Nodo, Box<dyn Operacion>)> = HashMap::new();
    let mut inf = InformeFusion { nodos_quitados: expand_quitados, ..Default::default() };
    {
        let c = Ctx { g: &*g, usos, usuarios };
        for k in 0..n {
            if !sin_norma_l2()
                && let Some(l2) = l2_desde(&c, &ocupado, ops, k)
            {
                let Some(resp) = construir_secuencia(g, reg, &l2.miembros, &[l2.x]) else { continue };
                let ultimo = *l2.miembros.last().unwrap();
                let nodo = Nodo {
                    nombre: format!("normal2[{}]", g.nodos[l2.miembros[0]].nombre),
                    dominio: String::new(),
                    opset: g.nodos[ultimo].opset,
                    op: Op::General(OpGeneral { tipo: "NormaL2", atribs: Vec::new() }),
                    entradas: vec![Some(l2.x)],
                    salidas: g.nodos[ultimo].salidas.clone(),
                };
                for &m in &l2.miembros {
                    ocupado[m] = true;
                }
                inf.norma_l2 += 1;
                inf.nodos_quitados += l2.miembros.len() - 1;
                nuevos.insert(ultimo, (nodo, Box::new(NormaL2 { minimo: l2.minimo, resp })));
            }
        }
        for k in 0..n {
            if let Some(ln) = ln_desde(&c, &ocupado, ops, k) {
                let Some(resp) = construir_secuencia(g, reg, &ln.miembros, &ln.ext) else { continue };
                let ultimo = *ln.miembros.last().unwrap();
                let nodo = Nodo {
                    nombre: format!("layernorm[{}]", g.nodos[ln.miembros[0]].nombre),
                    dominio: String::new(),
                    opset: g.nodos[ultimo].opset,
                    op: Op::General(OpGeneral { tipo: "LayerNormRapida", atribs: Vec::new() }),
                    entradas: ln.ext.iter().map(|&v| Some(v)).collect(),
                    salidas: g.nodos[ultimo].salidas.clone(),
                };
                for &m in &ln.miembros {
                    ocupado[m] = true;
                }
                inf.layernorm += 1;
                inf.nodos_quitados += ln.miembros.len() - 1;
                nuevos.insert(ultimo, (nodo, Box::new(LayerNormRapida { eps: ln.eps, tiene_g: ln.g, tiene_b: ln.b, resp })));
            }
        }
        // MatMul de pesos constantes con la misma entrada (q, k, v) en un solo GEMM.
        if !sin_qkv() && !respetar_bf16 && rutinas::isa() != rutinas::Isa::Escalar {
            let mut grupos: Vec<(ValorId, Vec<ParteCand>)> = Vec::new();
            for k in 0..n {
                let nm = &g.nodos[k];
                if ocupado[k] || ops[k].is_some() || !matches!(nm.op, Op::MatMul) || nm.entradas.len() != 2 || nm.salidas.len() != 1 {
                    continue;
                }
                let (Some(a), Some(b)) = (nm.entradas[0], nm.entradas[1]) else { continue };
                let Some(bt) = c.cte(b).filter(|t| t.dtype() == DType::F32 && t.rango() == 2 && t.len() >= MIN_B_JUNTA) else { continue };
                if c.cte(a).is_some() || !c.es_f32(a) || !c.es_f32(nm.salidas[0]) {
                    continue;
                }
                let mut miembros = vec![k];
                let mut ext = vec![a];
                let (pasos, cur) = recoger_pasos(&c, g, &ocupado, ops, &mut miembros, &mut ext, 1, nm.salidas[0]);
                let filas: Vec<Vec<f32>> = ext[1..].iter().filter_map(|v| c.cte(*v).map(|t| t.f32s().to_vec())).collect();
                if filas.len() != ext.len() - 1 {
                    continue;
                }
                let cand = ParteCand { miembros, pasos, filas, cur, b: bt.clone() };
                match grupos.iter_mut().find(|(x, _)| *x == a) {
                    Some((_, v)) => v.push(cand),
                    None => grupos.push((a, vec![cand])),
                }
            }
            let nr = rutinas::ancho_panel_actual();
            for (a, cands) in grupos {
                // Solo caben juntas las del mismo tamaño (k y n).
                let mut resto = cands;
                while !resto.is_empty() {
                    let (kk, dp) = (resto[0].b.forma()[0], resto[0].b.forma()[1]);
                    let (mut grupo, otros): (Vec<ParteCand>, Vec<ParteCand>) = resto.into_iter().partition(|p| p.b.forma() == [kk, dp]);
                    resto = otros;
                    grupo.truncate(8);
                    if grupo.len() < 2 || dp % nr != 0 {
                        continue;
                    }
                    let np = grupo.len();
                    let mut cat = vec![0.0f32; kk * dp * np];
                    for (j, p) in grupo.iter().enumerate() {
                        let w = p.b.f32s();
                        for r in 0..kk {
                            cat[r * dp * np + j * dp..][..dp].copy_from_slice(&w[r * dp..][..dp]);
                        }
                    }
                    let Some(bp) = rutinas::empaquetar_b(kk, dp * np, &cat) else { continue };
                    let mut resp = Vec::new();
                    let mut ok = true;
                    for p in &grupo {
                        match construir_secuencia(g, reg, &p.miembros, &[a]) {
                            Some(r) => resp.push(r),
                            None => ok = false,
                        }
                    }
                    if !ok {
                        continue;
                    }
                    let primero = grupo.iter().map(|p| *p.miembros.last().unwrap()).min().unwrap();
                    let nodo = Nodo {
                        nombre: format!("qkv[{}]", g.nodos[grupo[0].miembros[0]].nombre),
                        dominio: String::new(),
                        opset: g.nodos[primero].opset,
                        op: Op::General(OpGeneral { tipo: "ProyeccionesJuntas", atribs: Vec::new() }),
                        entradas: vec![Some(a)],
                        salidas: grupo.iter().map(|p| p.cur).collect(),
                    };
                    let mut partes = Vec::new();
                    for p in grupo {
                        for &m in &p.miembros {
                            ocupado[m] = true;
                            inf.nodos_quitados += 1;
                        }
                        partes.push(ParteProy { pasos: p.pasos, filas: p.filas });
                    }
                    inf.nodos_quitados -= 1;
                    inf.matmul_sesgo += 1;
                    nuevos.insert(primero, (nodo, Box::new(ProyeccionesJuntas { bp: std::sync::Arc::new(bp), k: kk, dp, partes, resp })));
                }
            }
        }
        // atención por teselas de filas (sin materializar S). Un Softmax que decide un TopK/NMS o vive en un bucle usa
        // el umbral conservador (referencia f64): no se toca. Con pocos hilos la tesela no gana.
        let sensible = g.nodos.iter().any(|n| matches!(&n.op, Op::General(og) if matches!(og.tipo, "TopK" | "NonMaxSuppression" | "Loop" | "If" | "Scan")));
        if !sin_atencion() && !sensible && rutinas::isa() != rutinas::Isa::Escalar && (crate::rapidas::hilos() >= 4 || (respetar_bf16 && crate::atencion::atencion_bf16_activa())) {
            for s in 0..n {
                let Some(at) = atencion_desde(&c, &productor, &ocupado, ops, s) else { continue };
                let Some(resp) = respaldo_atencion(g, reg, &at) else { continue };
                let nodo = Nodo {
                    nombre: format!("atencion[{}]", g.nodos[s].nombre),
                    dominio: String::new(),
                    opset: g.nodos[at.ultimo].opset,
                    op: Op::General(OpGeneral { tipo: "AtencionTeselas", atribs: Vec::new() }),
                    entradas: at.ext.iter().map(|&v| Some(v)).collect(),
                    salidas: g.nodos[at.ultimo].salidas.clone(),
                };
                for &m in at.miembros.iter().chain(&at.muertos) {
                    ocupado[m] = true;
                }
                inf.matmul_sesgo += 1;
                inf.nodos_quitados += at.miembros.len() - 1 + at.muertos.len();
                nuevos.insert(at.ultimo, (nodo, Box::new(AtencionTeselas { pasos: at.pasos, vistas: at.vistas, perm_v: at.perm_v, eje: at.eje, n_reshapes: at.n_reshapes, resp, bf16: respetar_bf16 && crate::atencion::atencion_bf16_activa() })));
            }
        }
        for k in 0..n {
            let nm = &g.nodos[k];
            if ocupado[k] || ops[k].is_some() || !matches!(nm.op, Op::MatMul) || nm.entradas.len() != 2 || nm.salidas.len() != 1 {
                continue;
            }
            // el MatMul de B constante en bf16 se funde con su epílogo si el GEMM bf16 lo aplica por tramo (B ya empaquetada).
            // B se empaqueta SOLO cuando ya se decidió fundir (el empaquetado gasta el tope de compilación).
            let b_fija = respetar_bf16 && crate::bf16::es_matmul_constante(nm, &g.constantes);
            if b_fija && sin_epi_bf16() {
                continue;
            }
            let con_vistas = !sin_vistas() && !b_fija;
            let (Some(a), Some(b)) = (nm.entradas[0], nm.entradas[1]) else { continue };
            if !c.es_f32(a) || !c.es_f32(b) {
                continue;
            }
            // un operando que sale de un Transpose de un solo uso se lee con pasos de fila, sin trasponer antes.
            let mut vistas = Vistas::default();
            let mut miembros: Vec<usize> = Vec::new();
            let (mut a_src, mut b_src) = (a, b);
            if con_vistas {
                if let Some((nt, perm, src)) = transposicion(&c, &productor, &ocupado, ops, a, [a, b]) {
                    miembros.push(nt);
                    vistas.a = Some(perm);
                    a_src = src;
                }
                if let Some((nt, perm, src)) = transposicion(&c, &productor, &ocupado, ops, b, [a, b]) {
                    miembros.push(nt);
                    vistas.b = Some(perm);
                    b_src = src;
                }
            }
            miembros.push(k);
            // Pasos por escalar constante o por vector constante que cuelgan del producto.
            let mut ext = vec![a_src, b_src];
            let (pasos, mut cur) = recoger_pasos(&c, g, &ocupado, ops, &mut miembros, &mut ext, 2, nm.salidas[0]);
            // la cadena elemental (GELU, SiLU...) que cuelga del resultado también va al epílogo.
            let mut cadena: Option<Programa> = None;
            if !sin_cadena_epi() {
                for &u in &c.usuarios[cur] {
                    if let Some((mc, ec, prog)) = cadena_desde(&c, &ocupado, ops, u)
                        && ec.len() == 1
                        && ec[0] == cur
                        && mc.iter().all(|m| !miembros.contains(m))
                        && prog.pasos.iter().all(|p| !matches!(p, Paso::Bin { rhs: Rhs::Ent(_), .. }))
                        && c.usuarios[cur].iter().all(|x| mc.contains(x))
                        && c.usos[cur] == c.usuarios[cur].len()
                    {
                        miembros.extend(&mc);
                        cur = g.nodos[*mc.last().unwrap()].salidas[0];
                        cadena = Some(prog);
                        break;
                    }
                }
            }
            // La salida que solo va a un Transpose se escribe ya traspuesta.
            if con_vistas
                && let Some(u) = c.unico_uso(cur)
                && !ocupado[u]
                && ops[u].is_none()
                && !miembros.contains(&u)
                && let Op::Transpose { perm: Some(p) } = &g.nodos[u].op
                && g.nodos[u].entradas.len() == 1
                && g.nodos[u].salidas.len() == 1
                && c.es_f32(g.nodos[u].salidas[0])
                && let Some(perm) = perm_valida(p, g.valores[cur].forma.as_ref().map(|f| f.len()))
            {
                vistas.c = Some(perm);
                miembros.push(u);
            }
            if pasos.is_empty() && cadena.is_none() && !vistas.alguna() {
                continue;
            }
            let Some(resp) = construir_secuencia(g, reg, &miembros, &ext) else { continue };
            let Ok(fb) = reg.crear(nm) else { continue };
            let fija = if b_fija {
                let Some(f) = crate::bf16::empaquetar_constante(nm, &g.constantes) else { continue };
                Some(f)
            } else {
                None
            };
            let ultimo = *miembros.last().unwrap();
            let nodo = Nodo {
                nombre: format!("matmul_epi[{}]", nm.nombre),
                dominio: String::new(),
                opset: g.nodos[ultimo].opset,
                op: Op::General(OpGeneral { tipo: "MatMulEpilogo", atribs: Vec::new() }),
                entradas: ext.iter().map(|&v| Some(v)).collect(),
                salidas: g.nodos[ultimo].salidas.clone(),
            };
            for &m in &miembros {
                ocupado[m] = true;
            }
            inf.matmul_sesgo += 1;
            inf.nodos_quitados += miembros.len() - 1;
            let n_filas = ext.len() - 2;
            nuevos.insert(ultimo, (nodo, Box::new(MatMulEpi::nuevo(fb, pasos, cadena, n_filas, resp).con_vistas(vistas).con_fija(fija))));
        }
        for k in 0..n {
            if let Some((miembros, ext, prog)) = cadena_desde(&c, &ocupado, ops, k) {
                let Some(resp) = construir_secuencia(g, reg, &miembros, &ext) else { continue };
                let ultimo = *miembros.last().unwrap();
                let nodo = Nodo {
                    nombre: format!("cadena[{}..{}]", g.nodos[k].nombre, g.nodos[ultimo].nombre),
                    dominio: String::new(),
                    opset: g.nodos[ultimo].opset,
                    op: Op::General(OpGeneral { tipo: "CadenaElemental", atribs: Vec::new() }),
                    entradas: ext.iter().map(|&v| Some(v)).collect(),
                    salidas: g.nodos[ultimo].salidas.clone(),
                };
                for &m in &miembros {
                    ocupado[m] = true;
                }
                inf.cadenas += 1;
                inf.nodos_quitados += miembros.len() - 1;
                nuevos.insert(ultimo, (nodo, Box::new(OpCadena { prog, resp })));
            }
        }
    }
    if nuevos.is_empty() {
        return Ok(inf);
    }
    let viejos = std::mem::take(&mut g.nodos);
    let viejas_ops = std::mem::take(ops);
    for (k, (nodo, op)) in viejos.into_iter().zip(viejas_ops).enumerate() {
        if let Some((nn, no)) = nuevos.remove(&k) {
            g.nodos.push(nn);
            ops.push(Some(no));
        } else if !ocupado[k] {
            g.nodos.push(nodo);
            ops.push(op);
        }
    }
    Ok(inf)
}
