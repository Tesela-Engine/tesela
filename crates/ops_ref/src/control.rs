//! Flujo de control con subgrafos: If y Loop. Cada subgrafo se compila a un `SubPlan` (nodos ya ordenados con sus
//! operaciones del registro de referencia) y se corre nodo a nodo, sin plegado ni liberación anticipada.
//!
//! Los valores del ámbito exterior que usa un subgrafo llegan como entradas finales del nodo (las agrega el IR
//! en `Grafo::desde_onnx`, atributo `__capturas`).

use std::collections::BTreeMap;

use ir::{Grafo, InfoTensor, Nodo, Op, OpGeneral, ValorId};
use nucleo::{DType, Resultado, Tensor};
use onnx::proto::type_proto::Value as ValorTipo;

use crate::general::{Val, desde_valores, enteros_de, valores};
use crate::registro::{Operacion, Registro};
use crate::util::*;

const MAX_ITERACIONES: i64 = 1 << 22;

thread_local! {
    /// (Loop anidados en curso en este hilo, iteraciones del Loop más externo con todos sus anidados). El tope de
    /// iteraciones vale para ese total: por Loop, k niveles anidados darían 2^(22k) iteraciones. Los subgrafos corren
    /// en el hilo del nodo que los llama, así que el contador ve todo el anidamiento.
    static ITERACIONES: std::cell::Cell<(u32, i64)> = const { std::cell::Cell::new((0, 0)) };
}

/// Marca la entrada a un Loop; al soltarse (también por error o pánico) baja la profundidad.
struct GuardaLoop;

impl GuardaLoop {
    fn entrar() -> GuardaLoop {
        ITERACIONES.with(|c| {
            let (p, t) = c.get();
            c.set((p + 1, if p == 0 { 0 } else { t }));
        });
        GuardaLoop
    }

    fn contar(&self) -> Resultado<()> {
        nucleo::presupuesto::comprobar()?;
        ITERACIONES.with(|c| {
            let (p, t) = c.get();
            if t >= MAX_ITERACIONES {
                return Err(ejec("Loop: demasiadas iteraciones (contando los Loop anidados)"));
            }
            c.set((p, t + 1));
            Ok(())
        })
    }
}

impl Drop for GuardaLoop {
    fn drop(&mut self) {
        ITERACIONES.with(|c| {
            let (p, t) = c.get();
            c.set((p.saturating_sub(1), t));
        });
    }
}

/// Perfil de los nodos de subgrafos (If/Loop) por tipo: (nanosegundos, ejecuciones). Solo si `perfilar_subgrafos(true)`.
static PERFILAR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PERFIL: std::sync::Mutex<BTreeMap<&'static str, (u128, u64)>> = std::sync::Mutex::new(BTreeMap::new());

pub fn perfilar_subgrafos(on: bool) {
    PERFILAR.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// (tipo, milisegundos, ejecuciones) acumulados y reinicia el contador.
pub fn volcar_perfil_subgrafos() -> Vec<(&'static str, f64, u64)> {
    let mut m = PERFIL.lock().unwrap();
    let v = m.iter().map(|(k, (ns, n))| (*k, *ns as f64 / 1e6, *n)).collect();
    m.clear();
    v
}

pub(crate) fn registrar(r: &mut Registro) {
    r.registrar("", "If", 1, |n: &Nodo| Control::nuevo(n, "If"));
    r.registrar("", "Loop", 1, |n: &Nodo| Control::nuevo(n, "Loop"));
}

struct SubPlan {
    grafo: Grafo,
    ops: Vec<Box<dyn Operacion>>,
    constantes: BTreeMap<ValorId, Tensor>,
    /// Tipos declarados de las salidas del subgrafo.
    dtypes: Vec<DType>,
    /// Por nodo: posiciones de las entradas del subgrafo de las que depende (transitivamente); `None` si no se puede
    /// guardar su resultado entre llamadas (sin entradas, o aleatorio).
    deps: Vec<Option<Vec<usize>>>,
}

/// Resultado guardado de un nodo: las entradas del subgrafo de que depende (retenidas, para que su dirección no se
/// reutilice) y lo que salió.
struct Guardado {
    claves: Vec<Tensor>,
    salidas: Vec<Tensor>,
    fallos: u8,
}

/// Memoria de nodos entre llamadas de un If: un nodo que solo depende de entradas (capturas) que llegan con el mismo
/// búfer que la vez anterior (pesos constantes del exterior) no se vuelve a calcular. Un nodo cuyo resultado cambia dos
/// veces seguidas se deja de guardar.
#[derive(Default)]
struct CacheNodos {
    nodos: Vec<Option<Guardado>>,
    apagado: Vec<bool>,
}

/// Tope de bytes de las salidas de un nodo para guardarlas.
const MAX_GUARDADO: usize = 16 << 20;

fn calcular_deps(g: &Grafo, constantes: &BTreeMap<ValorId, Tensor>) -> Vec<Option<Vec<usize>>> {
    let mut dep_val: Vec<Option<Vec<usize>>> = vec![None; g.valores.len()];
    for (i, &id) in g.entradas.iter().enumerate() {
        dep_val[id] = Some(vec![i]);
    }
    for &id in constantes.keys() {
        dep_val[id] = Some(Vec::new());
    }
    g.nodos
        .iter()
        .map(|n| {
            let aleatorio = matches!(n.op.tipo(), "RandomNormal" | "RandomUniform" | "RandomNormalLike" | "RandomUniformLike" | "Bernoulli" | "Multinomial");
            let mut d: Option<Vec<usize>> = Some(Vec::new());
            for e in n.entradas.iter().flatten() {
                match (&mut d, &dep_val[*e]) {
                    (Some(acc), Some(v)) => {
                        for &x in v {
                            if !acc.contains(&x) {
                                acc.push(x);
                            }
                        }
                    }
                    _ => d = None,
                }
            }
            if let Some(acc) = &mut d {
                acc.sort_unstable();
            }
            for &s in &n.salidas {
                dep_val[s] = d.clone();
            }
            if aleatorio || n.entradas.iter().flatten().next().is_none() { None } else { d }
        })
        .collect()
}

fn dtype_declarado(vi: &onnx::ValueInfoProto) -> DType {
    let real = DType::F32;
    let d = match vi.r#type.as_ref().and_then(|t| t.value.as_ref()) {
        Some(ValorTipo::TensorType(tt)) => DType::desde_onnx(tt.elem_type()).unwrap_or(real),
        _ => real,
    };
    // En el oráculo de doble precisión los reales son f64.
    if d == DType::desde_onnx(1).unwrap_or(d) { real } else { d }
}

impl SubPlan {
    fn nuevo(g: &onnx::GraphProto, opset: i64, capturas: &[String]) -> Resultado<SubPlan> {
        let doble = std::mem::size_of::<f32>() == 8;
        let mut grafo = Grafo::desde_subgrafo(g, opset, capturas)?;
        if doble {
            for t in grafo.constantes.values_mut() {
                *t = t.a_f64()?;
            }
            for n in &mut grafo.nodos {
                if let Op::Constant(t) = &mut n.op {
                    *t = t.a_f64()?;
                }
            }
        }
        // Una vez, al compilar: las Constant pasan a la tabla de constantes (no se re-crean en cada iteración).
        // (Solo las Constant: las formas declaradas de un subgrafo no son de fiar para plegar Shape.)
        let mut restantes = Vec::with_capacity(grafo.nodos.len());
        for n in std::mem::take(&mut grafo.nodos) {
            if let Op::Constant(t) = &n.op {
                grafo.constantes.insert(n.salidas[0], t.clone());
            } else {
                restantes.push(n);
            }
        }
        grafo.nodos = restantes;
        ir::conv1d_a_2d(&mut grafo)?;
        let mut reg = Registro::referencia();
        crate::hook_cuerpos(&mut reg);
        let mut propias: Vec<Option<Box<dyn Operacion>>> = Vec::new();
        if let Some(fus) = crate::fusion_cuerpo() {
            let (nodos, ops) = fus(&grafo)?;
            grafo.nodos = nodos;
            propias = ops;
        }
        let ops = grafo
            .nodos
            .iter()
            .enumerate()
            .map(|(k, n)| match propias.get_mut(k).and_then(|o| o.take()) {
                Some(o) => Ok(o),
                None => reg.crear(n),
            })
            .collect::<Resultado<Vec<_>>>()?;
        let constantes = grafo.constantes.clone();
        let dtypes = g.output.iter().map(dtype_declarado).collect();
        let deps = calcular_deps(&grafo, &constantes);
        Ok(SubPlan { grafo, ops, constantes, dtypes, deps })
    }

    /// `cte[i]`: la entrada `i` del subgrafo (captura) es constante del grafo exterior. Un nodo cuyas entradas son todas
    /// constantes (o resultado de nodos así) se guarda entre llamadas; se avisa también a los If/Loop de dentro.
    fn marcar(&mut self, cte: &[bool]) {
        let g = &self.grafo;
        let mut es_cte = vec![false; g.valores.len()];
        for &id in self.constantes.keys() {
            es_cte[id] = true;
        }
        for (&id, &c) in g.entradas.iter().zip(cte) {
            es_cte[id] |= c;
        }
        let mut aptos = vec![false; g.nodos.len()];
        for (k, n) in g.nodos.iter().enumerate() {
            let flags: Vec<bool> = n.entradas.iter().map(|e| e.is_some_and(|id| es_cte[id])).collect();
            let todos = !n.entradas.is_empty() && n.entradas.iter().flatten().all(|&id| es_cte[id]);
            if todos {
                aptos[k] = true;
                for &s in &n.salidas {
                    es_cte[s] = true;
                }
            }
            self.ops[k].marcar_constantes(&flags);
        }
        for (d, apto) in self.deps.iter_mut().zip(aptos) {
            if !apto {
                *d = None;
            }
        }
    }

    /// Nodos que solo dependen de constantes y de las entradas `desde..` (las capturas del Loop, que no cambian entre
    /// iteraciones): se calculan una vez por llamada del Loop y no en cada iteración.
    fn invariantes(&self, desde: usize, nc: usize) -> Vec<bool> {
        let g = &self.grafo;
        let mut inv_val = vec![false; g.valores.len()];
        for &id in self.constantes.keys() {
            inv_val[id] = true;
        }
        for &id in g.entradas.iter().skip(desde) {
            inv_val[id] = true;
        }
        // Un valor llevado de iteración en iteración que el cuerpo devuelve tal cual (típico de los exportadores que pasan
        // los pesos como variables del bucle) tampoco cambia.
        for j in 0..nc {
            if let (Some(&e), Some(&s)) = (g.entradas.get(2 + j), g.salidas.get(1 + j))
                && e == s
            {
                inv_val[e] = true;
            }
        }
        g.nodos
            .iter()
            .map(|n| {
                let ok = !n.entradas.is_empty() && n.entradas.iter().flatten().all(|&e| inv_val[e]);
                if ok {
                    for &s in &n.salidas {
                        inv_val[s] = true;
                    }
                }
                ok
            })
            .collect()
    }

    fn correr_ref(&self, entradas: &[&Tensor]) -> Resultado<Vec<Tensor>> {
        self.correr_inv(entradas, &[], &[], None)
    }

    /// Calcula los valores de los nodos invariantes con las capturas.
    fn precalcular(&self, entradas: &[&Tensor], inv: &[bool]) -> Resultado<Vec<Option<Tensor>>> {
        let g = &self.grafo;
        let mut fijos: Vec<Option<Tensor>> = vec![None; g.valores.len()];
        let mut prestadas: Vec<Option<&Tensor>> = vec![None; g.valores.len()];
        for (&id, &t) in g.entradas.iter().zip(entradas) {
            prestadas[id] = Some(t);
        }
        for (k, (nodo, op)) in g.nodos.iter().zip(&self.ops).enumerate() {
            if !inv[k] {
                continue;
            }
            let sal = {
                let mut ins: Vec<Option<&Tensor>> = Vec::with_capacity(nodo.entradas.len());
                for e in &nodo.entradas {
                    ins.push(match e {
                        None => None,
                        Some(id) => Some(match self.constantes.get(id) {
                            Some(c) => c,
                            None => match (&fijos[*id], prestadas[*id]) {
                                (Some(t), _) => t,
                                (None, Some(t)) => t,
                                _ => return Err(ejec(format!("subgrafo: '{}' no disponible para '{}'", g.valores[*id].nombre, nodo.nombre))),
                            },
                        }),
                    });
                }
                op.ejecutar(&ins)?
            };
            for (&id, t) in nodo.salidas.iter().zip(sal) {
                fijos[id] = Some(t);
            }
        }
        Ok(fijos)
    }

    /// Igual que `correr` pero sin copiar las entradas (el Loop las reutiliza en cada iteración); `inv`/`fijos`
    /// (vacíos si no hay hoisting) traen los nodos invariantes ya calculados.
    fn correr_inv(&self, entradas: &[&Tensor], inv: &[bool], fijos: &[Option<Tensor>], mut cache: Option<&mut CacheNodos>) -> Resultado<Vec<Tensor>> {
        let g = &self.grafo;
        if entradas.len() != g.entradas.len() {
            return Err(ejec(format!("subgrafo: {} entradas y se esperaban {}", entradas.len(), g.entradas.len())));
        }
        let mut slots: Vec<Option<Tensor>> = vec![None; g.valores.len()];
        let mut prestadas: Vec<Option<&Tensor>> = vec![None; g.valores.len()];
        for (&id, &t) in g.entradas.iter().zip(entradas) {
            prestadas[id] = Some(t);
        }
        if let Some(c) = cache.as_deref_mut()
            && c.nodos.len() != g.nodos.len()
        {
            c.nodos = (0..g.nodos.len()).map(|_| None).collect();
            c.apagado = vec![false; g.nodos.len()];
        }
        // Los intermedios del subgrafo viven hasta el final de la llamada: se cuentan y la guarda los descuenta al salir.
        let _cuenta = nucleo::presupuesto::Ejecucion::iniciar(&nucleo::presupuesto::Limites::default());
        for (k, (nodo, op)) in g.nodos.iter().zip(&self.ops).enumerate() {
            nucleo::presupuesto::comprobar()?;
            if inv.get(k).copied().unwrap_or(false) {
                continue;
            }
            let deps = match (&cache, &self.deps[k]) {
                (Some(c), Some(d)) if !c.apagado[k] => Some(d),
                _ => None,
            };
            if let (Some(c), Some(d)) = (cache.as_deref(), deps)
                && let Some(gd) = &c.nodos[k]
                && d.iter().zip(&gd.claves).all(|(&i, t)| entradas[i].direccion() == t.direccion() && entradas[i].forma() == t.forma())
            {
                for (&id, t) in nodo.salidas.iter().zip(&gd.salidas) {
                    slots[id] = Some(t.clone());
                }
                continue;
            }
            let mut ins: Vec<Option<&Tensor>> = Vec::with_capacity(nodo.entradas.len());
            for e in &nodo.entradas {
                ins.push(match e {
                    None => None,
                    Some(id) => Some(match self.constantes.get(id) {
                        Some(c) => c,
                        None => match (&slots[*id], prestadas[*id], fijos.get(*id).and_then(|f| f.as_ref())) {
                            (Some(t), _, _) => t,
                            (None, Some(t), _) => t,
                            (None, None, Some(t)) => t,
                            _ => return Err(ejec(format!("subgrafo: '{}' no disponible para '{}'", g.valores[*id].nombre, nodo.nombre))),
                        },
                    }),
                });
            }
            let t0 = std::time::Instant::now();
            let sal = op.ejecutar(&ins).map_err(|e| ejec(format!("subgrafo, nodo '{}' ({}): {e}", nodo.nombre, nodo.op.tipo())))?;
            if PERFILAR.load(std::sync::atomic::Ordering::Relaxed) {
                let mut m = PERFIL.lock().unwrap();
                let e = m.entry(nodo.op.tipo()).or_insert((0, 0));
                e.0 += t0.elapsed().as_nanos();
                e.1 += 1;
            }
            if sal.len() < nodo.salidas.len() {
                return Err(ejec(format!("subgrafo: '{}' devolvió menos salidas de las declaradas", nodo.nombre)));
            }
            // lo reservado por el nodo (sus salidas incluidas) se contó como trabajo al reservarse; se suelta y las
            // salidas se cuentan como vivas, como en el ejecutor.
            nucleo::presupuesto::soltar_trabajo();
            nucleo::presupuesto::cargar(sal.iter().map(|t| t.bytes_datos()).sum())
                .map_err(|e| ejec(format!("subgrafo, nodo '{}' ({}): {e}", nodo.nombre, nodo.op.tipo())))?;
            if let (Some(c), Some(d)) = (cache.as_deref_mut(), deps) {
                let pequeno = sal.iter().map(|t| t.len().saturating_mul(8)).sum::<usize>() <= MAX_GUARDADO;
                let fallos = match &c.nodos[k] {
                    Some(gd) => gd.fallos + 1,
                    None => 0,
                };
                if fallos >= 2 || !pequeno {
                    c.apagado[k] = true;
                    c.nodos[k] = None;
                } else {
                    c.nodos[k] = Some(Guardado { claves: d.iter().map(|&i| entradas[i].clone()).collect(), salidas: sal.iter().take(nodo.salidas.len()).cloned().collect(), fallos });
                }
            }
            for (&id, t) in nodo.salidas.iter().zip(sal) {
                slots[id] = Some(t);
            }
        }
        g.salidas
            .iter()
            .enumerate()
            .map(|(k, &s)| match self.constantes.get(&s) {
                Some(c) => Ok(c.clone()),
                None => match (if g.salidas[k + 1..].contains(&s) { slots[s].clone() } else { slots[s].take() }, prestadas[s], fijos.get(s).and_then(|f| f.as_ref())) {
                    (Some(t), _, _) => Ok(t),
                    (None, Some(t), _) => Ok(t.clone()),
                    (None, None, Some(t)) => Ok(t.clone()),
                    _ => Err(ejec(format!("subgrafo: salida '{}' sin calcular", g.valores[s].nombre))),
                },
            })
            .collect()
    }
}

/// ¿Todas las salidas scan de una iteración son f32 o i64, contiguas, del mismo tipo y forma?
fn unibles_directo(s: &[Tensor]) -> bool {
    let p = &s[0];
    matches!(p.dtype(), DType::F32 | DType::I64) && s.iter().all(|t| t.dtype() == p.dtype() && t.forma() == p.forma() && t.layout() == nucleo::Layout::Nchw)
}

/// Apila las salidas scan (ya comprobadas con `unibles_directo`) en un tensor de forma `forma` = [n, ..forma de cada una].
fn unir_directo(s: Vec<Tensor>, forma: &[usize]) -> Resultado<Tensor> {
    if s.len() == 1 {
        let Some(t) = s.into_iter().next() else { return Err(ejec("Loop: sin salidas scan")) };
        return t.con_forma(forma);
    }
    if s[0].dtype() == DType::F32 {
        let mut o = Tensor::sin_iniciar_f32(forma)?;
        let mut pos = 0usize;
        let d = o.f32s_mut();
        for t in &s {
            let x = t.f32s();
            d[pos..pos + x.len()].copy_from_slice(x);
            pos += x.len();
        }
        Ok(o)
    } else {
        let mut o = Tensor::ceros_i64(forma)?;
        let mut pos = 0usize;
        let d = o.i64s_mut();
        for t in &s {
            let x = t.i64s();
            d[pos..pos + x.len()].copy_from_slice(x);
            pos += x.len();
        }
        Ok(o)
    }
}

struct Control {
    tipo: &'static str,
    ramas: Vec<SubPlan>,
    n_capturas: usize,
    /// Una memoria de nodos por rama (solo If).
    caches: Vec<std::sync::Mutex<CacheNodos>>,
}

impl Control {
    fn nuevo(n: &Nodo, tipo: &'static str) -> Resultado<Box<dyn Operacion>> {
        let og: &OpGeneral = match &n.op {
            Op::General(g) => g,
            _ => return Err(grafo(format!("{tipo} mal formada"))),
        };
        let capturas: Vec<String> = og.cadenas("__capturas").map(|c| c.to_vec()).unwrap_or_default();
        let nombres: &[&str] = if tipo == "If" { &["then_branch", "else_branch"] } else { &["body"] };
        let mut ramas = Vec::new();
        for nom in nombres {
            let g = og.grafo(nom).ok_or_else(|| grafo(format!("{tipo} sin subgrafo '{nom}'")))?;
            ramas.push(SubPlan::nuevo(g, n.opset, &capturas)?);
        }
        let caches = ramas.iter().map(|_| std::sync::Mutex::new(CacheNodos::default())).collect();
        Ok(Box::new(Control { tipo, ramas, n_capturas: capturas.len(), caches }))
    }
}

impl Operacion for Control {
    fn marcar_constantes(&mut self, constantes: &[bool]) {
        // Entradas: [cond] (If) o [max, cond, carried..] (Loop), luego las capturas. Solo las capturas pasan a los cuerpos.
        let n_decl = constantes.len().saturating_sub(self.n_capturas);
        let caps = &constantes[n_decl.min(constantes.len())..];
        if self.tipo == "If" {
            for r in &mut self.ramas {
                r.marcar(caps);
            }
        }
    }

    fn inferir_formas(&self, _e: &[Option<&InfoTensor>]) -> Resultado<Vec<InfoTensor>> {
        let dt = &self.ramas[0].dtypes;
        let tipos: Vec<DType> = if self.tipo == "If" { dt.clone() } else { dt.iter().skip(1).copied().collect() };
        Ok(tipos.into_iter().map(InfoTensor::desconocido).collect())
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let n_decl = e.len() - self.n_capturas;
        if self.tipo == "If" {
            let refs: Vec<&Tensor> = (n_decl..e.len()).map(|i| entrada(e, i, "If")).collect::<Resultado<_>>()?;
            let c = enteros_de(entrada(e, 0, "If")?)?;
            let r = usize::from(c.first().copied().unwrap_or(0) == 0);
            return match self.caches[r].try_lock() {
                Ok(mut cache) => self.ramas[r].correr_inv(&refs, &[], &[], Some(&mut cache)),
                Err(_) => self.ramas[r].correr_ref(&refs),
            };
        }
        let caps: Vec<Tensor> = (n_decl..e.len()).map(|i| entrada(e, i, self.tipo).cloned()).collect::<Resultado<_>>()?;
        let cuerpo = &self.ramas[0];
        let primero = |t: &Tensor, que: &str| -> Resultado<i64> { enteros_de(t)?.first().copied().ok_or_else(|| ejec(format!("Loop: {que} vacío"))) };
        let max = entrada_opt(e, 0).map(|t| primero(t, "'M'")).transpose()?;
        let mut cond = match entrada_opt(e, 1) {
            Some(t) => primero(t, "'cond'")? != 0,
            None => true,
        };
        // Elementos acumulados en las salidas scan: su concatenación es un tensor y respeta el mismo tope.
        let mut acumulado = 0usize;
        let nc = n_decl.saturating_sub(2);
        let mut carried: Vec<Tensor> = (2..n_decl).map(|i| entrada(e, i, "Loop").cloned()).collect::<Resultado<_>>()?;
        let n_scan = cuerpo.grafo.salidas.len().saturating_sub(1 + nc);
        let mut scans: Vec<Vec<Tensor>> = vec![Vec::new(); n_scan];
        let mut it = 0i64;
        // hoisting: lo que solo depende de las capturas se calcula una vez (con la primera iteración como molde de las entradas)
        let inv = cuerpo.invariantes(2 + nc, nc);
        let fijos: Vec<Option<Tensor>> = if inv.iter().any(|&b| b) {
            let (t_it, t_cond) = (Tensor::desde_i64(&[], &[0])?, Tensor::desde_i64(&[], &[1])?);
            let mut ins: Vec<&Tensor> = vec![&t_it, &t_cond];
            ins.extend(carried.iter());
            ins.extend(caps.iter());
            cuerpo.precalcular(&ins, &inv)?
        } else {
            Vec::new()
        };
        // Lo acumulado en las salidas scan (y su concatenación) se cuenta contra el presupuesto de la ejecución.
        let _cuenta = nucleo::presupuesto::Ejecucion::iniciar(&nucleo::presupuesto::Limites::default());
        let guarda = GuardaLoop::entrar();
        while cond && max.is_none_or(|m| it < m) {
            guarda.contar()?;
            let (t_it, t_cond) = (Tensor::desde_i64(&[], &[it])?, Tensor::desde_i64(&[], &[cond as i64])?);
            let mut ins: Vec<&Tensor> = vec![&t_it, &t_cond];
            ins.extend(carried.iter());
            ins.extend(caps.iter());
            let mut sal = cuerpo.correr_inv(&ins, &inv, &fijos, None)?;
            if sal.len() < 1 + nc + n_scan {
                return Err(ejec("Loop: el cuerpo devolvió menos salidas de las esperadas"));
            }
            cond = primero(&sal[0], "la condición del cuerpo")? != 0;
            let mut resto = sal.split_off(1);
            let parte_scan = resto.split_off(nc);
            carried = resto;
            for (s, t) in scans.iter_mut().zip(parte_scan) {
                acumulado = acumulado.saturating_add(t.len().max(1));
                if acumulado > nucleo::max_elementos() {
                    return Err(ejec("Loop: las salidas scan pasan del tope de elementos por tensor"));
                }
                nucleo::presupuesto::cargar(t.bytes_datos()).map_err(|e| ejec(format!("Loop, salidas scan: {e}")))?;
                s.push(t);
            }
            it += 1;
        }
        let mut out = carried;
        for (k, s) in scans.into_iter().enumerate() {
            if s.is_empty() {
                let dt = cuerpo.dtypes.get(1 + nc + k).copied().unwrap_or(DType::F32);
                out.push(desde_valores(&[0], dt, &[])?);
            } else {
                let mut forma = vec![s.len()];
                forma.extend_from_slice(s[0].forma());
                // la concatenación pasa por `Val` (16 B por elemento) y deja la salida: las dos cuentan
                let n = s.iter().map(|t| t.len() as u64).sum::<u64>();
                nucleo::presupuesto::cargar(n.saturating_mul(16 + 8)).map_err(|e| ejec(format!("Loop, concatenación de las salidas scan: {e}")))?;
                if unibles_directo(&s) {
                    // f32/i64 del mismo tipo y forma se copian tal cual, sin pasar por `Val`; el cargo de arriba no cambia.
                    out.push(unir_directo(s, &forma)?);
                    continue;
                }
                let mut v: crate::util::Lista<Val> = reservar(&forma)?;
                for t in &s {
                    v.extend(valores(t)?);
                }
                out.push(desde_valores(&forma, s[0].dtype(), &v)?);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod pruebas_scan {
    use super::*;

    /// apilar salidas scan sin pasar por `Val` da lo mismo que la vía vieja (bits incluidos), con 1, 2 y 5 vueltas.
    #[test]
    fn unir_directo_da_lo_mismo_que_la_via_de_val() {
        for n in [1usize, 2, 5] {
            for dims in [vec![], vec![1], vec![3], vec![2, 3]] {
                let largo: usize = dims.iter().product();
                let mut forma = vec![n];
                forma.extend_from_slice(&dims);
                let fs: Vec<Vec<f32>> = (0..n).map(|k| (0..largo).map(|i| if i % 5 == 0 { f32::NAN } else { (k * 31 + i) as f32 * 0.37 - 4.0 }).collect()).collect();
                let es: Vec<Vec<i64>> = (0..n).map(|k| (0..largo).map(|i| (k as i64) * 1_000_000_007 - i as i64).collect()).collect();
                let tf: Vec<Tensor> = fs.iter().map(|v| Tensor::desde_f32(&dims, v).unwrap()).collect();
                let te: Vec<Tensor> = es.iter().map(|v| Tensor::desde_i64(&dims, v).unwrap()).collect();
                for s in [tf, te] {
                    assert!(unibles_directo(&s));
                    let mut v: crate::util::Lista<Val> = reservar(&forma).unwrap();
                    for t in &s {
                        v.extend(valores(t).unwrap());
                    }
                    let viejo = desde_valores(&forma, s[0].dtype(), &v).unwrap();
                    let nuevo = unir_directo(s, &forma).unwrap();
                    assert_eq!(nuevo.forma(), viejo.forma());
                    assert_eq!(nuevo.dtype(), viejo.dtype());
                    match nuevo.dtype() {
                        DType::F32 => assert!(nuevo.f32s().iter().zip(viejo.f32s()).all(|(a, b)| a.to_bits() == b.to_bits())),
                        _ => assert_eq!(nuevo.i64s(), viejo.i64s()),
                    }
                }
            }
        }
        // formas o tipos distintos: la vía vieja
        let a = Tensor::desde_f32(&[2], &[1.0, 2.0]).unwrap();
        let b = Tensor::desde_f32(&[3], &[1.0, 2.0, 3.0]).unwrap();
        let c = Tensor::desde_i64(&[2], &[1, 2]).unwrap();
        assert!(!unibles_directo(&[a.clone(), b]));
        assert!(!unibles_directo(&[a, c]));
    }
}
