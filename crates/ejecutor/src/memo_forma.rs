//! Memoización de los subgrafos que solo dependen de las FORMAS de las entradas (escala).
//!
//! En T5 el sesgo de posición relativa se calcula en cada inferencia desde `Range`/`Shape` con ~16 nodos sobre SxS
//! elementos (Sub, Greater, Less, Log, Min, Where, Gather de la tabla...) que son puras funciones de S. Un nodo «de forma»
//! es determinista y sus entradas son constantes, salidas de otros nodos de forma o la forma de un tensor (nodo `Shape`,
//! su «ancla»). Su resultado depende solo de las formas de las anclas: se guarda con esa clave y se reutiliza mientras
//! no cambien. La retención está acotada (`TOPE_ENTRADA`, `tope_total`).
//!
//! la unidad es el GRUPO de nodos de forma con el mismo conjunto de anclas transitivas (antes, el componente
//! conexo: en swin2sr dos máscaras de ventana compartían nodos y un componente juntaba las anclas de todo el grafo, con lo
//! que se abría tarde o se descartaba por tamaño). Todas las anclas de un grupo existen antes de su primer nodo, así que
//! se abre ahí. El conjunto de anclas crece por unión a lo largo del grafo y está acotado (`MAX_ANCLAS`), igual que el
//! número de grupos (`MAX_GRUPOS`): lo calculado al compilar y lo hecho por cada llamada quedan en O(nodos).
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ir::{Grafo, ValorId};
use nucleo::Tensor;

/// Operaciones puras y deterministas que pueden formar parte de un grupo de forma.
const PERMITIDAS: &[&str] = &[
    "Shape", "Gather", "Unsqueeze", "Squeeze", "Concat", "Cast", "Reshape", "Range", "Sub", "Add", "Mul", "Div", "Greater", "Less",
    "GreaterOrEqual", "LessOrEqual", "Equal", "Abs", "Log", "Min", "Max", "Where", "ConstantOfShape", "Slice", "Transpose", "Neg", "Not",
    "ScatterND", "And", "Or", "Floor", "Ceil", "Sqrt", "Exp", "Expand", "Tile", "Mod", "Pow", "Clip", "CadenaElemental", "Sign",
];
/// Bytes máximos de salidas externas que se retienen por grupo y en todo el plan. Con tope de memoria M el total es
/// `min(TOPE_TOTAL, M/16)`, como las demás retenciones por plan o por hilo.
const TOPE_ENTRADA: usize = 4 << 20;
const TOPE_TOTAL: usize = 48 << 20;
/// Un grupo que cuesta menos que esto en su corrida de fallo no vale la búsqueda: se descarta para esa clave.
const UMBRAL_US: u128 = 5;
const MAX_COMPONENTES: usize = 4096;
/// Anclas máximas de un grupo y grupos distintos por plan. Pasados los topes el nodo no entra al conjunto de forma (corre
/// siempre): lo calculado al compilar y lo hecho por cada llamada quedan acotados por nodos x MAX_ANCLAS.
const MAX_ANCLAS: usize = 64;
const MAX_GRUPOS: usize = 8192;
/// Costo fijo que se cuenta por cada tensor y por cada dimensión de clave retenidos (estructura, `Arc`).
const SOBRECOSTO_TENSOR: usize = 64;
const SIN: u32 = u32::MAX;
/// Una salida externa de este tamaño o más que consume un MatMul, Gemm o Conv como B/pesos no se memoriza: su `Arc`
/// repetido activaría `CacheB` en cada nodo y empaquetaría una copia por nodo fuera de todo tope
/// (`rapidas::empaquetar_con_cache`, misma cota `MIN_B_EMPAQUETADA`).
const ELEM_B: usize = 1 << 14;
const CONSUME_B: &[&str] = &["MatMul", "Gemm", "Conv", "MatMulInteger", "ConvInteger"];
/// Operaciones que reenvían su dato (entrada 0) con el mismo búfer: si su salida es B de un MatMul, la entrada también lo es
/// (revisión): el `Arc` repetido llega igual a `CacheB`.
const REENVIA: &[&str] = &["Reshape", "Squeeze", "Unsqueeze", "Identity", "Flatten"];
/// Rango máximo de un ancla que se anota (H1): una forma de más ejes no entra a ninguna clave y su grupo corre siempre. Las
/// formas reales tienen < 8 ejes; así lo anotado y cada clave quedan en `anclas x 17` enteros, sin depender del dato.
const MAX_RANGO_ANCLA: usize = 16;
/// Bytes en el montón de cada eje de un tensor retenido (forma y pasos, 8 B cada uno; H4).
const BYTES_POR_EJE: usize = 16;

pub struct Componente {
    pub primero: usize,
    /// Índices densos de las anclas del grupo (ver `Formas`).
    anclas: Vec<u32>,
    /// (nodo, índice de salida) que consumen nodos de fuera del grupo, o que son salida del grafo: el booleano dice si
    /// alguno de esos consumidores la usa como B/pesos de un MatMul, Gemm o Conv; el número es su posición en `Entrada`.
    externas: HashMap<(usize, usize), (bool, usize)>,
    /// Hash de la última clave (formas de las anclas) cuya corrida no valió la pena (trivial o no guardable); 0 = ninguna.
    /// Por clave: una llamada 1x1 no apaga el grupo para las formas grandes. Se consulta con una carga atómica.
    inutil: AtomicU64,
}

struct Entrada {
    clave: Vec<usize>,
    salidas: Vec<Tensor>,
    bytes: usize,
}

/// Formas de las anclas en UNA corrida, anotadas cuando se produce cada ancla (su búfer puede liberarse antes de que
/// llegue el grupo que la usa).
pub struct Formas {
    datos: Vec<usize>,
    rango: Vec<(u32, u32)>,
    /// Bytes pendientes de la llamada (claves, vectores de pendientes y salidas externas) y su tope: `min(TOPE_TOTAL, M/16)`
    /// fijado al abrir la llamada (H2). Suma de todos los grupos, no solo por grupo.
    usado: usize,
    presupuesto: usize,
}

impl Formas {
    fn de(&self, a: u32) -> Option<&[usize]> {
        let &(i, l) = self.rango.get(a as usize)?;
        if i == SIN { None } else { self.datos.get(i as usize..i as usize + l as usize) }
    }
}

pub struct MemoForma {
    /// Grupo vigilado de cada nodo.
    pub de_nodo: Vec<Option<usize>>,
    /// Índice denso de ancla de cada valor del grafo (`SIN` si no es ancla de ningún grupo vigilado).
    ancla_de: Vec<u32>,
    n_anclas: usize,
    comps: Vec<Componente>,
    guardado: Mutex<Guardado>,
}

/// Lo retenido entre llamadas, con el total de bytes llevado al día (cada cierre es O(1) y no O(grupos)).
struct Guardado {
    v: Vec<Option<Arc<Entrada>>>,
    total: usize,
}

/// Estado de un grupo en UNA corrida.
pub enum Estado {
    Sin,
    Acierto(SalidasGuardadas),
    Fallo { clave: Vec<usize>, pend: Vec<Option<Tensor>>, n_pend: usize, bytes: usize, cargado: usize, tope: usize, perm: bool, dur: Duration, valido: bool },
}

pub struct SalidasGuardadas(Arc<Entrada>);

impl SalidasGuardadas {
    pub fn salida(&self, i: usize) -> Option<Tensor> {
        self.0.salidas.get(i).cloned()
    }
}

/// FNV-1a sobre la clave (rango y dimensiones de cada ancla, en orden). Nunca 0 (0 = «sin veredicto»).
const SEMILLA: u64 = 0xcbf2_9ce4_8422_2325;
fn mezclar(h: u64, v: usize) -> u64 {
    (h ^ v as u64).wrapping_mul(0x100_0000_01b3)
}
fn sin_cero(h: u64) -> u64 {
    if h == 0 { 1 } else { h }
}
fn hash_clave(clave: &[usize]) -> u64 {
    sin_cero(clave.iter().fold(SEMILLA, |h, &v| mezclar(h, v)))
}

/// Lo que puede retener un plan: `min(TOPE_TOTAL, M/16)` con tope de memoria M en la llamada en curso.
fn tope_total() -> usize {
    match nucleo::presupuesto::tope_activo() {
        Some(m) => TOPE_TOTAL.min((m / 16) as usize),
        None => TOPE_TOTAL,
    }
}

impl MemoForma {
    pub fn construir(g: &Grafo, constantes: &HashMap<ValorId, Arc<Tensor>>) -> Option<MemoForma> {
        let n = g.nodos.len();
        let mut productor: HashMap<ValorId, (usize, usize)> = HashMap::new();
        for (k, nodo) in g.nodos.iter().enumerate() {
            for (j, &s) in nodo.salidas.iter().enumerate() {
                productor.insert(s, (k, j));
            }
        }
        // Grupo de cada nodo del conjunto de forma (`SIN` = no está), conjuntos de anclas internados y anclas densas.
        let mut grupo: Vec<u32> = vec![SIN; n];
        let mut conjuntos: Vec<Vec<u32>> = Vec::new();
        let mut internado: HashMap<Vec<u32>, u32> = HashMap::new();
        let mut ancla_idx: HashMap<ValorId, u32> = HashMap::new();
        let mut anclas_val: Vec<ValorId> = Vec::new();
        let mut tmp: Vec<u32> = Vec::new();
        for (k, nodo) in g.nodos.iter().enumerate() {
            let t = nodo.op.tipo();
            if !(nodo.dominio.is_empty() || nodo.dominio == "ai.onnx") || !PERMITIDAS.contains(&t) || nodo.salidas.is_empty() {
                continue;
            }
            tmp.clear();
            let mut ok = true;
            let mut ancla: Option<ValorId> = None;
            for (i, e) in nodo.entradas.iter().enumerate() {
                let Some(id) = e else { continue };
                if constantes.contains_key(id) {
                    continue;
                }
                if let Some(&(p, _)) = productor.get(id)
                    && grupo[p] != SIN
                {
                    tmp.extend_from_slice(&conjuntos[grupo[p] as usize]);
                    continue;
                }
                if t == "Shape" && i == 0 {
                    ancla = Some(*id);
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            if let Some(a) = ancla {
                let nuevo = anclas_val.len() as u32;
                let idx = *ancla_idx.entry(a).or_insert(nuevo);
                if idx == nuevo {
                    anclas_val.push(a);
                }
                tmp.push(idx);
            }
            tmp.sort_unstable();
            tmp.dedup();
            if tmp.len() > MAX_ANCLAS {
                continue;
            }
            let gid = match internado.get(&tmp) {
                Some(&v) => v,
                None => {
                    if conjuntos.len() >= MAX_GRUPOS {
                        continue;
                    }
                    let v = conjuntos.len() as u32;
                    conjuntos.push(tmp.clone());
                    internado.insert(tmp.clone(), v);
                    v
                }
            };
            grupo[k] = gid;
        }
        // Salidas externas de TODOS los grupos en una sola pasada O(V+E): un consumidor de otro grupo (o fuera del
        // conjunto) o la salida del grafo.
        // Valores que acaban como B/pesos de un MatMul, Gemm o Conv, también a través de Reshape, Squeeze, Unsqueeze, Identity
        // y Flatten (H3): hacia atrás, en el orden topológico de los nodos.
        let mut para_b: Vec<bool> = vec![false; g.valores.len()];
        for nodo in g.nodos.iter().rev() {
            let t = nodo.op.tipo();
            if CONSUME_B.contains(&t) {
                for &id in nodo.entradas.iter().flatten() {
                    para_b[id] = true;
                }
            } else if REENVIA.contains(&t)
                && nodo.salidas.iter().any(|&s| para_b[s])
                && let Some(&Some(id)) = nodo.entradas.first()
            {
                para_b[id] = true;
            }
        }
        let mut externas_nodo: HashMap<(usize, usize), bool> = HashMap::new();
        for (k, nodo) in g.nodos.iter().enumerate() {
            for id in nodo.entradas.iter().flatten() {
                if let Some(&(p, j)) = productor.get(id)
                    && grupo[p] != SIN
                    && grupo[p] != grupo[k]
                {
                    *externas_nodo.entry((p, j)).or_insert(false) |= para_b[*id];
                }
            }
        }
        for s in &g.salidas {
            if let Some(&(p, j)) = productor.get(s)
                && grupo[p] != SIN
            {
                *externas_nodo.entry((p, j)).or_insert(false) |= para_b[*s];
            }
        }
        let mut miembros: Vec<Vec<usize>> = vec![Vec::new(); conjuntos.len()];
        for (k, &gid) in grupo.iter().enumerate() {
            if gid != SIN {
                miembros[gid as usize].push(k);
            }
        }
        // Los grupos se numeran por su primer nodo; las anclas se renumeran solo para los grupos vigilados.
        let mut orden: Vec<usize> = (0..miembros.len()).filter(|&i| !miembros[i].is_empty()).collect();
        orden.sort_by_key(|&i| miembros[i][0]);
        let mut de_nodo = vec![None; n];
        let mut comps: Vec<Componente> = Vec::new();
        let mut renum: HashMap<u32, u32> = HashMap::new();
        let mut ancla_de: Vec<u32> = vec![SIN; g.valores.len()];
        for gid in orden {
            if comps.len() >= MAX_COMPONENTES {
                break;
            }
            let mut externas = HashMap::new();
            for &k in &miembros[gid] {
                for j in 0..g.nodos[k].salidas.len() {
                    if let Some(&b) = externas_nodo.get(&(k, j)) {
                        let i = externas.len();
                        externas.insert((k, j), (b, i));
                    }
                }
            }
            if externas.is_empty() {
                continue;
            }
            let mut anclas = Vec::with_capacity(conjuntos[gid].len());
            for &a in &conjuntos[gid] {
                let nuevo = renum.len() as u32;
                let r = *renum.entry(a).or_insert(nuevo);
                if r == nuevo
                    && let Some(slot) = ancla_de.get_mut(anclas_val[a as usize])
                {
                    *slot = r;
                }
                anclas.push(r);
            }
            let c = comps.len();
            for &k in &miembros[gid] {
                de_nodo[k] = Some(c);
            }
            comps.push(Componente { primero: miembros[gid][0], anclas, externas, inutil: AtomicU64::new(0) });
        }
        if comps.is_empty() {
            return None;
        }
        let guardado = Mutex::new(Guardado { v: vec![None; comps.len()], total: 0 });
        Some(MemoForma { de_nodo, ancla_de, n_anclas: renum.len(), comps, guardado })
    }

    pub fn n_comps(&self) -> usize {
        self.comps.len()
    }

    pub fn n_guardados(&self) -> usize {
        self.guardado.lock().unwrap_or_else(|e| e.into_inner()).v.iter().flatten().count()
    }

    /// Bytes retenidos entre llamadas (contados como en `cerrar`).
    pub fn bytes_guardados(&self) -> usize {
        self.guardado.lock().unwrap_or_else(|e| e.into_inner()).total
    }

    pub fn primero(&self, c: usize) -> usize {
        self.comps[c].primero
    }

    /// Al abrir cada llamada (una vez): fija su presupuesto de pendientes y recorta lo retenido al tope de ESTA llamada. Antes
    /// el recorte vivía en `cerrar` y una corrida con M menor que no guardaba nada (fallo no válido) dejaba lo ajeno (H5).
    pub fn nuevas_formas(&self) -> Formas {
        let presupuesto = tope_total();
        {
            let mut g = self.guardado.lock().unwrap_or_else(|e| e.into_inner());
            if g.total > presupuesto {
                g.v.iter_mut().for_each(|e| *e = None);
                g.total = 0;
            }
        }
        Formas { datos: Vec::new(), rango: vec![(SIN, 0); self.n_anclas], usado: 0, presupuesto }
    }

    /// Anota la forma de un valor recién producido (o entrada del grafo) si es ancla de algún grupo vigilado.
    pub fn registrar(&self, id: ValorId, t: &Tensor, f: &mut Formas) {
        let Some(&a) = self.ancla_de.get(id) else { return };
        if a == SIN {
            return;
        }
        let forma = t.forma();
        if forma.len() > MAX_RANGO_ANCLA {
            // Sin forma anotada: `abrir` devuelve `Sin` para todo grupo con esta ancla (H1).
            return;
        }
        if let Some(r) = f.rango.get_mut(a as usize) {
            *r = (f.datos.len() as u32, forma.len() as u32);
            f.datos.extend_from_slice(forma);
        }
    }

    /// Al llegar al primer nodo del grupo: decide si hay acierto o hay que correr y guardar.
    pub fn abrir(&self, c: usize, formas: &mut Formas) -> Estado {
        let comp = &self.comps[c];
        let inutil = comp.inutil.load(Ordering::Relaxed);
        if inutil != 0 {
            // Camino de un grupo que no paga: una carga atómica y el hash de las formas, sin Mutex ni reservas.
            let mut h = SEMILLA;
            for &a in &comp.anclas {
                let Some(f) = formas.de(a) else { return Estado::Sin };
                h = mezclar(h, f.len());
                for &d in f {
                    h = mezclar(h, d);
                }
            }
            if sin_cero(h) == inutil {
                return Estado::Sin;
            }
        }
        let mut clave = Vec::new();
        for &a in &comp.anclas {
            let Some(f) = formas.de(a) else { return Estado::Sin };
            clave.push(f.len());
            clave.extend_from_slice(f);
        }
        let hallado = {
            let g = self.guardado.lock().unwrap_or_else(|e| e.into_inner());
            g.v[c].as_ref().filter(|e| e.clave == clave).cloned()
        };
        match hallado {
            Some(e) => Estado::Acierto(SalidasGuardadas(e)),
            None => {
                // La clave y el vector de pendientes viven hasta `cerrar`: cuentan contra el presupuesto de la llamada (H1, H2).
                let fijo = clave.len() * 8 + SOBRECOSTO_TENSOR + comp.externas.len() * std::mem::size_of::<Option<Tensor>>();
                if formas.usado.saturating_add(fijo) > formas.presupuesto {
                    return Estado::Sin;
                }
                formas.usado += fijo;
                let mut pend = Vec::new();
                pend.resize(comp.externas.len(), None);
                Estado::Fallo { clave, pend, n_pend: 0, bytes: 0, cargado: 0, tope: TOPE_ENTRADA.min(formas.presupuesto), perm: false, dur: Duration::ZERO, valido: true }
            }
        }
    }

    /// Posición en lo guardado de la salida `j` del nodo, si es externa (hay que materializarla en un acierto).
    pub fn externa(&self, c: usize, nodo: usize, j: usize) -> Option<usize> {
        self.comps[c].externas.get(&(nodo, j)).map(|&(_, i)| i)
    }

    /// En un fallo: anota las salidas externas (si caben) y el tiempo del nodo.
    pub fn anotar(&self, c: usize, est: &mut Estado, nodo: usize, salidas: &[Tensor], dur: Duration, formas: &mut Formas) {
        let Estado::Fallo { pend, n_pend, bytes, cargado, tope, perm, dur: d, valido, .. } = est else { return };
        *d += dur;
        for (j, t) in salidas.iter().enumerate() {
            let Some(&(para_b, i)) = self.comps[c].externas.get(&(nodo, j)) else { continue };
            let coste = t.len() * 8 + SOBRECOSTO_TENSOR + t.forma().len() * BYTES_POR_EJE;
            *bytes += coste;
            if *bytes > TOPE_ENTRADA || (para_b && t.len() >= ELEM_B) {
                // No cabe NUNCA en una entrada, o es la B de un MatMul: no guardable para esta clave con ningún M.
                *perm = true;
                *valido = false;
            } else if *bytes > *tope || (*valido && formas.usado.saturating_add(coste) > formas.presupuesto) {
                // Depende de M (M/16) o del resto de la llamada: otra llamada con más memoria sí puede guardarla.
                *valido = false;
            } else if *valido {
                pend[i] = Some(t.clone());
                *n_pend += 1;
                *cargado += coste;
                formas.usado += coste;
            }
            if !*valido && *n_pend > 0 {
                // Lo ya anotado de un grupo que no se guardará se suelta ya, no al cerrar (H2).
                pend.iter_mut().for_each(|p| *p = None);
                *n_pend = 0;
                formas.usado = formas.usado.saturating_sub(std::mem::take(cargado));
            }
        }
    }

    /// Al terminar bien la corrida: guarda los grupos que fallaron y valen la pena.
    pub fn cerrar(&self, c: usize, est: Estado) {
        let Estado::Fallo { clave, pend, n_pend, bytes, cargado: _, tope: _, perm, dur, valido } = est else { return };
        let comp = &self.comps[c];
        if dur.as_micros() < UMBRAL_US {
            comp.inutil.store(hash_clave(&clave), Ordering::Relaxed);
            return;
        }
        if !valido {
            if perm {
                // No guardable para esta clave (demasiado grande o B de un MatMul): no se reintenta cada llamada.
                comp.inutil.store(hash_clave(&clave), Ordering::Relaxed);
            }
            return;
        }
        if n_pend != comp.externas.len() {
            return;
        }
        let bytes = bytes + clave.len() * 8 + SOBRECOSTO_TENSOR;
        let tope = tope_total();
        let mut g = self.guardado.lock().unwrap_or_else(|e| e.into_inner());
        let propio = g.v[c].as_ref().map_or(0, |e| e.bytes);
        let mut otros = g.total - propio;
        if otros > tope {
            // Un tope más chico que el de cuando se guardó (M menor): se suelta lo ajeno para no pasar de M/16.
            for (i, e) in g.v.iter_mut().enumerate() {
                if i != c {
                    *e = None;
                }
            }
            otros = 0;
        }
        g.total = otros + propio;
        if otros + bytes <= tope {
            let salidas: Vec<Tensor> = pend.into_iter().flatten().collect();
            g.v[c] = Some(Arc::new(Entrada { clave, salidas, bytes }));
            g.total = otros + bytes;
        }
    }
}
