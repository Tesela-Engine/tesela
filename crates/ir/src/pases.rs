//! Pases de simplificación del grafo.

use std::collections::HashMap;

use nucleo::{ErrorMotor, Resultado, Tensor};

use crate::dim::Dim;
use crate::grafo::{Grafo, Nodo, Valor, ValorId};
use crate::op::{AtribConv, Op};

/// Evalúa un nodo con entradas constantes. Lo aporta quien tenga la referencia de ejecución (el crate `ir` no ejecuta).
pub type Evaluador<'a> = &'a dyn Fn(&Nodo, &[Option<&Tensor>]) -> Resultado<Vec<Tensor>>;

/// Quita los `Identity`: los consumidores pasan a leer la entrada directamente. Un `Identity` cuya salida es una
/// salida del grafo se conserva (así el nombre de la salida no cambia). Devuelve cuántos quitó.
pub fn quitar_identity(g: &mut Grafo) -> usize {
    let salidas: std::collections::HashSet<ValorId> = g.salidas.iter().copied().collect();
    let mut alias: HashMap<ValorId, ValorId> = HashMap::new();
    let mut quitados = 0;
    let mut nuevos = Vec::with_capacity(g.nodos.len());
    for mut n in std::mem::take(&mut g.nodos) {
        for e in n.entradas.iter_mut().flatten() {
            while let Some(&a) = alias.get(e) {
                *e = a;
            }
        }
        if matches!(n.op, Op::Identity)
            && let (Some(Some(x)), Some(&y)) = (n.entradas.first(), n.salidas.first())
            && !salidas.contains(&y)
        {
            alias.insert(y, *x);
            quitados += 1;
            continue;
        }
        nuevos.push(n);
    }
    g.nodos = nuevos;
    quitados
}

/// Elementos que el plegado puede producir en todo un grafo (64 M: 256 MiB en f32); cuenta la salida entera de cada nodo.
pub const MAX_AGRANDADO_AL_PLEGAR: usize = 1 << 26;

/// Elementos que dará un nodo que agranda (ConstantOfShape, Expand, Tile, Range) según sus entradas constantes, sin
/// evaluarlo: su forma no se infiere (depende de valores), y el tope del plegado se miraba después de calcularlo. Una
/// cota por arriba basta: lo que pasa del tope se deja para la ejecución.
fn salida_prevista(n: &Nodo, ins: &[Option<&Tensor>]) -> Option<usize> {
    let ent = |k: usize| ins.get(k).copied().flatten();
    let enteros = |k: usize| ent(k).and_then(|t| t.exigir_i64().ok());
    let prod = |v: &[i64]| v.iter().fold(1usize, |a, &d| a.saturating_mul(usize::try_from(d).unwrap_or(0)));
    let escalar = |k: usize| -> Option<f64> {
        let t = ent(k)?;
        t.exigir_i64().ok().and_then(|v| v.first().map(|&x| x as f64)).or_else(|| t.exigir_f32().ok().and_then(|v| v.first().map(|&x| x as f64)))
    };
    match n.op.tipo() {
        "ConstantOfShape" => enteros(0).map(prod),
        "Tile" => Some(ent(0)?.len().saturating_mul(prod(enteros(1)?))),
        "Expand" => {
            let (x, f) = (ent(0)?.forma(), enteros(1)?);
            let r = x.len().max(f.len());
            let dim = |v: &[usize], k: usize| if k + v.len() >= r { v[k + v.len() - r] } else { 1 };
            let fu: Vec<usize> = f.iter().map(|&d| usize::try_from(d).unwrap_or(0)).collect();
            Some((0..r).fold(1usize, |a, k| a.saturating_mul(dim(x, k).max(dim(&fu, k)))))
        }
        "Range" => {
            let (i, l, d) = (escalar(0)?, escalar(1)?, escalar(2)?);
            let n = ((l - i) / d).ceil();
            Some(if n.is_nan() { 0 } else if n.is_finite() { n.max(0.0) as usize } else { usize::MAX })
        }
        _ => None,
    }
}

/// Tope de elementos por entrada para plegar un nodo: las convoluciones cuestan ~4x más por nodo, así que conservan el
/// tope anterior (2^16) aunque el general suba.
fn tope_entrada(op: &Op, max_elementos: usize) -> usize {
    if matches!(op, Op::Conv(_) | Op::ConvTranspose(_)) { max_elementos.min(1 << 16) } else { max_elementos }
}

/// Plega lo que se puede calcular al compilar: `Constant`, `Shape` con forma completamente fija y, si se da un
/// evaluador, cualquier nodo de entradas constantes cuyo resultado sea chico (`max_elementos` por entrada).
/// Devuelve cuántos nodos plegó. Después quita las constantes que nadie usa.
pub fn plegar_constantes(g: &mut Grafo, evaluador: Option<Evaluador<'_>>, max_elementos: usize) -> Resultado<usize> {
    let mut plegados = 0;
    // lo que el plegado produce (la salida ENTERA de cada nodo, no solo lo que agranda: una cadena de Neg no agranda
    // y retenía N salidas; revisión: 246 KB de modelo llegaban a 4.5 GB) se suma para todo el grafo; pasado el tope el nodo queda para la ejecución, donde lo cuenta el presupuesto. Sin
    // esto, N ConstantOfShape de forma constante [2^28] pedían N GiB al compilar desde un modelo de cien bytes.
    let mut agrandado = 0usize;
    // plegar EJECUTA nodos (un Loop de 2^22 vueltas, una ConvTranspose de 10^9 MAC) al compilar, donde no había
    // ejecución abierta: los Loop abrían la suya sin tope ni plazo. El plegado entero cuenta como una ejecución con los
    // límites del entorno (o comparte la de afuera, si compila dentro de una).
    let _ejecucion = evaluador.is_some().then(|| nucleo::presupuesto::Ejecucion::iniciar(&nucleo::presupuesto::Limites::del_entorno()));
    let mut restantes = Vec::with_capacity(g.nodos.len());
    for n in std::mem::take(&mut g.nodos) {
        match &n.op {
            Op::Constant(t) => {
                let s = n.salidas[0];
                g.valores[s].dtype = Some(t.dtype());
                g.valores[s].forma = Some(t.forma().iter().map(|&d| Dim::Fijo(d)).collect());
                g.constantes.insert(s, t.clone());
                plegados += 1;
                continue;
            }
            Op::Shape { inicio, fin } => {
                if let Some(Some(x)) = n.entradas.first()
                    && let Some(forma) = &g.valores[*x].forma
                    && forma.iter().all(Dim::es_fijo)
                {
                    let r = forma.len() as i64;
                    let i = inicio.map(|v| if v < 0 { (v + r).max(0) } else { v.min(r) }).unwrap_or(0);
                    let f = fin.map(|v| if v < 0 { (v + r).max(0) } else { v.min(r) }).unwrap_or(r);
                    let datos: Vec<i64> = if i < f { forma[i as usize..f as usize].iter().map(|d| d.fijo().unwrap_or(0) as i64).collect() } else { vec![] };
                    let t = Tensor::desde_i64(&[datos.len()], &datos)?;
                    let s = n.salidas[0];
                    g.valores[s].dtype = Some(t.dtype());
                    g.valores[s].forma = Some(vec![Dim::Fijo(datos.len())]);
                    g.constantes.insert(s, t);
                    plegados += 1;
                    continue;
                }
            }
            _ => {}
        }
        if let Some(ev) = evaluador
            && !n.entradas.is_empty()
            && !matches!(n.op, Op::Constant(_))
            && n.entradas.iter().flatten().all(|e| g.constantes.contains_key(e))
            // Un Transpose de un peso se pliega siempre: es una sola copia al compilar y evita transponer cada ejecución (lm_head, 125 MB).
            && (matches!(n.op, Op::Transpose { .. }) || n.entradas.iter().flatten().all(|e| g.constantes[e].len() <= tope_entrada(&n.op, max_elementos)))
        {
            // el plazo también entre nodos (no todas las operaciones lo miran por dentro)
            nucleo::presupuesto::comprobar().map_err(|e| ErrorMotor::Grafo(format!("al plegar el nodo '{}' ({}): {e}", n.nombre, n.op.tipo())))?;
            let ins: Vec<Option<&Tensor>> = n.entradas.iter().map(|e| e.map(|id| &g.constantes[&id])).collect();
            let entra: usize = ins.iter().flatten().map(|t| t.len()).sum();
            // si las formas de las salidas ya se conocen, el tope se mira ANTES de evaluar: lo que se iba a
            // descartar (un ConstantOfShape de 2^29) ya no se reserva ni se calcula al compilar.
            let previstos = n.salidas.iter().map(|s| {
                g.valores[*s].forma.as_ref().filter(|f| f.iter().all(Dim::es_fijo)).map(|f| f.iter().map(|d| d.fijo().unwrap_or(0)).fold(1usize, usize::saturating_mul))
            });
            let previstos = previstos.collect::<Option<Vec<usize>>>().map(|v| v.into_iter().fold(0usize, usize::saturating_add));
            // sin inferencia previa (el compilador del rec), la forma de una salida del grafo es la DECLARADA en el
            // modelo, y un ConstantOfShape de 2^27 declarado [1] se evaluaba entero; la cota por valores manda si existe.
            let sale = match (previstos, salida_prevista(&n, &ins)) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            };
            if let Some(sale) = sale
                && agrandado.saturating_add(sale) > MAX_AGRANDADO_AL_PLEGAR
            {
                restantes.push(n);
                continue;
            }
            let sal = ev(&n, &ins)
                .map_err(|e| ErrorMotor::Grafo(format!("al plegar el nodo '{}' ({}): {e}", n.nombre, n.op.tipo())))?;
            // lo plegado pasa a ser constante del modelo (base, no ejecución): lo que se contó al reservarlo se suelta.
            nucleo::presupuesto::soltar_trabajo();
            if sal.len() != n.salidas.len() {
                return Err(ErrorMotor::Grafo(format!("el nodo '{}' devolvió {} salidas y declara {}", n.nombre, sal.len(), n.salidas.len())));
            }
            let crece = sal.iter().map(|t| t.len()).sum::<usize>();
            if agrandado.saturating_add(crece) > MAX_AGRANDADO_AL_PLEGAR {
                restantes.push(n);
                continue;
            }
            agrandado += crece;
            for (s, t) in n.salidas.iter().zip(sal) {
                g.valores[*s].dtype = Some(t.dtype());
                g.valores[*s].forma = Some(t.forma().iter().map(|&d| Dim::Fijo(d)).collect());
                g.constantes.insert(*s, t);
            }
            plegados += 1;
            continue;
        }
        restantes.push(n);
    }
    g.nodos = restantes;
    quitar_constantes_sin_uso(g);
    Ok(plegados)
}

/// Quita del grafo las constantes que ningún nodo ni salida usa.
pub fn quitar_constantes_sin_uso(g: &mut Grafo) {
    let mut usadas: std::collections::HashSet<ValorId> = g.salidas.iter().copied().collect();
    for n in &g.nodos {
        usadas.extend(n.entradas.iter().flatten().copied());
    }
    g.constantes.retain(|id, _| usadas.contains(id));
}

/// Reescribe las `Conv` de una dimensión espacial (pesos constantes `[M, C/g, K]`, entrada `[N, C, L]`) como `Conv` 2D con
/// altura 1: `Unsqueeze(2)` -> `Conv` con pesos `[M, C/g, 1, K]` -> `Squeeze(2)`. Las dos vistas no mueven datos y las
/// rutinas 2D (incluida la ruta rápida) sirven tal cual. Devuelve cuántas reescribió.
pub fn conv1d_a_2d(g: &mut Grafo) -> Resultado<usize> {
    let mut hechas = 0;
    let mut nuevos: Vec<Nodo> = Vec::with_capacity(g.nodos.len());
    for n in std::mem::take(&mut g.nodos) {
        let Op::Conv(at) = &n.op else {
            nuevos.push(n);
            continue;
        };
        let (Some(Some(x)), Some(Some(w))) = (n.entradas.first().copied(), n.entradas.get(1).copied()) else {
            nuevos.push(n);
            continue;
        };
        let Some(pesos) = g.constantes.get(&w).filter(|t| t.forma().len() == 3).cloned() else {
            nuevos.push(n);
            continue;
        };
        let f = pesos.forma().to_vec();
        let par = |v: &Option<Vec<usize>>, rell: usize| -> Resultado<Option<Vec<usize>>> {
            match v {
                None => Ok(None),
                Some(v) if v.len() == 1 => Ok(Some(vec![rell, v[0]])),
                Some(_) => Err(ErrorMotor::Grafo(format!("Conv '{}': atributo de rango distinto al de los pesos", n.nombre))),
            }
        };
        let pads = match &at.pads {
            None => None,
            Some(p) if p.len() == 2 => Some(vec![0, p[0], 0, p[1]]),
            Some(_) => return Err(ErrorMotor::Grafo(format!("Conv '{}': pads de rango distinto al de los pesos", n.nombre))),
        };
        let at2 = AtribConv {
            auto_pad: at.auto_pad,
            dilaciones: par(&at.dilaciones, 1)?,
            grupo: at.grupo,
            kernel: Some(vec![1, f[2]]),
            pads,
            strides: par(&at.strides, 1)?,
            output_padding: None,
        };
        let w4 = pesos.con_forma(&[f[0], f[1], 1, f[2]])?;
        let id_w = g.valores.len();
        g.valores.push(Valor { nombre: format!("{}__w2d", n.nombre), dtype: Some(w4.dtype()), forma: None });
        g.constantes.insert(id_w, w4);
        let dt = g.valores[x].dtype;
        let id_x = g.valores.len();
        g.valores.push(Valor { nombre: format!("{}__x2d", n.nombre), dtype: dt, forma: None });
        let id_y = g.valores.len();
        g.valores.push(Valor { nombre: format!("{}__y2d", n.nombre), dtype: dt, forma: None });
        let salida = n.salidas[0];
        nuevos.push(Nodo {
            nombre: format!("{}__sube", n.nombre),
            dominio: String::new(),
            opset: 1,
            op: Op::Unsqueeze { ejes: Some(vec![2]) },
            entradas: vec![Some(x)],
            salidas: vec![id_x],
        });
        let mut entradas = n.entradas.clone();
        entradas[0] = Some(id_x);
        entradas[1] = Some(id_w);
        nuevos.push(Nodo { op: Op::Conv(at2), entradas, salidas: vec![id_y], ..n.clone() });
        nuevos.push(Nodo {
            nombre: format!("{}__baja", n.nombre),
            dominio: String::new(),
            opset: 1,
            op: Op::Squeeze { ejes: Some(vec![2]) },
            entradas: vec![Some(id_y)],
            salidas: vec![salida],
        });
        hechas += 1;
    }
    g.nodos = nuevos;
    if hechas > 0 {
        quitar_constantes_sin_uso(g);
    }
    Ok(hechas)
}
