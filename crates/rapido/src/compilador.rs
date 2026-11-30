//! Compilador: ONNX del rec de PP-OCR -> `Plan` de pasos fundidos.
//!
//! Recorre el grafo en orden topológico con un intérprete simbólico: cada valor es un tensor ya emitido (`Fin`), una
//! convolución todavía abierta que puede absorber BN, sesgos, afines, activación y suma residual (`Pend`), un afín por
//! canal pendiente sobre un tensor (`Afin`) o un estado intermedio de un patrón reconocido (LayerNorm, atención, swish).
//! Todo lo que no se reconoce devuelve un error con el nombre del nodo: nunca se ejecuta algo a medias.

use std::collections::HashMap;

use ir::{AtribConv, AutoPad, Grafo, Nodo, Op, ValorId, plegar_constantes, quitar_identity};
use nucleo::{ErrorMotor, Resultado};
use rutinas::{Activacion, ConvDensa, Depthwise, Formato, Geom, Params, Precision};

use crate::lateral::{Capa8, Lateral};

use crate::plan::{Ent, Paso, Plan, Vid};

fn no_soportado(nodo: &Nodo, que: &str) -> ErrorMotor {
    ErrorMotor::NoSoportado(format!("nodo '{}' ({}): {que}", nodo.nombre, nodo.op.tipo()))
}

#[derive(Clone, Copy, Debug)]
struct F {
    v: Vid,
    c: usize,
    /// El tensor viene de la atención: canales en bloques de 16 por cabeza (`dim` válidos de 16).
    cabezas: Option<(usize, usize)>,
    /// Vector `c×1×1` (cadena del bloque SE).
    vector: bool,
}

#[derive(Clone, Debug)]
struct Parte {
    v: Vid,
    cual: usize,
    heads: usize,
    dim: usize,
    escala: f32,
    trasp: bool,
}

#[derive(Clone, Debug)]
enum Val {
    Const,
    Forma,
    Entrada,
    Pend(usize),
    Fin(F),
    Afin(F, Vec<f32>, Vec<f32>),
    SigDe(Vid),
    LnMedia(Vid),
    LnResta(Vid),
    LnPot(Vid),
    LnVar(Vid),
    LnVarE(Vid, f32),
    LnStd(Vid, f32),
    LnDiv(Vid, f32),
    LnG(Vid, f32, Vec<f32>),
    Qkv(Vid, usize, usize),
    Qkv5(Vid, usize, usize),
    Parte(Parte),
    Puntos(Parte, Parte),
    Probs(Parte, Parte),
    Ctx(Parte, Parte),
    CtxT(Parte, Parte),
    Salida,
}

#[derive(Clone, Copy, PartialEq)]
enum Clase {
    Densa,
    Dw,
}

struct Pend {
    clase: Clase,
    geom: Geom,
    fmt: Formato,
    w: Vec<f32>,
    bias: Vec<f32>,
    act: Activacion,
    res: Option<Vid>,
    ent: Ent,
    vector: bool,
    nombre: String,
    /// Pesos s8 del archivo lateral (INT8), con las mismas transformaciones que `w` (filas = canal de salida).
    q8: Option<Capa8>,
    /// Afín por canal de entrada que NO se pliega en los pesos (capa INT8: los pesos son los de GPTQ): se aplica al cuantizar.
    pre: Option<(Vec<f32>, Vec<f32>)>,
}

struct Comp<'a> {
    g: &'a Grafo,
    tabla: HashMap<ValorId, Val>,
    pend: Vec<Option<Pend>>,
    pasos: Vec<Paso>,
    n_vid: usize,
    prec: Precision,
    lat: Option<&'a Lateral>,
    n_int8: usize,
}

/// Relleno `[arriba, izquierda, abajo, derecha]` que fija `auto_pad`; `None` si depende del tamaño de la entrada (SAME con
/// stride > 1), que el compilador no conoce. Ver `AutoPad::pads_estaticos`.
fn pads_de_auto_pad(auto: AutoPad, k: &[usize; 2], st: &[usize], dil: Option<&[usize]>) -> Option<Vec<usize>> {
    if st.len() != 2 {
        return None;
    }
    let d = |i: usize| dil.and_then(|d| d.get(i).copied()).unwrap_or(1);
    auto.pads_estaticos(*k, [st[0], st[1]], [d(0), d(1)]).map(|p| p.to_vec())
}

fn tensor_f32<'a>(g: &'a Grafo, id: ValorId) -> Option<&'a [f32]> {
    g.constantes.get(&id).and_then(|t| t.exigir_f32().ok())
}

/// Como el relleno de la entrada que viene de la atención (`heads` bloques de 16 con `dim` válidos): columnas de `q`.
fn q8_cabezas(q: &Capa8, heads: usize, dim: usize) -> Option<Capa8> {
    let mut q2 = Capa8 { cout: q.cout, cin: heads * 16, esc: q.esc.clone(), q: vec![0i8; q.cout * heads * 16] };
    if q.cin != heads * dim {
        return None; // forma incoherente: la capa queda en f32
    }
    for o in 0..q.cout {
        for h in 0..heads {
            for d in 0..dim {
                q2.q[o * heads * 16 + h * 16 + d] = q.q[o * q.cin + h * dim + d];
            }
        }
    }
    Some(q2)
}

fn por_canal(v: &[f32], c: usize) -> Option<Vec<f32>> {
    if v.len() == 1 {
        Some(vec![v[0]; c])
    } else if v.len() == c {
        Some(v.to_vec())
    } else {
        None
    }
}

fn pad16(v: &[f32], c: usize) -> Vec<f32> {
    let mut o = vec![0.0f32; c.div_ceil(16) * 16];
    o[..c.min(v.len())].copy_from_slice(&v[..c.min(v.len())]);
    o
}

impl<'a> Comp<'a> {
    fn vid(&mut self) -> Vid {
        self.n_vid += 1;
        self.n_vid - 1
    }

    fn val(&self, nodo: &Nodo, k: usize) -> Resultado<Val> {
        let id = nodo.entradas.get(k).copied().flatten().ok_or_else(|| no_soportado(nodo, "entrada omitida"))?;
        if let Some(v) = self.tabla.get(&id) {
            return Ok(v.clone());
        }
        if self.g.constantes.contains_key(&id) {
            return Ok(Val::Const);
        }
        Err(no_soportado(nodo, &format!("entrada '{}' sin definir", self.g.valores[id].nombre)))
    }

    fn id(&self, nodo: &Nodo, k: usize) -> Resultado<ValorId> {
        nodo.entradas.get(k).copied().flatten().ok_or_else(|| no_soportado(nodo, "entrada omitida"))
    }

    fn cte(&self, nodo: &Nodo, k: usize) -> Resultado<&'a [f32]> {
        let id = self.id(nodo, k)?;
        tensor_f32(self.g, id).ok_or_else(|| no_soportado(nodo, "se esperaba una constante f32"))
    }

    fn cte_i64(&self, nodo: &Nodo, k: usize) -> Resultado<Vec<i64>> {
        let id = self.id(nodo, k)?;
        let t = self.g.constantes.get(&id).ok_or_else(|| no_soportado(nodo, "se esperaba una constante i64"))?;
        Ok(t.exigir_i64()?.to_vec())
    }

    fn es_datos(v: &Val) -> bool {
        !matches!(v, Val::Const | Val::Forma)
    }

    /// Emite la convolución abierta `i` y devuelve su tensor.
    fn cerrar(&mut self, i: usize) -> Resultado<F> {
        let p = self.pend[i].take().ok_or_else(|| ErrorMotor::Grafo("convolución abierta usada dos veces".into()))?;
        let sal = self.vid();
        let g = p.geom;
        let (w_ori, b_ori) = if p.pre.is_some() { (p.w.clone(), p.bias.clone()) } else { (Vec::new(), Vec::new()) };
        let params = Params { pesos: p.w, sesgo: Some(p.bias), escala: None, desplazamiento: None, activacion: p.act, residual_antes: false };
        let ra = |e: rutinas::ErrorRutinas| ErrorMotor::Grafo(format!("{}: {e}", p.nombre));
        let desc = format!("{} {}->{} {}x{} s{}x{}", if p.clase == Clase::Dw { "dw" } else { "conv" }, g.cin, g.cout, g.kh, g.kw, g.sh, g.sw);
        match p.clase {
            Clase::Densa => {
                let mut c = ConvDensa::nueva(g, p.fmt, params).map_err(ra)?;
                if self.prec == Precision::Bf16 {
                    c = c.con_bf16().map_err(ra)?;
                }
                if let (Precision::Int8, Some(q8)) = (self.prec, p.q8.as_ref().filter(|q| q.cout == g.cout && q.cin == g.cin)) {
                    c = c.con_int8(&q8.q, &q8.esc).map_err(ra)?;
                    self.n_int8 += c.es_int8() as usize;
                }
                if let Some((aa, bb)) = p.pre.as_ref() {
                    if c.es_int8() {
                        c = c.con_preafin(aa, bb).map_err(ra)?;
                    } else {
                        // la capa no quedó en INT8: el afín entra en los pesos como siempre
                        let (cout, cin) = (g.cout, g.cin);
                        let (mut w, mut bias) = (w_ori, b_ori);
                        for o in 0..cout {
                            let mut extra = 0.0f64;
                            for i in 0..cin {
                                extra += w[o * cin + i] as f64 * bb[i] as f64;
                                w[o * cin + i] *= aa[i];
                            }
                            bias[o] += extra as f32;
                        }
                        let params = Params { pesos: w, sesgo: Some(bias), escala: None, desplazamiento: None, activacion: p.act, residual_antes: false };
                        c = ConvDensa::nueva(g, p.fmt, params).map_err(ra)?;
                        if self.prec == Precision::Bf16 {
                            c = c.con_bf16().map_err(ra)?;
                        }
                    }
                }
                self.pasos.push(Paso::Conv { c, ent: p.ent, sal, res: p.res, desc });
            }
            Clase::Dw => {
                let c = Depthwise::nueva(g, params).map_err(ra)?;
                let Ent::V(e) = p.ent else { return Err(ErrorMotor::Grafo("depthwise sobre la entrada cruda".into())) };
                self.pasos.push(Paso::Dw { c, ent: e, sal, desc });
            }
        }
        Ok(F { v: sal, c: g.cout, cabezas: None, vector: p.vector })
    }

    /// El valor como tensor emitido y plano (cierra convoluciones abiertas y materializa afines).
    fn fin(&mut self, id: ValorId, nodo: &Nodo) -> Resultado<F> {
        let v = self.tabla.get(&id).cloned().ok_or_else(|| no_soportado(nodo, "valor sin definir"))?;
        let f = match v {
            Val::Fin(f) => f,
            Val::Pend(i) => self.cerrar(i)?,
            Val::Afin(f, a, b) => {
                self.pasos.push(Paso::Afin { v: f.v, a: pad16(&a, f.c), b: pad16(&b, f.c) });
                f
            }
            _ => return Err(no_soportado(nodo, "se esperaba un tensor")),
        };
        self.tabla.insert(id, Val::Fin(f));
        Ok(f)
    }

    fn conv(&mut self, nodo: &Nodo, a: &AtribConv) -> Resultado<()> {
        if a.dilaciones.as_ref().is_some_and(|d| d.iter().any(|&x| x != 1)) {
            return Err(no_soportado(nodo, "dilatación"));
        }
        let wid = self.id(nodo, 1)?;
        let wt = self.g.constantes.get(&wid).ok_or_else(|| no_soportado(nodo, "pesos no constantes"))?;
        let ws = wt.forma().to_vec();
        if ws.len() != 4 {
            return Err(no_soportado(nodo, "solo Conv 2D"));
        }
        let (cout, cpg, kh, kw) = (ws[0], ws[1], ws[2], ws[3]);
        let mut w = wt.exigir_f32()?.to_vec();
        let mut bias = match nodo.entradas.get(2).copied().flatten() {
            Some(b) => tensor_f32(self.g, b).ok_or_else(|| no_soportado(nodo, "sesgo no constante"))?.to_vec(),
            None => vec![0.0; cout],
        };
        let st = a.strides.clone().unwrap_or(vec![1, 1]);
        let mut pd = a.pads.clone().unwrap_or(vec![0, 0, 0, 0]);
        if a.auto_pad != AutoPad::NoUsado {
            pd = pads_de_auto_pad(a.auto_pad, &[kh, kw], &st, a.dilaciones.as_deref()).ok_or_else(|| {
                no_soportado(nodo, "auto_pad SAME con stride > 1 (el relleno depende del tamaño de la entrada)")
            })?;
        }
        if st.len() != 2 || pd.len() != 4 || bias.len() != cout {
            return Err(no_soportado(nodo, "strides, pads o sesgo con un largo que no es el de una Conv 2D"));
        }
        let grupo = a.grupo.max(1);
        let mut q8 = if grupo == 1 && kh == 1 && kw == 1 && st == [1, 1] && pd.iter().all(|&p| p == 0) { self.q8_de(wid, cout, cpg) } else { None };
        let mut pre = None;
        let entrada = self.val(nodo, 0)?;
        let mut cin = cpg.checked_mul(grupo).ok_or_else(|| no_soportado(nodo, "grupo desmedido"))?;
        let (ent, fmt, vector, cabezas, c_ent) = match entrada {
            Val::Entrada => (Ent::Entrada, Formato::Nchw, false, None, 3),
            _ => {
                let id = self.id(nodo, 0)?;
                // afín perezoso sobre una 1x1 sin relleno: se pliega en pesos y sesgo
                if let Val::Afin(f, aa, bb) = self.val(nodo, 0)?
                    && kh == 1
                    && kw == 1
                    && pd.iter().all(|&p| p == 0)
                    && grupo == 1
                    && f.cabezas.is_none()
                {
                    if q8.is_some() {
                        pre = Some((aa, bb));
                    } else {
                        for o in 0..cout {
                            let mut extra = 0.0f64;
                            for i in 0..cpg {
                                extra += w[o * cpg + i] as f64 * bb[i] as f64;
                                w[o * cpg + i] *= aa[i];
                            }
                            bias[o] += extra as f32;
                        }
                    }
                    (Ent::V(f.v), Formato::Nchwc16, f.vector, None, f.c)
                } else {
                    let f = self.fin(id, nodo)?;
                    (Ent::V(f.v), Formato::Nchwc16, f.vector, f.cabezas, f.c)
                }
            }
        };
        // sin esto, un modelo con pesos de otro número de canales compilaba y el plan cortaba búferes con el largo
        // equivocado al ejecutar (pánico de índice en `plan.rs`).
        if c_ent != cin {
            return Err(no_soportado(nodo, &format!("la entrada trae {c_ent} canales y los pesos esperan {cin}")));
        }
        // la entrada viene de la atención: los canales son bloques de 16 por cabeza
        if let Some((heads, dim)) = cabezas {
            if grupo != 1 || kh != 1 || kw != 1 || cpg != heads * dim {
                return Err(no_soportado(nodo, "convolución sobre salida de atención no es una 1x1 densa"));
            }
            let mut w2 = vec![0.0f32; cout * heads * 16];
            for o in 0..cout {
                for h in 0..heads {
                    for d in 0..dim {
                        w2[o * heads * 16 + h * 16 + d] = w[o * cpg + h * dim + d];
                    }
                }
            }
            w = w2;
            cin = heads * 16;
            q8 = q8.and_then(|q| q8_cabezas(&q, heads, dim));
        }
        let g = Geom { cin: if grupo == 1 { cin } else { cout }, cout, kh, kw, sh: st[0], sw: st[1], pt: pd[0], pl: pd[1], pb: pd[2], pr: pd[3] };
        let clase = if grupo == 1 {
            Clase::Densa
        } else if grupo == cout && cpg == 1 {
            if !(kw == 3 || kw == 5) || kh != kw {
                return Err(no_soportado(nodo, "depthwise solo 3x3 y 5x5"));
            }
            Clase::Dw
        } else {
            return Err(no_soportado(nodo, "convolución agrupada"));
        };
        if clase == Clase::Dw && matches!(ent, Ent::Entrada) {
            return Err(no_soportado(nodo, "depthwise sobre la entrada"));
        }
        let p = Pend { clase, geom: g, fmt, w, bias, act: Activacion::Ninguna, res: None, ent, vector, nombre: nodo.nombre.clone(), q8, pre };
        self.pend.push(Some(p));
        self.tabla.insert(nodo.salidas[0], Val::Pend(self.pend.len() - 1));
        Ok(())
    }

    /// Pesos s8 del archivo lateral para el tensor de pesos `wid` si existen y la forma coincide.
    fn q8_de(&self, wid: ValorId, cout: usize, cin: usize) -> Option<Capa8> {
        if self.prec != Precision::Int8 {
            return None;
        }
        self.lat?.capas.get(&self.g.valores[wid].nombre).filter(|c| c.cout == cout && c.cin == cin).cloned()
    }

    fn pend_abierta(&mut self, i: usize, nodo: &Nodo) -> Resultado<&mut Pend> {
        let p = self.pend[i].as_mut().ok_or_else(|| no_soportado(nodo, "convolución ya emitida"))?;
        if p.res.is_some() || p.act != Activacion::Ninguna {
            return Err(no_soportado(nodo, "afín sobre una convolución con activación o residual"));
        }
        Ok(p)
    }

    fn escalar_pend(p: &mut Pend, s: &[f32]) {
        let n = p.w.len() / p.geom.cout;
        for o in 0..p.geom.cout {
            for x in &mut p.w[o * n..(o + 1) * n] {
                *x *= s[o];
            }
            p.bias[o] *= s[o];
        }
        // INT8: el factor por canal pasa a la escala (el signo, a los pesos); la escala debe seguir siendo positiva y finita
        if let Some(q) = p.q8.as_mut() {
            let mut bien = q.cout == s.len();
            for o in 0..s.len().min(q.cout) {
                let e = q.esc[o] * s[o].abs();
                bien &= e.is_finite();
                q.esc[o] = if e > 0.0 { e } else { f32::MIN_POSITIVE };
                if s[o] < 0.0 {
                    for v in &mut q.q[o * q.cin..(o + 1) * q.cin] {
                        *v = -*v;
                    }
                }
            }
            if !bien {
                p.q8 = None;
            }
        }
    }

    fn bn(&mut self, nodo: &Nodo, eps: f32) -> Resultado<()> {
        let Val::Pend(i) = self.val(nodo, 0)? else { return Err(no_soportado(nodo, "BN que no sigue a una convolución")) };
        let (g, b, m, v) = (self.cte(nodo, 1)?, self.cte(nodo, 2)?, self.cte(nodo, 3)?, self.cte(nodo, 4)?);
        let p = self.pend_abierta(i, nodo)?;
        let c = p.geom.cout;
        if [g.len(), b.len(), m.len(), v.len()].iter().any(|&n| n != c) {
            return Err(no_soportado(nodo, "BN con parámetros que no son por canal"));
        }
        let s: Vec<f32> = (0..c).map(|k| (g[k] as f64 / ((v[k] as f64) + eps as f64).sqrt()) as f32).collect();
        Self::escalar_pend(p, &s);
        for k in 0..c {
            p.bias[k] += (b[k] as f64 - m[k] as f64 * s[k] as f64) as f32;
        }
        self.tabla.insert(nodo.salidas[0], Val::Pend(i));
        Ok(())
    }

    fn afin_const(&mut self, nodo: &Nodo, x: Val, id_x: ValorId, c: &[f32], es_mul: bool) -> Resultado<()> {
        let s = nodo.salidas[0];
        match x {
            Val::Pend(i) => {
                let cout = self.pend[i].as_ref().map(|p| p.geom.cout).unwrap_or(0);
                let v = por_canal(c, cout).ok_or_else(|| no_soportado(nodo, "constante que no es por canal"))?;
                let p = self.pend_abierta(i, nodo)?;
                if es_mul {
                    Self::escalar_pend(p, &v);
                } else {
                    for k in 0..cout {
                        p.bias[k] += v[k];
                    }
                }
                self.tabla.insert(s, Val::Pend(i));
            }
            Val::Fin(_) | Val::Afin(..) => {
                let f = match &x {
                    Val::Fin(f) | Val::Afin(f, _, _) => *f,
                    _ => unreachable!(),
                };
                let v = por_canal(c, f.c).ok_or_else(|| no_soportado(nodo, "constante que no es por canal"))?;
                let (mut a, mut b) = match x {
                    Val::Afin(_, a, b) => (a, b),
                    _ => (vec![1.0; f.c], vec![0.0; f.c]),
                };
                for k in 0..f.c {
                    if es_mul {
                        a[k] *= v[k];
                        b[k] *= v[k];
                    } else {
                        b[k] += v[k];
                    }
                }
                self.tabla.insert(s, Val::Afin(f, a, b));
            }
            _ => {
                let _ = id_x;
                return Err(no_soportado(nodo, "afín sobre un valor que no es un tensor"));
            }
        }
        Ok(())
    }

    fn nodo(&mut self, nodo: &Nodo) -> Resultado<()> {
        let sal = nodo.salidas.first().copied();
        match &nodo.op {
            Op::Conv(a) => self.conv(nodo, a)?,
            Op::BatchNormalization { epsilon } => self.bn(nodo, *epsilon)?,
            Op::Shape { .. } => {
                self.tabla.insert(nodo.salidas[0], Val::Forma);
            }
            Op::Add | Op::Mul => {
                let es_mul = matches!(nodo.op, Op::Mul);
                let (a, b) = (self.val(nodo, 0)?, self.val(nodo, 1)?);
                self.suma_o_producto(nodo, es_mul, a, b)?;
            }
            Op::HardSwish | Op::Relu | Op::HardSigmoid { .. } => {
                let act = match nodo.op {
                    Op::HardSwish => Activacion::HardSwish,
                    Op::Relu => Activacion::Relu,
                    Op::HardSigmoid { alfa, beta } => Activacion::HardSigmoid { alfa, beta },
                    _ => unreachable!(),
                };
                let Val::Pend(i) = self.val(nodo, 0)? else { return Err(no_soportado(nodo, "activación que no sigue a una convolución")) };
                let p = self.pend_abierta(i, nodo)?;
                p.act = act;
                self.tabla.insert(nodo.salidas[0], Val::Pend(i));
            }
            Op::Sigmoid => {
                let f = self.fin(self.id(nodo, 0)?, nodo)?;
                self.tabla.insert(nodo.salidas[0], Val::SigDe(f.v));
            }
            Op::GlobalAveragePool => {
                let id = self.id(nodo, 0)?;
                let v = self.val(nodo, 0)?;
                let (f, afin) = match v {
                    Val::Fin(f) => (f, None),
                    Val::Afin(f, a, b) => (f, Some((a, b))),
                    Val::Pend(_) => (self.fin(id, nodo)?, None),
                    _ => return Err(no_soportado(nodo, "GAP sobre algo que no es un tensor")),
                };
                let g = self.vid();
                self.pasos.push(Paso::Gap { ent: f.v, sal: g, post: None });
                if let Some((a, b)) = afin {
                    self.pasos.push(Paso::Afin { v: g, a: pad16(&a, f.c), b: pad16(&b, f.c) });
                }
                self.tabla.insert(nodo.salidas[0], Val::Fin(F { v: g, c: f.c, cabezas: None, vector: true }));
            }
            Op::AveragePool(p) => {
                if p.kernel.len() != 2 || p.pads.as_ref().is_some_and(|x| x.iter().any(|&q| q != 0)) || p.ceil_mode {
                    return Err(no_soportado(nodo, "AveragePool con relleno o ceil_mode"));
                }
                let st = p.strides.clone().unwrap_or(vec![1, 1]);
                let id = self.id(nodo, 0)?;
                let v = self.val(nodo, 0)?;
                let (f, afin) = match v {
                    Val::Fin(f) => (f, None),
                    Val::Afin(f, a, b) => (f, Some((a, b))),
                    Val::Pend(_) => (self.fin(id, nodo)?, None),
                    _ => return Err(no_soportado(nodo, "AveragePool sobre algo que no es un tensor")),
                };
                let s = self.vid();
                self.pasos.push(Paso::AvgPool { ent: f.v, sal: s, k: (p.kernel[0], p.kernel[1]), s: (st[0], st[1]), post: None });
                let nf = F { v: s, ..f };
                self.tabla.insert(nodo.salidas[0], match afin {
                    Some((a, b)) => Val::Afin(nf, a, b),
                    None => Val::Fin(nf),
                });
            }
            Op::Concat { eje } => {
                let datos: Vec<bool> = (0..nodo.entradas.len()).map(|k| self.val(nodo, k).map(|v| Self::es_datos(&v))).collect::<Resultado<_>>()?;
                if datos.iter().all(|d| !d) {
                    self.tabla.insert(nodo.salidas[0], Val::Forma);
                } else {
                    if nodo.entradas.len() != 2 || *eje != 1 {
                        return Err(no_soportado(nodo, "Concat de tensores solo de 2 entradas por el eje de canales"));
                    }
                    let a = self.fin(self.id(nodo, 0)?, nodo)?;
                    let b = self.fin(self.id(nodo, 1)?, nodo)?;
                    if a.c % 16 != 0 || b.c % 16 != 0 {
                        return Err(no_soportado(nodo, "Concat con canales que no son múltiplo de 16"));
                    }
                    let s = self.vid();
                    self.pasos.push(Paso::Concat { a: a.v, b: b.v, sal: s });
                    self.tabla.insert(nodo.salidas[0], Val::Fin(F { v: s, c: a.c + b.c, cabezas: None, vector: false }));
                }
            }
            Op::Squeeze { .. } | Op::Unsqueeze { .. } | Op::Identity => {
                let v = self.val(nodo, 0)?;
                let r = if Self::es_datos(&v) { v } else { Val::Forma };
                self.tabla.insert(nodo.salidas[0], r);
            }
            Op::Slice { inicios: attr_inicios, .. } => {
                let v = self.val(nodo, 0)?;
                match v {
                    Val::Forma | Val::Const => {
                        self.tabla.insert(nodo.salidas[0], Val::Forma);
                    }
                    Val::Qkv5(vv, heads, dim) => {
                        // opset < 10 lleva `starts` como atributo; desde el 10, como entrada
                        let inicios = match attr_inicios {
                            Some(a) if nodo.entradas.len() < 2 => a.clone(),
                            _ => self.cte_i64(nodo, 1)?,
                        };
                        let cual = *inicios.first().ok_or_else(|| no_soportado(nodo, "Slice sin inicio"))? as usize;
                        self.tabla.insert(nodo.salidas[0], Val::Parte(Parte { v: vv, cual, heads, dim, escala: 1.0, trasp: false }));
                    }
                    _ => return Err(no_soportado(nodo, "Slice sobre un tensor que no es el qkv")),
                }
            }
            Op::Transpose { perm } => {
                let p: Vec<i64> = perm.clone().unwrap_or_default();
                let v = self.val(nodo, 0)?;
                let r = match (&v, p.as_slice()) {
                    (Val::Qkv(vv, h, d), [2, 0, 3, 1, 4]) => Val::Qkv5(*vv, *h, *d),
                    (Val::Parte(q), [0, 1, 3, 2]) if q.cual == 1 => Val::Parte(Parte { trasp: true, ..q.clone() }),
                    (Val::Ctx(q, k), [0, 2, 1, 3]) => Val::CtxT(q.clone(), k.clone()),
                    (Val::Fin(_) | Val::Afin(..), [0, 2, 1]) | (Val::Fin(_) | Val::Afin(..), [0, 3, 1, 2]) => v.clone(),
                    (Val::Pend(_), [0, 2, 1]) | (Val::Pend(_), [0, 3, 1, 2]) => v.clone(),
                    _ => return Err(no_soportado(nodo, &format!("Transpose {p:?} fuera de los patrones conocidos"))),
                };
                self.tabla.insert(nodo.salidas[0], r);
            }
            Op::Reshape { .. } => {
                let v = self.val(nodo, 0)?;
                let r = match v {
                    Val::Pend(i) => {
                        // qkv: [N, T, 3, heads, dim]
                        let forma = self.cte_i64(nodo, 1).ok();
                        if let Some(f) = forma.filter(|f| f.len() == 5 && f[2] == 3) {
                            let (heads, dim) = (f[3] as usize, f[4] as usize);
                            self.qkv(nodo, i, heads, dim)?
                        } else {
                            let id = self.id(nodo, 0)?;
                            Val::Fin(self.fin(id, nodo)?)
                        }
                    }
                    Val::CtxT(q, k) => {
                        let sal_v = self.vid();
                        let escala = q.escala;
                        self.pasos.push(Paso::Atencion { ent: q.v, sal: sal_v, heads: q.heads, dim: q.dim, escala });
                        let _ = k;
                        Val::Fin(F { v: sal_v, c: q.heads * 16, cabezas: Some((q.heads, q.dim)), vector: false })
                    }
                    Val::Parte(_) | Val::Forma | Val::Const => v,
                    Val::Fin(_) | Val::Afin(..) => v,
                    _ => return Err(no_soportado(nodo, "Reshape fuera de los patrones conocidos")),
                };
                self.tabla.insert(nodo.salidas[0], r);
            }
            Op::MatMul => {
                let (a, b) = (self.val(nodo, 0)?, self.val(nodo, 1)?);
                match (a, b) {
                    (Val::Parte(q), Val::Parte(k)) if q.cual == 0 && k.cual == 1 && k.trasp => {
                        self.tabla.insert(nodo.salidas[0], Val::Puntos(q, k));
                    }
                    (Val::Probs(q, k), Val::Parte(v)) if v.cual == 2 => {
                        let _ = v;
                        self.tabla.insert(nodo.salidas[0], Val::Ctx(q, k));
                    }
                    (_, Val::Const) => self.linear(nodo)?,
                    _ => return Err(no_soportado(nodo, "MatMul fuera de los patrones conocidos")),
                }
            }
            Op::Softmax { .. } => {
                match self.val(nodo, 0)? {
                    Val::Puntos(q, k) => {
                        self.tabla.insert(nodo.salidas[0], Val::Probs(q, k));
                    }
                    _ => {
                        let id = self.id(nodo, 0)?;
                        let f = self.fin(id, nodo)?;
                        if f.cabezas.is_some() || !self.g.salidas.contains(&nodo.salidas[0]) {
                            return Err(no_soportado(nodo, "Softmax que no es la salida del modelo"));
                        }
                        self.pasos.push(Paso::Salida { ent: f.v, clases: f.c });
                        self.tabla.insert(nodo.salidas[0], Val::Salida);
                    }
                }
            }
            Op::ReduceMean { .. } => {
                let id = self.id(nodo, 0)?;
                match self.val(nodo, 0)? {
                    Val::LnPot(x) => {
                        self.tabla.insert(nodo.salidas[0], Val::LnVar(x));
                    }
                    _ => {
                        let f = self.fin(id, nodo)?;
                        self.tabla.insert(nodo.salidas[0], Val::LnMedia(f.v));
                    }
                }
            }
            Op::Sub => {
                let (a, b) = (self.val(nodo, 0)?, self.val(nodo, 1)?);
                match (a, b) {
                    (Val::Fin(f), Val::LnMedia(x)) if f.v == x => {
                        self.tabla.insert(nodo.salidas[0], Val::LnResta(x));
                    }
                    _ => return Err(no_soportado(nodo, "Sub fuera del patrón de LayerNorm")),
                }
            }
            Op::Pow => match self.val(nodo, 0)? {
                Val::LnResta(x) if self.cte(nodo, 1)? == [2.0] => {
                    self.tabla.insert(nodo.salidas[0], Val::LnPot(x));
                }
                _ => return Err(no_soportado(nodo, "Pow fuera del patrón de LayerNorm")),
            },
            Op::Sqrt => match self.val(nodo, 0)? {
                Val::LnVarE(x, e) => {
                    self.tabla.insert(nodo.salidas[0], Val::LnStd(x, e));
                }
                _ => return Err(no_soportado(nodo, "Sqrt fuera del patrón de LayerNorm")),
            },
            Op::Div => match (self.val(nodo, 0)?, self.val(nodo, 1)?) {
                (Val::LnResta(x), Val::LnStd(y, e)) if x == y => {
                    self.tabla.insert(nodo.salidas[0], Val::LnDiv(x, e));
                }
                _ => return Err(no_soportado(nodo, "Div fuera del patrón de LayerNorm")),
            },
            other => return Err(no_soportado(nodo, &format!("operación {} no soportada por el rec rápido", other.tipo()))),
        }
        let _ = sal;
        Ok(())
    }

    fn suma_o_producto(&mut self, nodo: &Nodo, es_mul: bool, a: Val, b: Val) -> Resultado<()> {
        let s = nodo.salidas[0];
        let (ia, ib) = (self.id(nodo, 0)?, self.id(nodo, 1)?);
        // Forma contra constante o forma: aritmética de formas, se ignora
        if !Self::es_datos(&a) && !Self::es_datos(&b) {
            self.tabla.insert(s, Val::Forma);
            return Ok(());
        }
        // una convolución ya con activación o residual no admite más pliegues: se emite y pasa a ser un tensor
        let (mut a, mut b) = (a, b);
        if !(!es_mul && Self::es_datos(&a) && Self::es_datos(&b)) {
            for (k, id) in [(0usize, ia), (1usize, ib)] {
                let v = if k == 0 { &mut a } else { &mut b };
                if let Val::Pend(i) = *v
                    && self.pend[i].as_ref().is_some_and(|p| p.act != Activacion::Ninguna || p.res.is_some())
                {
                    let f = self.cerrar(i)?;
                    self.tabla.insert(id, Val::Fin(f));
                    *v = Val::Fin(f);
                }
            }
        }
        match (&a, &b) {
            // LayerNorm: ... * gamma + beta
            (Val::LnDiv(x, e), Val::Const) | (Val::Const, Val::LnDiv(x, e)) if es_mul => {
                let k = if matches!(a, Val::Const) { 0 } else { 1 };
                let gamma = self.cte(nodo, k)?.to_vec();
                self.tabla.insert(s, Val::LnG(*x, *e, gamma));
                return Ok(());
            }
            (Val::LnG(x, e, gamma), Val::Const) | (Val::Const, Val::LnG(x, e, gamma)) if !es_mul => {
                let k = if matches!(a, Val::Const) { 0 } else { 1 };
                let beta = self.cte(nodo, k)?.to_vec();
                let c = gamma.len();
                let sal = self.vid();
                self.pasos.push(Paso::LayerNorm { ent: *x, sal, gamma: pad16(gamma, c), beta: pad16(&beta, c), eps: *e, c });
                self.tabla.insert(s, Val::Fin(F { v: sal, c, cabezas: None, vector: false }));
                return Ok(());
            }
            (Val::LnVar(x), Val::Const) | (Val::Const, Val::LnVar(x)) if !es_mul => {
                let k = if matches!(a, Val::Const) { 0 } else { 1 };
                let eps = self.cte(nodo, k)?[0];
                self.tabla.insert(s, Val::LnVarE(*x, eps));
                return Ok(());
            }
            // atención: q * escala
            (Val::Parte(q), Val::Const) | (Val::Const, Val::Parte(q)) if es_mul && q.cual == 0 => {
                let k = if matches!(a, Val::Const) { 0 } else { 1 };
                let e = self.cte(nodo, k)?[0];
                self.tabla.insert(s, Val::Parte(Parte { escala: q.escala * e, ..q.clone() }));
                return Ok(());
            }
            // swish: x * sigmoid(x)
            (Val::Fin(f), Val::SigDe(v)) | (Val::SigDe(v), Val::Fin(f)) if es_mul && f.v == *v => {
                self.pasos.push(Paso::Swish { v: f.v });
                self.tabla.insert(s, Val::Fin(*f));
                return Ok(());
            }
            // bloque SE: x * compuerta (vector)
            (x, Val::Fin(sv)) | (Val::Fin(sv), x) if es_mul && sv.vector && matches!(x, Val::Fin(_) | Val::Afin(..)) && !matches!(x, Val::Fin(f) if f.vector) => {
                let (f, aa, bb) = match x {
                    Val::Fin(f) => (*f, vec![1.0; f.c], vec![0.0; f.c]),
                    Val::Afin(f, a, b) => (*f, a.clone(), b.clone()),
                    _ => unreachable!(),
                };
                if f.c != sv.c {
                    return Err(no_soportado(nodo, "compuerta SE con otro número de canales"));
                }
                self.pasos.push(Paso::EscalaSe { x: f.v, s: sv.v, a: pad16(&aa, f.c), b: pad16(&bb, f.c) });
                self.tabla.insert(s, Val::Fin(f));
                return Ok(());
            }
            _ => {}
        }
        // constante contra tensor
        let (dato, k_const, id_dato) = match (&a, &b) {
            (_, Val::Const) => (a.clone(), 1, ia),
            (Val::Const, _) => (b.clone(), 0, ib),
            _ => {
                // suma de dos tensores: convolución abierta + residual
                if !es_mul {
                    return self.residual(nodo, a, b);
                }
                return Err(no_soportado(nodo, "producto de dos tensores fuera de los patrones conocidos"));
            }
        };
        let c = self.cte(nodo, k_const)?.to_vec();
        self.afin_const(nodo, dato, id_dato, &c, es_mul)
    }

    fn residual(&mut self, nodo: &Nodo, a: Val, b: Val) -> Resultado<()> {
        let (pi, otro_id) = match (&a, &b) {
            (Val::Pend(i), _) => (*i, self.id(nodo, 1)?),
            (_, Val::Pend(i)) => (*i, self.id(nodo, 0)?),
            _ => return Err(no_soportado(nodo, "Add de dos tensores sin una convolución abierta")),
        };
        let f = self.fin(otro_id, nodo)?;
        let p = self.pend[pi].as_mut().ok_or_else(|| no_soportado(nodo, "convolución ya emitida"))?;
        if p.res.is_some() || f.c != p.geom.cout || f.cabezas.is_some() {
            return Err(no_soportado(nodo, "residual incompatible"));
        }
        p.res = Some(f.v);
        self.tabla.insert(nodo.salidas[0], Val::Pend(pi));
        Ok(())
    }

    /// MatMul de un tensor `[T][K]` (c16, alto 1) por pesos constantes `[K][N]`: 1x1 sobre T píxeles.
    fn linear(&mut self, nodo: &Nodo) -> Resultado<()> {
        let wid = self.id(nodo, 1)?;
        let wt = self.g.constantes.get(&wid).ok_or_else(|| no_soportado(nodo, "pesos no constantes"))?;
        if wt.rango() != 2 {
            return Err(no_soportado(nodo, "MatMul con pesos que no son 2D"));
        }
        let (k, n) = (wt.forma()[0], wt.forma()[1]);
        let wk = wt.exigir_f32()?;
        let mut w = vec![0.0f32; n * k];
        for i in 0..k {
            for o in 0..n {
                w[o * k + i] = wk[i * n + o];
            }
        }
        let id = self.id(nodo, 0)?;
        let f = self.fin(id, nodo)?;
        let mut q8 = self.q8_de(wid, n, k);
        let (mut w, mut cin) = (w, k);
        if let Some((heads, dim)) = f.cabezas {
            if k != heads * dim {
                return Err(no_soportado(nodo, "MatMul sobre la salida de atención con otra anchura"));
            }
            let mut w2 = vec![0.0f32; n * heads * 16];
            for o in 0..n {
                for h in 0..heads {
                    for d in 0..dim {
                        w2[o * heads * 16 + h * 16 + d] = w[o * k + h * dim + d];
                    }
                }
            }
            w = w2;
            cin = heads * 16;
            q8 = q8.and_then(|q| q8_cabezas(&q, heads, dim));
        } else if f.c != k {
            return Err(no_soportado(nodo, "MatMul con otra anchura de entrada"));
        }
        let geom = Geom { cin, cout: n, kh: 1, kw: 1, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 };
        let p = Pend { clase: Clase::Densa, geom, fmt: Formato::Nchwc16, w, bias: vec![0.0; n], act: Activacion::Ninguna, res: None, ent: Ent::V(f.v), vector: f.vector, nombre: nodo.nombre.clone(), q8, pre: None };
        self.pend.push(Some(p));
        self.tabla.insert(nodo.salidas[0], Val::Pend(self.pend.len() - 1));
        Ok(())
    }

    /// qkv: reordena los canales de salida de `(cual, cabeza, d)` a bloques de 16 por (cual, cabeza).
    fn qkv(&mut self, nodo: &Nodo, i: usize, heads: usize, dim: usize) -> Resultado<Val> {
        let p = self.pend[i].as_mut().ok_or_else(|| no_soportado(nodo, "convolución ya emitida"))?;
        let cin_w = p.w.len() / p.geom.cout;
        if p.geom.cout != 3 * heads * dim || p.act != Activacion::Ninguna || p.res.is_some() || dim > 16 {
            return Err(no_soportado(nodo, "qkv con otra forma"));
        }
        let ncout = 3 * heads * 16;
        let mut w2 = vec![0.0f32; ncout * cin_w];
        let mut b2 = vec![0.0f32; ncout];
        for cual in 0..3 {
            for h in 0..heads {
                for d in 0..dim {
                    let (o, o2) = ((cual * heads + h) * dim + d, (cual * heads + h) * 16 + d);
                    w2[o2 * cin_w..(o2 + 1) * cin_w].copy_from_slice(&p.w[o * cin_w..(o + 1) * cin_w]);
                    b2[o2] = p.bias[o];
                }
            }
        }
        if let Some(q) = p.q8.take() {
            let mut q2 = Capa8 { cout: ncout, cin: q.cin, esc: vec![1.0; ncout], q: vec![0i8; ncout * q.cin] };
            for cual in 0..3 {
                for h in 0..heads {
                    for d in 0..dim {
                        let (o, o2) = ((cual * heads + h) * dim + d, (cual * heads + h) * 16 + d);
                        q2.q[o2 * q.cin..(o2 + 1) * q.cin].copy_from_slice(&q.q[o * q.cin..(o + 1) * q.cin]);
                        q2.esc[o2] = q.esc[o];
                    }
                }
            }
            p.q8 = Some(q2);
        }
        p.w = w2;
        p.bias = b2;
        p.geom.cout = ncout;
        let f = self.cerrar(i)?;
        Ok(Val::Qkv(f.v, heads, dim))
    }
}

/// Compila el ONNX del rec (PP-OCRv5 latin mobile y sus hermanos con la misma estructura).
pub fn compilar(bytes: &[u8]) -> Resultado<Plan> {
    compilar_con(bytes, Precision::F32)
}

/// Como `compilar`, con la precisión de las convoluciones densas (1x1 y kxk): `Bf16` = productos bf16 con acumulación f32
/// (el tallo, depthwise, atención y elementales siguen en f32). Exige AVX512_BF16 para ir rápido; sin ella cae al escalar.
pub fn compilar_con(bytes: &[u8], prec: Precision) -> Resultado<Plan> {
    if prec == Precision::Int8 {
        // El archivo lateral se busca en `TESELA_INT8_LATERAL` (ruta); para ligarlo a una ruta de modelo, `compilar_int8`.
        let lateral = entorno::var_os("INT8_LATERAL").and_then(|r| std::fs::read(r).ok());
        let (plan, info) = compilar_int8(bytes, lateral.as_deref())?;
        if let Some(m) = &info.motivo {
            static AVISADO: std::sync::Once = std::sync::Once::new();
            AVISADO.call_once(|| eprintln!("[motor] INT8 no disponible, se compila en f32: {m}"));
        }
        return Ok(plan);
    }
    compilar_dentro(bytes, prec, None).map(|r| r.0)
}

/// Qué pasó con INT8 en `compilar_int8`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InfoInt8 {
    /// Capas del archivo lateral.
    pub capas_lateral: usize,
    /// Capas que quedaron en INT8 (1x1 y MatMul con peso que ConvDensa aceptó).
    pub capas_int8: usize,
    /// Por qué se compiló todo en f32 (sin VNNI, sin archivo lateral, sha256 distinto o archivo inválido), si fue el caso.
    pub motivo: Option<String>,
}

/// Compila el rec en INT8 (opt-in): 1x1 y MatMul con peso con los pesos s8 del archivo lateral `lateral` (ligado por sha256 a
/// `bytes`), el resto en f32. Sin AVX512-VNNI, sin archivo, con un archivo que no corresponde al modelo o inválido, compila
/// TODO en f32 sin error y lo dice en `InfoInt8::motivo`.
pub fn compilar_int8(bytes: &[u8], lateral: Option<&[u8]>) -> Resultado<(Plan, InfoInt8)> {
    let sin = |motivo: String, n: usize| -> Resultado<(Plan, InfoInt8)> {
        let (plan, _) = compilar_dentro(bytes, Precision::F32, None)?;
        Ok((plan, InfoInt8 { capas_lateral: n, capas_int8: 0, motivo: Some(motivo) }))
    };
    if !rutinas::hay_vnni() {
        return sin("la CPU (o TESELA_ISA) no ofrece AVX512-VNNI".into(), 0);
    }
    let Some(lat_bytes) = lateral else { return sin("no hay archivo lateral de pesos INT8".into(), 0) };
    let lat = match Lateral::leer(lat_bytes, &crate::lateral::sha256_de(bytes)) {
        Ok(l) => l,
        Err(m) => return sin(m, 0),
    };
    let n = lat.capas.len();
    let (plan, n_int8) = compilar_dentro(bytes, Precision::Int8, Some(&lat))?;
    let motivo = if n_int8 == 0 { Some("ninguna capa del archivo lateral coincide con el modelo".to_string()) } else { None };
    Ok((plan, InfoInt8 { capas_lateral: n, capas_int8: n_int8, motivo }))
}

/// Precisión pedida por `TESELA_PRECISION` (`f32`, `bf16`, `int8`); `None` si falta o no se reconoce.
pub fn precision_de_env() -> Option<Precision> {
    match entorno::var("PRECISION").ok()?.trim().to_ascii_lowercase().as_str() {
        "f32" => Some(Precision::F32),
        "bf16" => Some(Precision::Bf16),
        "int8" => Some(Precision::Int8),
        _ => None,
    }
}

fn compilar_dentro(bytes: &[u8], prec: Precision, lat: Option<&Lateral>) -> Resultado<(Plan, usize)> {
    // el compilador indexa formas y atributos del modelo; un modelo manipulado que pase la carga podría hacer
    // saltar un índice fuera de rango. Ese pánico (seguro, sin UB) se devuelve como error en vez de tumbar al llamador.
    // Además se ensaya el plan en seco a dos anchos: las formas del plan se deducen al compilar y, si un modelo
    // manipulado las deja incoherentes, el corte de búferes falla aquí y no en cada línea.
    std::panic::catch_unwind(|| {
        // los pesos empaquetados no pasan de 4× los del modelo (acotados por el tamaño del archivo)
        let _tope = rutinas::empaquetado::con_tope(rutinas::empaquetado::tope_para(bytes.len() / 4));
        let (plan, n_int8) = compilar_sin_red(bytes, prec, lat)?;
        if plan.alto != crate::plan::ALTO_REC || plan.clases() <= 2 {
            return Ok((plan, n_int8)); // clasificadores (textline_ori): tamaño fijo, sin ensayo de anchos
        }
        let mut tr = crate::plan::Trabajador::nuevo(&plan);
        for w in [8usize, 37] {
            let s = plan.correr(&mut tr, &vec![0.0f32; 3 * plan.alto * w], w)?;
            if s.len() != Plan::pasos_de_tiempo(w) * plan.clases() {
                return Err(ErrorMotor::Grafo(format!("el ensayo a ancho {w} dio {} valores", s.len())));
            }
        }
        Ok((plan, n_int8))
    })
    .unwrap_or_else(|p| {
        let m = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_default();
        Err(ErrorMotor::Grafo(format!("modelo no compilable (pánico al compilar: {m})")))
    })
}

fn compilar_sin_red(bytes: &[u8], prec: Precision, lat: Option<&Lateral>) -> Resultado<(Plan, usize)> {
    let mut tz = Vec::new();
    let t0 = std::time::Instant::now();
    let mut marca = |n: &'static str| tz.push((n, t0.elapsed().as_secs_f64() * 1e3));
    let m = onnx::cargar_bytes(bytes, &onnx::Limites::default())?;
    marca("decode");
    let mut g = Grafo::desde_onnx(&m)?;
    marca("grafo");
    drop(m);
    marca("drop_modelo");
    quitar_identity(&mut g);
    plegar_constantes(&mut g, None, 0)?;
    // Los rec de otros idiomas arman el sesgo de cada Conv con Reshape(constante, constante): se pliega con la
    // referencia para que el sesgo sea una constante.
    {
        let reg = ops_ref::Registro::referencia();
        let ev = ops_ref::evaluador(&reg);
        plegar_constantes(&mut g, Some(&ev), 1 << 16)?;
    }
    if neutros_a_identity(&mut g) > 0 {
        quitar_identity(&mut g);
    }
    fundir_hardswish(&mut g);
    marca("plegar");
    g.validar()?;
    if g.entradas.len() != 1 || g.salidas.len() != 1 {
        return Err(ErrorMotor::Grafo("el rec debe tener una entrada y una salida".into()));
    }
    let mut c = Comp { g: &g, tabla: HashMap::new(), pend: Vec::new(), pasos: Vec::new(), n_vid: 0, prec, lat, n_int8: 0 };
    c.tabla.insert(g.entradas[0], Val::Entrada);
    for nodo in &g.nodos {
        c.nodo(nodo)?;
    }
    if !matches!(c.tabla.get(&g.salidas[0]), Some(Val::Salida)) {
        return Err(ErrorMotor::Grafo("la salida del modelo no es el softmax final reconocido".into()));
    }
    let clases = match c.pasos.last() {
        Some(Paso::Salida { clases, .. }) => *clases,
        _ => return Err(ErrorMotor::Grafo("el último paso no es la salida".into())),
    };
    marca("nodos");
    let pasos = fusionar(c.pasos)?;
    let alto = match g.valores.get(g.entradas[0]).and_then(|v| v.forma.as_ref()).and_then(|f| f.get(2)) {
        Some(ir::Dim::Fijo(h)) if *h > 0 => *h,
        _ => crate::plan::ALTO_REC,
    };
    marca("fusionar");
    let plan = Plan::nuevo(pasos, c.n_vid, clases, alto);
    marca("plan");
    if entorno::var_os("TRAZA").is_some() {
        eprintln!("[compilar] {tz:?}");
    }
    Ok((plan, c.n_int8))
}

/// Reescribe como `Identity` los `Add` con un escalar 0 y los `Mul` con un escalar 1 (el `assign` de Paddle exportado como
/// `x + 0`). Solo con una constante f32 de un elemento, que no cambia la forma de `x`. Devuelve cuántos reescribió.
fn neutros_a_identity(g: &mut Grafo) -> usize {
    let mut n_cambios = 0;
    for k in 0..g.nodos.len() {
        let (neutro, es_add) = match g.nodos[k].op {
            Op::Add => (0.0f32, true),
            Op::Mul => (1.0f32, false),
            _ => continue,
        };
        let _ = es_add;
        let ent = g.nodos[k].entradas.clone();
        if ent.len() != 2 {
            continue;
        }
        for (c, x) in [(1usize, 0usize), (0, 1)] {
            let (Some(ic), Some(ix)) = (ent[c], ent[x]) else { continue };
            let es_neutro = g.constantes.get(&ic).is_some_and(|t| t.len() == 1 && t.rango() <= 1 && t.exigir_f32().is_ok_and(|v| v[0] == neutro));
            let x_fuera_constantes = !g.constantes.contains_key(&ix);
            if es_neutro && x_fuera_constantes {
                g.nodos[k].op = Op::Identity;
                g.nodos[k].entradas = vec![Some(ix)];
                n_cambios += 1;
                break;
            }
        }
    }
    n_cambios
}

/// Paddle exporta hardswish como `HardSigmoid(x) * x` (dos nodos con `x` consumido dos veces); `Op::HardSwish` es lo mismo
/// (`x * clip(x/6 + 1/2, 0, 1)`) y el compilador lo absorbe como activación de la convolución que produce `x`.
/// Reescribe el patrón cuando `HardSigmoid` tiene alfa 1/6, beta 1/2 y su salida solo la lee ese `Mul`.
fn fundir_hardswish(g: &mut Grafo) -> usize {
    let mut lecturas: HashMap<ValorId, usize> = HashMap::new();
    for n in &g.nodos {
        for e in n.entradas.iter().flatten() {
            *lecturas.entry(*e).or_default() += 1;
        }
    }
    let salidas: Vec<ValorId> = g.salidas.clone();
    // productor de cada valor que sale de un HardSigmoid de hardswish: (índice del nodo, entrada x)
    let mut hs: HashMap<ValorId, (usize, ValorId)> = HashMap::new();
    for (i, n) in g.nodos.iter().enumerate() {
        if let Op::HardSigmoid { alfa, beta } = n.op
            && (alfa - 1.0 / 6.0).abs() < 1e-4
            && (beta - 0.5).abs() < 1e-4
            && let (Some(Some(x)), Some(&y)) = (n.entradas.first(), n.salidas.first())
            && lecturas.get(&y) == Some(&1)
            && !salidas.contains(&y)
        {
            hs.insert(y, (i, *x));
        }
    }
    let mut quitar: Vec<usize> = Vec::new();
    for n in g.nodos.iter_mut() {
        if !matches!(n.op, Op::Mul) || n.entradas.len() != 2 {
            continue;
        }
        let (Some(a), Some(b)) = (n.entradas[0], n.entradas[1]) else { continue };
        for (h, x) in [(a, b), (b, a)] {
            if let Some(&(i, xh)) = hs.get(&h)
                && xh == x
            {
                n.op = Op::HardSwish;
                n.entradas = vec![Some(x)];
                quitar.push(i);
                break;
            }
        }
    }
    let n = quitar.len();
    let mut k = 0;
    g.nodos.retain(|_| {
        let conservar = !quitar.contains(&k);
        k += 1;
        conservar
    });
    n
}

/// Absorbe en el epílogo de la convolución que los produce los `Afin` y `Swish` que la siguen sobre el mismo valor:
/// `conv -> swish` pasa a ser activación Swish; `conv -> afin` pasa a ser afín posterior (`y = a2*y + b2`).
fn fusionar(pasos: Vec<Paso>) -> Resultado<Vec<Paso>> {
    #[derive(PartialEq)]
    enum Que {
        Nada,
        Swish,
        Afin,
        AfinPool,
    }
    let mut sal: Vec<Paso> = Vec::with_capacity(pasos.len());
    for paso in pasos {
        let que = match (sal.last(), &paso) {
            (Some(Paso::Conv { c, sal: vs, res, .. }), Paso::Swish { v }) if v == vs && res.is_none() && c.activacion() == Activacion::Ninguna && !c.tiene_posafin() => Que::Swish,
            (Some(Paso::Conv { c, sal: vs, .. }), Paso::Afin { v, .. }) if v == vs && !c.tiene_posafin() => Que::Afin,
            (Some(Paso::Gap { sal: vs, post: None, .. } | Paso::AvgPool { sal: vs, post: None, .. }), Paso::Afin { v, .. }) if v == vs => Que::AfinPool,
            _ => Que::Nada,
        };
        if que == Que::Nada {
            sal.push(paso);
            continue;
        }
        if que == Que::AfinPool {
            let Paso::Afin { a, b, .. } = paso else { unreachable!() };
            match sal.last_mut() {
                Some(Paso::Gap { post, .. } | Paso::AvgPool { post, .. }) => *post = Some((a, b)),
                _ => unreachable!(),
            }
            continue;
        }
        let Some(Paso::Conv { c, ent, sal: vs, res, mut desc }) = sal.pop() else { unreachable!() };
        let c = match paso {
            Paso::Swish { .. } => {
                desc.push_str(" +swish");
                c.con_activacion(Activacion::Swish)
            }
            Paso::Afin { a, b, .. } => {
                let cout = c.geom().cout;
                desc.push_str(" +afin");
                c.con_posafin(&a[..cout], &b[..cout]).map_err(|e| ErrorMotor::Grafo(format!("{desc}: {e}")))?
            }
            _ => unreachable!(),
        };
        sal.push(Paso::Conv { c, ent, sal: vs, res, desc });
    }
    Ok(sal)
}

#[cfg(test)]
mod pruebas_auto_pad {
    use super::*;

    #[test]
    fn auto_pad_stride_1_segun_la_especificacion() {
        // k=2: total 1 por eje; SAME_UPPER pone el sobrante abajo/derecha, SAME_LOWER arriba/izquierda
        assert_eq!(pads_de_auto_pad(AutoPad::MismoSuperior, &[2, 2], &[1, 1], None), Some(vec![0, 0, 1, 1]));
        assert_eq!(pads_de_auto_pad(AutoPad::MismoInferior, &[2, 2], &[1, 1], None), Some(vec![1, 1, 0, 0]));
        // k impar: simétrico
        assert_eq!(pads_de_auto_pad(AutoPad::MismoSuperior, &[3, 5], &[1, 1], None), Some(vec![1, 2, 1, 2]));
        assert_eq!(pads_de_auto_pad(AutoPad::MismoInferior, &[3, 5], &[1, 1], None), Some(vec![1, 2, 1, 2]));
        // dilatación 2 con k=3: campo efectivo 5, total 4
        assert_eq!(pads_de_auto_pad(AutoPad::MismoSuperior, &[3, 3], &[1, 1], Some(&[2, 2])), Some(vec![2, 2, 2, 2]));
        // k mixto: 2 en alto (0,1) y 4 en ancho (1,2)
        assert_eq!(pads_de_auto_pad(AutoPad::MismoSuperior, &[2, 4], &[1, 1], None), Some(vec![0, 1, 1, 2]));
        assert_eq!(pads_de_auto_pad(AutoPad::MismoInferior, &[2, 4], &[1, 1], None), Some(vec![1, 2, 0, 1]));
        // VALID y NOTSET no rellenan por sí mismos
        assert_eq!(pads_de_auto_pad(AutoPad::Valido, &[3, 3], &[2, 2], None), Some(vec![0, 0, 0, 0]));
    }

    #[test]
    fn auto_pad_same_con_stride_mayor_que_1_se_rechaza() {
        // el relleno depende de la paridad del tamaño de la entrada, que el compilador no conoce
        assert_eq!(pads_de_auto_pad(AutoPad::MismoSuperior, &[3, 3], &[2, 2], None), None);
        assert_eq!(pads_de_auto_pad(AutoPad::MismoInferior, &[3, 3], &[1, 2], None), None);
        assert_eq!(pads_de_auto_pad(AutoPad::MismoSuperior, &[3, 3], &[1], None), None);
    }
}
