//! Operaciones f32 de la ruta rápida que sustituyen a las de referencia (MatMul, Transpose, aritmética con
//! transmisión, sigmoide, tanh y Relu). Todas conservan la referencia como respaldo para lo que no cubren (otros tipos,
//! formas raras). También se instalan en los cuerpos de Loop/If (ver `ops_ref::con_ampliacion`).
use nucleo::{DType, ErrorMotor, Layout, Resultado, Tensor};
use ops_ref::{Operacion, Registro, forma_broadcast};
use rutinas::{Unaria, unaria_f32};

use crate::rapida::hilos_por_defecto;

pub(crate) fn hilos() -> usize {
    static H: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *H.get_or_init(hilos_por_defecto)
}

/// Elementos mínimos de una operación elemental para repartirla en hilos (~25 us de trabajo en un hilo).
const MIN_ELEM_PAR: usize = 1 << 15;

/// Reparte `trabajos` entre los hilos de la reserva con una cola (cada trabajo lo toma un solo hilo).
pub(crate) fn repartir<T: Send>(trabajos: Vec<T>, f: impl Fn(T) + Sync) {
    let n = trabajos.len();
    if n <= 1 || hilos() <= 1 {
        trabajos.into_iter().for_each(f);
        return;
    }
    let cola = std::sync::Mutex::new(trabajos);
    let obra = || {
        while let Some(t) = cola.lock().ok().and_then(|mut c| c.pop()) {
            f(t);
        }
    };
    rutinas::pool::en_paralelo(hilos().min(n), &obra);
}

/// Parte `n` elementos en trozos para `repartir`: ninguno por debajo de `MIN_ELEM_PAR / 2` y a lo sumo 2 por hilo.
pub(crate) fn trozo_elementos(n: usize) -> usize {
    trozo_minimo(n, MIN_ELEM_PAR)
}

/// Como `trozo_elementos` con otro mínimo (las operaciones caras por elemento, como exp, reparten desde menos).
pub(crate) fn trozo_minimo(n: usize, minimo: usize) -> usize {
    if n < minimo || hilos() <= 1 {
        return n.max(1);
    }
    n.div_ceil(hilos() * 2).max(minimo / 2)
}

/// Instala las operaciones rápidas sobre un registro de referencia.
pub fn ampliar(r: &mut Registro) {
    ampliar_con(r, UMBRAL_SOFTMAX);
}

/// Como `ampliar`, con el largo mínimo de fila desde el que el Softmax es vectorial (`umbral_softmax`).
pub fn ampliar_con(r: &mut Registro, umbral_softmax: usize) {
    r.reemplazar("", "MatMul", |n| Ok(Box::new(MatMul::nuevo(ref_op(n)?))));
    r.reemplazar("", "Conv", |n| match &n.op {
        ir::Op::Conv(a) if a.grupo == 1 && a.auto_pad == ir::AutoPad::NoUsado && entorno::var_os("SIN_CONV_GEMM").is_none() => {
            let par = |v: &Option<Vec<usize>>, d: usize| match v {
                None => Some([d; 2]),
                Some(v) if v.len() == 2 => Some([v[0], v[1]]),
                _ => None,
            };
            let pads = match &a.pads {
                None => Some([0; 4]),
                Some(p) if p.len() == 4 => Some([p[0], p[1], p[2], p[3]]),
                _ => None,
            };
            match (par(&a.strides, 1), par(&a.dilaciones, 1), pads) {
                (Some(s), Some([1, 1]), Some(p)) if s[0] >= 1 && s[1] >= 1 && p[0] == 0 && p[2] == 0 => Ok(Box::new(ConvGemm { paso: s[1], pad_i: p[1], pad_d: p[3], fb: ref_op(n)?, cache: Default::default() })),
                _ => ref_op(n),
            }
        }
        _ => ref_op(n),
    });
    r.reemplazar("", "Gemm", |n| match &n.op {
        ir::Op::General(og) if og.tipo == "Gemm" && og.entero("transA").unwrap_or(0) == 0 && og.real("alpha").unwrap_or(1.0) == 1.0 => {
            Ok(Box::new(GemmRapida { tb: og.entero("transB").unwrap_or(0) != 0, beta: og.real("beta").unwrap_or(1.0), fb: ref_op(n)?, cache: Default::default() }))
        }
        _ => ref_op(n),
    });
    r.reemplazar("", "Transpose", |n| match &n.op {
        ir::Op::Transpose { perm } => Ok(Box::new(Transpose { perm: perm.clone(), fb: ref_op(n)? })),
        _ => ref_op(n),
    });
    r.reemplazar("", "Add", |n| Ok(Box::new(Binaria { f: Aritm::Suma, fb: ref_op(n)? })));
    r.reemplazar("", "Sub", |n| Ok(Box::new(Binaria { f: Aritm::Resta, fb: ref_op(n)? })));
    r.reemplazar("", "Mul", |n| Ok(Box::new(Binaria { f: Aritm::Producto, fb: ref_op(n)? })));
    r.reemplazar("", "Div", |n| Ok(Box::new(Binaria { f: Aritm::Division, fb: ref_op(n)? })));
    r.reemplazar("", "Sigmoid", |n| Ok(Box::new(Elemental { u: Some(Unaria::Sigmoide), fb: ref_op(n)? })));
    r.reemplazar("", "Tanh", |n| Ok(Box::new(Elemental { u: Some(Unaria::Tanh), fb: ref_op(n)? })));
    r.reemplazar("", "Resize", |n| match &n.op {
        ir::Op::Resize(a) => {
            let mut a = a.clone();
            let v10 = n.opset < 11;
            if v10 {
                a.coord = ir::CoordResize::Asymmetric;
                a.nearest = ir::ModoNearest::Floor;
            }
            Ok(Box::new(Resize { a, v10, fb: ref_op(n)? }))
        }
        _ => ref_op(n),
    });
    r.reemplazar("", "Concat", |n| match &n.op {
        ir::Op::Concat { eje } => Ok(Box::new(Concat { eje: *eje, fb: ref_op(n)? })),
        _ => ref_op(n),
    });
    r.reemplazar("", "Slice", |n| Ok(Box::new(Slice { fb: ref_op(n)? })));
    r.reemplazar("", "Relu", |n| Ok(Box::new(Elemental { u: None, fb: ref_op(n)? })));
    r.reemplazar("", "Sqrt", |n| Ok(Box::new(RaizRapida { fb: ref_op(n)? })));
    r.reemplazar("", "Abs", |n| Ok(Box::new(crate::expand_abs::AbsRapido { fb: ref_op(n)? })));
    r.reemplazar("", "Expand", |n| Ok(Box::new(crate::expand_abs::ExpandRapido { fb: ref_op(n)? })));
    r.reemplazar("", "Cast", |n| match &n.op {
        ir::Op::General(og) if og.tipo == "Cast" => match og.entero("to") {
            Some(a @ (1 | 7 | 9)) => Ok(Box::new(crate::mascaras::CastRapido { a, fb: ref_op(n)? })),
            _ => ref_op(n),
        },
        _ => ref_op(n),
    });
    r.reemplazar("", "Gather", |n| match &n.op {
        ir::Op::Gather { eje } => Ok(Box::new(crate::movimiento::GatherRapido { eje: *eje, fb: ref_op(n)? })),
        _ => ref_op(n),
    });
    r.reemplazar("", "DepthToSpace", |n| match &n.op {
        ir::Op::General(og) if og.tipo == "DepthToSpace" => match og.entero("blocksize").and_then(|b| usize::try_from(b).ok()) {
            Some(b) if b > 0 => Ok(Box::new(crate::movimiento::DepthToSpaceRapido { b, crd: og.cadena("mode").unwrap_or("DCR") == "CRD", fb: ref_op(n)? })),
            _ => ref_op(n),
        },
        _ => ref_op(n),
    });
    r.reemplazar("", "Not", |n| Ok(Box::new(crate::mascaras::NotRapido { fb: ref_op(n)? })));
    r.reemplazar("", "Greater", |n| Ok(Box::new(crate::ordenes::Comparacion { orden: crate::ordenes::Orden::Mayor, fb: ref_op(n)? })));
    r.reemplazar("", "Less", |n| Ok(Box::new(crate::ordenes::Comparacion { orden: crate::ordenes::Orden::Menor, fb: ref_op(n)? })));
    r.reemplazar("", "PRelu", |n| Ok(Box::new(PReluRapida { fb: ref_op(n)? })));
    r.reemplazar("", "ConvTranspose", |n| match &n.op {
        ir::Op::ConvTranspose(a) => Ok(Box::new(crate::convtrans::ConvTransposeRapida {
            paso: a.strides.clone(),
            dilaciones: a.dilaciones.clone(),
            pads: a.pads.clone(),
            salida_extra: a.output_padding.clone(),
            grupo: a.grupo,
            hilos: hilos(),
            fb: ref_op(n)?,
        })),
        _ => ref_op(n),
    });
    r.reemplazar("", "GlobalAveragePool", |n| Ok(Box::new(crate::media::MediaEspacial { reduce: None, hilos: hilos(), fb: ref_op(n)? })));
    r.reemplazar("", "ReduceMean", |n| match &n.op {
        ir::Op::ReduceMean { ejes, mantener_dims, .. } => Ok(Box::new(crate::media::MediaEspacial {
            reduce: Some(crate::media::ReduceMeanAtrib { ejes: ejes.clone(), mantener: *mantener_dims }),
            hilos: hilos(),
            fb: ref_op(n)?,
        })),
        _ => ref_op(n),
    });
    r.reemplazar("", "MaxPool", |n| match crate::maxpool::parametros(n) {
        Some((kernel, paso, pads)) => Ok(Box::new(crate::maxpool::MaxPoolRapida { kernel, paso, pads, hilos: hilos(), fb: ref_op(n)? })),
        None => ref_op(n),
    });
    ampliar_vectoriales(r, umbral_softmax);
    ampliar_pad(r);
    crate::varias::ampliar(r);
}

/// MAC de `lotes` productos m×k·k×n, saturado (para `plazo::partir`).
pub(crate) fn mac(lotes: usize, m: usize, n: usize, k: usize) -> u64 {
    (lotes as u64).saturating_mul(m as u64).saturating_mul(n as u64).saturating_mul(k as u64)
}

fn ref_op(n: &ir::Nodo) -> Resultado<Box<dyn Operacion>> {
    Registro::referencia().crear(n)
}

/// el panel de trabajo del GEMM (k·nr por hilo) cuenta en el presupuesto del nodo antes de reservarse y se
/// descuenta al soltar la guarda. `None` si no hay panel o no hay contexto.
pub(crate) struct PanelContado(u64, u64);

impl Drop for PanelContado {
    fn drop(&mut self) {
        nucleo::presupuesto::devolver_bufer(self.0, self.1);
    }
}

/// Cuenta `bytes` de temporales (no el panel) en el presupuesto del nodo; se descuentan al soltar la guarda.
pub(crate) fn contar_bufer(bytes: usize) -> Resultado<PanelContado> {
    let b = bytes as u64;
    if b == 0 {
        return Ok(PanelContado(0, 0));
    }
    Ok(PanelContado(b, nucleo::presupuesto::cargar_bufer(b)?))
}

/// `vec![0.0; n]` falible: sin memoria es un error del nodo y no un aborto del proceso.
pub(crate) fn ceros_f32_falible(n: usize) -> Resultado<Vec<f32>> {
    rutinas::memoria::ceros::<f32>(n).map_err(|s| ejec(s.to_string()))
}

/// Como `contar_panel_gemm`; con `trans_b = false` y B por filas el GEMM no usa panel cuando `n` es múltiplo del ancho y
/// `m` cabe en un bloque de filas (`bytes_panel_gemm_b`).
pub(crate) fn contar_panel_gemm_b(m: usize, n: usize, k: usize, lote: usize, trans_b: bool) -> Resultado<PanelContado> {
    let b = rutinas::bytes_panel_gemm_b(m, n, k, lote, hilos(), trans_b) as u64;
    if b == 0 {
        return Ok(PanelContado(0, 0));
    }
    Ok(PanelContado(b, nucleo::presupuesto::cargar_bufer(b)?))
}

fn ejec(m: impl Into<String>) -> ErrorMotor {
    ErrorMotor::Ejecucion(m.into())
}

fn arg<'a>(e: &[Option<&'a Tensor>], i: usize, op: &str) -> Resultado<&'a Tensor> {
    e.get(i).copied().flatten().ok_or_else(|| ejec(format!("{op}: falta la entrada {i}")))
}

// ---------------------------------------------------------------------------------------------------------- MatMul

struct MatMul {
    fb: Box<dyn Operacion>,
    cache: std::sync::Mutex<CacheB>,
    /// la B que se repite se empaqueta en bf16 (cuerpos de Loop/If con Precision::Bf16).
    bf16: bool,
    /// B constante ya empaquetada en bf16 al fundir (MatMul con epílogo en `Precision::Bf16`).
    fija: Option<std::sync::Arc<rutinas::BEmpaquetada>>,
}

/// Pesos empaquetados de un MatMul cuya `B` es siempre el mismo tensor (típico: pesos constantes o llevados sin cambio
/// por un Loop). Se guarda la huella del tensor y se empaqueta la segunda vez que llega la misma `B`; una `B` que cambia
/// en cada llamada nunca se empaqueta.: antes se guardaba un CLON del tensor (para que su dirección no pudiera
/// reutilizarse), y con una `B` de activación (una entrada o un valor intermedio) ese clon dejaba vivo su búfer después
/// de la llamada, fuera del presupuesto y de `liberar_memoria`. La huella no lo retiene: si el búfer se soltó, no es la
/// misma `B` (y el empaquetado de una `B` que ya no existe se suelta en cuanto el nodo vuelve a correr).
#[derive(Default)]
struct CacheB {
    visto: Option<nucleo::Huella>,
    emp: Option<(nucleo::Huella, std::sync::Arc<rutinas::BEmpaquetada>)>,
}

/// `B` mínima (elementos) para que valga la pena empaquetar.
const MIN_B_EMPAQUETADA: usize = 1 << 14;
/// `TESELA_PESOS_F16` (opt-in: cambia la salida): `1` guarda en binary16 la `B` de MatMul de 128K elementos o más;
/// `2`, solo las de 1M o más (la matriz del vocabulario). Devuelve el mínimo de elementos, o `usize::MAX` si está apagado.
fn min_b_f16() -> usize {
    static P: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *P.get_or_init(|| match entorno::var("PESOS_F16").as_deref() {
        Ok("1") => 1 << 17,
        Ok("2") => 1 << 20,
        _ => usize::MAX,
    })
}

impl MatMul {
    fn nuevo(fb: Box<dyn Operacion>) -> MatMul {
        MatMul { fb, cache: Default::default(), bf16: false, fija: None }
    }

    fn empaquetada(&self, b: &Tensor, k: usize, n: usize) -> Option<std::sync::Arc<rutinas::BEmpaquetada>> {
        if let Some(f) = &self.fija {
            return (f.k() == k && f.n() == n).then(|| f.clone());
        }
        empaquetar_con_cache(&self.cache, b, k, n, false, self.bf16)
    }
}

/// Empaqueta `b` (`k x n`; con `trans`, `b` viene como `n x k`) y la retiene en `cache` desde la segunda vez que llega
/// el mismo tensor.
fn empaquetar_con_cache(cache: &std::sync::Mutex<CacheB>, b: &Tensor, k: usize, n: usize, trans: bool, bf16: bool) -> Option<std::sync::Arc<rutinas::BEmpaquetada>> {
    if k * n < MIN_B_EMPAQUETADA {
        return None;
    }
    // un candado envenenado se recupera. Es seguro porque `emp` y `visto` solo se escriben DESPUÉS de empaquetar
    // (y de reservar la copia): un pánico dentro de esta función deja la caché como estaba, o con `emp = None` (valor válido).
    let mut c = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((h, e)) = &c.emp {
        if h.es(b) {
            return Some(e.clone());
        }
        if !h.viva() {
            c.emp = None;
        }
    }
    if c.visto.as_ref().is_some_and(|h| h.es(b)) {
        // la copia traspuesta y la B empaquetada (cota: n redondeado a 32 columnas) cuentan en el presupuesto del nodo mientras
        // se arman; si no caben, se sigue sin empaquetar (la ruta sin empaquetar cuenta lo suyo y da el error)
        let bytes = k.saturating_mul(n.div_ceil(32).saturating_mul(32)).saturating_add(if trans { k.saturating_mul(n) } else { 0 }).saturating_mul(4);
        let _cuenta = contar_bufer(bytes).ok()?;
        let tmp;
        let fuente: &[f32] = if trans {
            let mut v = ceros_f32_falible(k * n).ok()?;
            trasponer_2d(b.f32s(), k, &mut v, n, k, n);
            tmp = v;
            &tmp
        } else {
            b.f32s()
        };
        let bf = if bf16 { rutinas::empaquetar_b_bf16(k, n, fuente) } else { None };
        let mitad = if bf.is_none() && k * n >= min_b_f16() { rutinas::empaquetar_b_f16(k, n, fuente) } else { None };
        let e = std::sync::Arc::new(match bf.or(mitad) {
            Some(e) => e,
            None => rutinas::empaquetar_b(k, n, fuente)?,
        });
        c.emp = Some((b.huella(), e.clone()));
        c.visto = None;
        return Some(e);
    }
    c.visto = Some(b.huella());
    None
}


/// Paso del epílogo de un MatMul: `acc = f(acc, rhs)` (o `f(rhs, acc)`) con un escalar o un vector del largo de N.
#[derive(Clone, Debug)]
pub(crate) struct PasoEpi {
    pub f: Aritm,
    /// `Some(i)` = vector en la entrada `2 + i` del nodo; `None` = el escalar `c`.
    pub fila: Option<usize>,
    pub c: f32,
    pub acc_izq: bool,
}

/// `MatMul` seguido de pasos por escalar o por vector (sesgo, escala) en un nodo: se aplican a cada tramo de C al
/// salir del kernel, mientras está en caché, con la misma aritmética f32 de los nodos sueltos.
pub(crate) struct MatMulEpi {
    mm: MatMul,
    pasos: Vec<PasoEpi>,
    /// Cadena elemental sin entradas externas que sigue a los pasos (GELU, SiLU...).
    cadena: Option<crate::elemental::Programa>,
    n_filas: usize,
    resp: crate::elemental::Secuencia,
    vistas: Vistas,
}

/// Permutaciones (vistas) de los operandos y de la salida de un `MatMulEpi`: el MatMul lee `A` y `B` como
/// `trasponer(fuente, perm)` y escribe `C` como `trasponer(C lógica, perm_c)`, sin materializar los Transpose que el
/// grafo traía antes y después. Si en ejecución los pasos de fila no encajan con los kernels, corre la secuencia original.
#[derive(Clone, Debug, Default)]
pub(crate) struct Vistas {
    pub a: Option<Vec<usize>>,
    pub b: Option<Vec<usize>>,
    pub c: Option<Vec<usize>>,
}

impl Vistas {
    pub(crate) fn alguna(&self) -> bool {
        self.a.is_some() || self.b.is_some() || self.c.is_some()
    }
}

/// ¿`p` es una permutación de `0..rango`?
pub(crate) fn es_permutacion(p: &[usize], rango: usize) -> bool {
    let mut visto = vec![false; rango];
    p.len() == rango
        && p.iter().all(|&i| {
            let ok = i < rango && !visto[i];
            if ok {
                visto[i] = true;
            }
            ok
        })
}

impl MatMulEpi {
    pub(crate) fn nuevo(fb: Box<dyn Operacion>, pasos: Vec<PasoEpi>, cadena: Option<crate::elemental::Programa>, n_filas: usize, resp: crate::elemental::Secuencia) -> Self {
        MatMulEpi { mm: MatMul::nuevo(fb), pasos, cadena, n_filas, resp, vistas: Vistas::default() }
    }

    pub(crate) fn con_vistas(mut self, v: Vistas) -> Self {
        self.vistas = v;
        self
    }

    pub(crate) fn con_fija(mut self, f: Option<std::sync::Arc<rutinas::BEmpaquetada>>) -> Self {
        self.mm.fija = f;
        self
    }

    /// Epílogo de cada tramo de C: los pasos por escalar o vector y, si hay, la cadena elemental.
    fn epilogo<'a>(&'a self, filas: &'a [&'a [f32]], en: &'a Option<crate::elemental::Entradas<'a>>) -> impl Fn(usize, usize, &mut [f32]) + Sync + 'a {
        move |fila: usize, col0: usize, d: &mut [f32]| {
            aplicar_pasos(&self.pasos, filas, col0, d);
            if let (Some(p), Some(en)) = (&self.cadena, en) {
                p.segmento(en, fila, col0, d);
            }
        }
    }

    /// Camino con vistas. `None` = no encaja (formas, pasos o tipos): el llamador corre la secuencia original.
    fn ejecutar_vista(&self, e: &[Option<&Tensor>]) -> Option<Resultado<Vec<Tensor>>> {
        let (a, b) = (e.first().copied().flatten()?, e.get(1).copied().flatten()?);
        if a.dtype() != DType::F32 || b.dtype() != DType::F32 || e.len() != 2 + self.n_filas {
            return None;
        }
        let permutar = |t: &Tensor, p: &Option<Vec<usize>>| -> Option<(Vec<usize>, Vec<usize>)> {
            let st = nucleo::strides_contiguos(t.forma());
            match p {
                Some(p) if es_permutacion(p, t.rango()) => Some((p.iter().map(|&i| t.forma()[i]).collect(), p.iter().map(|&i| st[i]).collect())),
                Some(_) => None,
                None => Some((t.forma().to_vec(), st)),
            }
        };
        let ((fa, sa), (fb, sb)) = (permutar(a, &self.vistas.a)?, permutar(b, &self.vistas.b)?);
        let (ra, rb) = (fa.len(), fb.len());
        if ra < 2 || rb < 2 {
            return None;
        }
        let (m, k) = (fa[ra - 2], fa[ra - 1]);
        let (k2, n) = (fb[rb - 2], fb[rb - 1]);
        if k != k2 || m == 0 || n < 2 || k == 0 {
            return None;
        }
        // A: k contiguo. B: n contiguo, o k contiguo (traspuesta).
        if k > 1 && sa[ra - 1] != 1 {
            return None;
        }
        let lda = if m == 1 { k } else { sa[ra - 2] };
        let (trans_b, ldb) = if sb[rb - 1] == 1 {
            (false, if k == 1 { n } else { sb[rb - 2] })
        } else if sb[rb - 2] == 1 || k == 1 {
            (true, sb[rb - 1])
        } else {
            return None;
        };
        let (la, lb) = (&fa[..ra - 2], &fb[..rb - 2]);
        let lote = forma_broadcast(la, lb).ok()?;
        // con plazo, lo grande va por la secuencia original, que sí tiene puntos de control
        if crate::plazo::partir(mac(lote.iter().fold(1, |p: usize, &d| p.saturating_mul(d)), m, n, k)) {
            return None;
        }
        let rl = lote.len();
        let est_lote = |l: &[usize], s: &[usize]| -> Vec<usize> {
            (0..rl).map(|i| if i + l.len() < rl { 0 } else { let j = i + l.len() - rl; if l[j] == 1 { 0 } else { s[j] } }).collect()
        };
        let (sla, slb) = (est_lote(la, &sa[..ra - 2]), est_lote(lb, &sb[..rb - 2]));
        // C lógica = lote + [m, n]; su disposición real viene de la permutación de salida.
        let mut c_log = lote.clone();
        c_log.push(m);
        c_log.push(n);
        let (forma_sal, sc) = match &self.vistas.c {
            Some(p) if es_permutacion(p, c_log.len()) => {
                let fs: Vec<usize> = p.iter().map(|&i| c_log[i]).collect();
                let st = nucleo::strides_contiguos(&fs);
                let mut sc = vec![0usize; c_log.len()];
                for (i, &pi) in p.iter().enumerate() {
                    sc[pi] = st[i];
                }
                (fs, sc)
            }
            Some(_) => return None,
            None => (c_log.clone(), nucleo::strides_contiguos(&c_log)),
        };
        let rc = c_log.len();
        if sc[rc - 1] != 1 {
            return None;
        }
        let ldc = if m == 1 { n } else { sc[rc - 2] };
        let total = match nucleo::comprobar_forma(&forma_sal) {
            Ok(t) => t,
            Err(e) => return Some(Err(e)),
        };
        if total == 0 {
            return None;
        }
        let nf = n;
        let filas: Option<Vec<&[f32]>> = (0..self.n_filas).map(|i| e[2 + i].filter(|t| t.dtype() == DType::F32 && t.rango() == 1 && t.len() == nf).map(|t| t.f32s())).collect();
        let filas = filas?;
        let en = match &self.cadena {
            Some(p) => Some(p.preparar(&[], &[], &[1])?),
            None => None,
        };
        let offs = lote_offsets3(&lote, &sla, &slb, &sc[..rl]);
        let mut out = match Tensor::sin_iniciar_f32(&[total]) {
            Ok(o) => o,
            Err(e) => return Some(Err(e)),
        };
        let con_epi = !self.pasos.is_empty() || self.cadena.is_some();
        let epi = self.epilogo(&filas, &en);
        let _panel = match contar_panel_gemm_b(m, n, k, offs.len(), trans_b) {
            Ok(p) => p,
            Err(e) => return Some(Err(e)),
        };
        let r = rutinas::sgemm_lote_vista(m, n, k, &offs, a.f32s(), lda, b.f32s(), ldb, trans_b, out.f32s_mut(), ldc, hilos(), if con_epi { Some(&epi) } else { None });
        if r.is_err() {
            return None;
        }
        Some(out.con_forma(&forma_sal).map(|t| vec![t]))
    }
}

/// Aplica los pasos de un epílogo a un tramo `d` que empieza en la columna `col0` del vector de cada paso.
pub(crate) fn aplicar_pasos(pasos: &[PasoEpi], filas: &[&[f32]], col0: usize, d: &mut [f32]) {
    let len = d.len();
    for p in pasos {
        let f = p.f;
        match (p.fila, p.acc_izq) {
            (Some(i), true) => {
                let r = &filas[i][col0..col0 + len];
                match f {
                    Aritm::Suma => d.iter_mut().zip(r).for_each(|(a, &b)| *a += b),
                    Aritm::Resta => d.iter_mut().zip(r).for_each(|(a, &b)| *a -= b),
                    Aritm::Producto => d.iter_mut().zip(r).for_each(|(a, &b)| *a *= b),
                    Aritm::Division => d.iter_mut().zip(r).for_each(|(a, &b)| *a /= b),
                }
            }
            (Some(i), false) => {
                let r = &filas[i][col0..col0 + len];
                d.iter_mut().zip(r).for_each(|(a, &b)| *a = aplicar(f, b, *a));
            }
            (None, true) => {
                let c = p.c;
                match f {
                    Aritm::Suma => d.iter_mut().for_each(|a| *a += c),
                    Aritm::Resta => d.iter_mut().for_each(|a| *a -= c),
                    Aritm::Producto => d.iter_mut().for_each(|a| *a *= c),
                    Aritm::Division => d.iter_mut().for_each(|a| *a /= c),
                }
            }
            (None, false) => {
                let c = p.c;
                d.iter_mut().for_each(|a| *a = aplicar(f, c, *a));
            }
        }
    }
}

/// Una de las proyecciones que comparten entrada: sus pasos de epílogo y los vectores (sesgos) que indexan.
pub(crate) struct ParteProy {
    pub pasos: Vec<PasoEpi>,
    pub filas: Vec<Vec<f32>>,
}

/// Varios `MatMul` de pesos constantes y la misma entrada (q, k y v de una atención; K y V de una atención cruzada) en UN
/// GEMM de `N = suma de anchos`: una sola pasada sobre A y una llamada al pool en vez de varias; cada proyección sale
/// en su propio tensor, con su sesgo aplicado al salir del kernel. Cada elemento se calcula igual que en el MatMul suelto
/// (los paneles no cruzan el límite entre proyecciones), así que el resultado es idéntico bit a bit.
pub(crate) struct ProyeccionesJuntas {
    pub bp: std::sync::Arc<rutinas::BEmpaquetada>,
    pub k: usize,
    pub dp: usize,
    pub partes: Vec<ParteProy>,
    /// Los nodos originales de cada proyección, por si la entrada no encaja (una secuencia por proyección).
    pub resp: Vec<crate::elemental::Secuencia>,
}

impl Operacion for ProyeccionesJuntas {
    fn inferir_formas(&self, _e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        Err(ejec("ProyeccionesJuntas: las formas se infirieron antes de fundir"))
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        if let Some(a) = e.first().copied().flatten()
            && e.len() == 1
            && a.dtype() == DType::F32
            && a.rango() >= 2
            && a.forma()[a.rango() - 1] == self.k
            && !a.es_vacio()
        {
            let (k, dp) = (self.k, self.dp);
            let m = a.len() / k;
            let mut outs = Vec::with_capacity(self.partes.len());
            for _ in &self.partes {
                outs.push(Tensor::sin_iniciar_f32(&[m * dp])?);
            }
            let filas: Vec<Vec<&[f32]>> = self.partes.iter().map(|p| p.filas.iter().map(|v| v.as_slice()).collect()).collect();
            let con_epi = self.partes.iter().any(|p| !p.pasos.is_empty());
            let epi = |_fila: usize, col0: usize, d: &mut [f32]| {
                let p = col0 / dp;
                aplicar_pasos(&self.partes[p].pasos, &filas[p], col0 - p * dp, d);
            };
            let r = {
                let mut refs: Vec<&mut [f32]> = outs.iter_mut().map(|t| t.f32s_mut()).collect();
                rutinas::sgemm_emp_partes(m, a.f32s(), &self.bp, &mut refs, hilos(), if con_epi { Some(&epi) } else { None })
            };
            if r.is_ok() {
                let mut forma = a.forma().to_vec();
                let r = forma.len();
                forma[r - 1] = dp;
                return outs.into_iter().map(|t| t.con_forma(&forma)).collect();
            }
        }
        let mut v = Vec::new();
        for s in &self.resp {
            v.extend(s.ejecutar(e)?);
        }
        Ok(v)
    }
}

/// Como `lote_offsets` con los pasos de C también (en elementos, no en matrices).
fn lote_offsets3(lote: &[usize], sa: &[usize], sb: &[usize], sc: &[usize]) -> Vec<(usize, usize, usize)> {
    let n: usize = lote.iter().product();
    let mut out = Vec::with_capacity(n);
    let r = lote.len();
    let mut idx = vec![0usize; r];
    let (mut oa, mut ob, mut oc) = (0usize, 0usize, 0usize);
    for _ in 0..n {
        out.push((oa, ob, oc));
        let mut d = r;
        while d > 0 {
            d -= 1;
            idx[d] += 1;
            oa += sa[d];
            ob += sb[d];
            oc += sc[d];
            if idx[d] < lote[d] {
                break;
            }
            oa -= sa[d] * lote[d];
            ob -= sb[d] * lote[d];
            oc -= sc[d] * lote[d];
            idx[d] = 0;
        }
    }
    out
}

impl Operacion for MatMulEpi {
    /// 2·M·N·K del producto (las vistas de A cambian cuál es su última dimensión); el epílogo no cuenta.
    fn flops_utiles(&self, e: &[Option<&Tensor>], salidas: &[Tensor]) -> Option<f64> {
        let a = e.first().copied().flatten()?;
        let fa = a.forma();
        let k = match &self.vistas.a {
            Some(p) if es_permutacion(p, fa.len()) => fa[*p.last()?],
            Some(_) => return None,
            None => *fa.last()?,
        };
        Some(2.0 * salidas.first()?.len() as f64 * k as f64)
    }

    fn inferir_formas(&self, _e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        Err(ejec("MatMulEpi: las formas se infirieron antes de fundir"))
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        if self.vistas.alguna() {
            if let Some(r) = self.ejecutar_vista(e) {
                return r;
            }
            return self.resp.ejecutar(e);
        }
        if let (Some(a), Some(b)) = (e.first().copied().flatten(), e.get(1).copied().flatten())
            && a.dtype() == DType::F32
            && b.dtype() == DType::F32
            && a.rango() >= 1
            && b.rango() >= 2
            && e.len() == 2 + self.n_filas
        {
            let n = b.forma()[b.rango() - 1];
            let filas: Option<Vec<&[f32]>> =
                (0..self.n_filas).map(|i| e[2 + i].filter(|t| t.dtype() == DType::F32 && t.rango() == 1 && t.len() == n).map(|t| t.f32s())).collect();
            if let Some(filas) = filas {
                let en_cadena = match &self.cadena {
                    Some(p) => match p.preparar(&[], &[], &[1]) {
                        Some(en) => Some(en),
                        None => return self.resp.ejecutar(e),
                    },
                    None => None,
                };
                let epi = self.epilogo(&filas, &en_cadena);
                return self.mm.ejecutar_con(&e[..2], Some(&epi));
            }
        }
        self.resp.ejecutar(e)
    }
}

/// Desplazamientos (en matrices) de A y B para cada elemento del lote, en orden C.
fn lote_offsets(lote: &[usize], sa: &[usize], sb: &[usize]) -> Vec<(usize, usize)> {
    let n: usize = lote.iter().product();
    let mut out = Vec::with_capacity(n);
    let r = lote.len();
    let mut idx = vec![0usize; r];
    let (mut oa, mut ob) = (0usize, 0usize);
    for _ in 0..n {
        out.push((oa, ob));
        let mut d = r;
        while d > 0 {
            d -= 1;
            idx[d] += 1;
            oa += sa[d];
            ob += sb[d];
            if idx[d] < lote[d] {
                break;
            }
            oa -= sa[d] * lote[d];
            ob -= sb[d] * lote[d];
            idx[d] = 0;
        }
    }
    out
}

fn strides_lote(origen: &[usize], destino: &[usize]) -> Vec<usize> {
    let st = nucleo::strides_contiguos(origen);
    let r = destino.len();
    (0..r)
        .map(|i| {
            if i + origen.len() < r {
                0
            } else {
                let j = i + origen.len() - r;
                if origen[j] == 1 { 0 } else { st[j] }
            }
        })
        .collect()
}

impl Operacion for MatMul {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        self.ejecutar_con(e, None)
    }
}

/// `TESELA_SIN_APLANAR_LOTE=1` apaga el aplanado del lote de A con B 2D (A/B).
fn sin_aplanar() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| entorno::var_os("SIN_APLANAR_LOTE").is_some_and(|v| v != "0"))
}

impl MatMul {
    /// Producto con un epílogo opcional que se aplica a cada tramo de C al calcularlo, mientras está en caché.
    fn ejecutar_con(&self, e: &[Option<&Tensor>], epi: Option<rutinas::Epilogo>) -> Resultado<Vec<Tensor>> {
        let (a, b) = (arg(e, 0, "MatMul")?, arg(e, 1, "MatMul")?);
        if a.dtype() != DType::F32 || b.dtype() != DType::F32 || a.rango() == 0 || b.rango() == 0 {
            return self.fb.ejecutar(e);
        }
        let (fa, fb) = (a.forma(), b.forma());
        let pa: Vec<usize> = if fa.len() == 1 { vec![1, fa[0]] } else { fa.to_vec() };
        let pb: Vec<usize> = if fb.len() == 1 { vec![fb[0], 1] } else { fb.to_vec() };
        let (m, k) = (pa[pa.len() - 2], pa[pa.len() - 1]);
        let (k2, n) = (pb[pb.len() - 2], pb[pb.len() - 1]);
        if k != k2 {
            return Err(ejec(format!("MatMul: {fa:?} x {fb:?} no encaja")));
        }
        let (la, lb) = (&pa[..pa.len() - 2], &pb[..pb.len() - 2]);
        let lote = forma_broadcast(la, lb)?;
        let (sa, sb) = (strides_lote(la, &lote), strides_lote(lb, &lote));
        let mut forma = lote.clone();
        if fa.len() > 1 {
            forma.push(m);
        }
        if fb.len() > 1 {
            forma.push(n);
        }
        // Antes de multiplicar n_lotes·m·n: con dimensiones de datos el producto puede desbordar.
        if nucleo::comprobar_forma(&forma)? == 0 {
            return Ok(vec![Tensor::ceros_f32(&forma)?]);
        }
        let n_lotes: usize = lote.iter().product();
        // con B 2D el lote de A es contiguo y cada producto usa la misma B: es un solo producto de n_lotes·m filas
        // (los desplazamientos i·m·k y i·m·n coinciden con aplanar; cada fila suma en el mismo orden).
        let (m, n_lotes_g) = if lb.is_empty() && n_lotes > 1 && !sin_aplanar() { (m.saturating_mul(n_lotes), 1) } else { (m, n_lotes) };
        let offs: Vec<(usize, usize, usize)> = if n_lotes_g == 1 {
            vec![(0, 0, 0)]
        } else {
            lote_offsets(&lote, &sa, &sb).into_iter().enumerate().map(|(i, (oa, ob))| (oa * m * k, ob * k * n, i * m * n)).collect()
        };
        let n_lotes = n_lotes_g;
        let mut out = Tensor::sin_iniciar_f32(&[n_lotes * m * n])?;
        let emp = if lb.is_empty() { self.empaquetada(b, k, n) } else { None };
        let mut gemm = |mm: usize, offs: &[(usize, usize, usize)]| {
            let _panel = if emp.is_none() { Some(contar_panel_gemm_b(mm, n, k, offs.len(), false)?) } else { None };
            match &emp {
                Some(bp) => {
                    let l2: Vec<(usize, usize)> = offs.iter().map(|&(oa, _, oc)| (oa, oc)).collect();
                    rutinas::sgemm_lote_emp_epi(mm, &l2, a.f32s(), bp, out.f32s_mut(), hilos(), epi)
                }
                None => rutinas::sgemm_lote_epi(mm, n, k, offs, a.f32s(), b.f32s(), out.f32s_mut(), hilos(), epi),
            }
            .map_err(|x| ejec(x.to_string()))
        };
        // con plazo, lo que pasa de 2^33 MAC va por piezas con un punto de control entre pieza y pieza
        if crate::plazo::partir(mac(n_lotes, m, n, k)) {
            for (mm, piezas) in crate::plazo::piezas_gemm(m, n, k, &offs) {
                nucleo::presupuesto::comprobar()?;
                gemm(mm, &piezas)?;
            }
        } else {
            gemm(m, &offs)?;
        }
        Ok(vec![out.con_forma(&forma)?])
    }
}

// -------------------------------------------------------------------------------------------------------------- Gemm

/// `Gemm` f32 con `alpha = 1`, sin `transA`: producto por los kernels del GEMM (pesos empaquetados desde la segunda vez)
/// y sesgo sumado después. La referencia acumula en f64 y es serial; esta ruta acumula en f32 como el MatMul.
struct GemmRapida {
    tb: bool,
    beta: f32,
    fb: Box<dyn Operacion>,
    cache: std::sync::Mutex<CacheB>,
}

impl Operacion for GemmRapida {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let (a, b) = (arg(e, 0, "Gemm")?, arg(e, 1, "Gemm")?);
        let sesgo = e.get(2).copied().flatten();
        if a.dtype() != DType::F32 || b.dtype() != DType::F32 || a.rango() != 2 || b.rango() != 2 {
            return self.fb.ejecutar(e);
        }
        let (m, k) = (a.forma()[0], a.forma()[1]);
        let (k2, n) = if self.tb { (b.forma()[1], b.forma()[0]) } else { (b.forma()[0], b.forma()[1]) };
        if k != k2 || m == 0 || n == 0 || k == 0 {
            return self.fb.ejecutar(e);
        }
        // C por forma, no por largo: un [n, 1] con m == n tiene n elementos pero se transmite por filas, no por columnas
        let fila = sesgo.is_some_and(|c| c.len() == n && c.rango() <= 2 && c.forma().last() == Some(&n));
        if let Some(c) = sesgo
            && (c.dtype() != DType::F32 || !(c.len() == 1 && c.rango() <= 2 || fila || c.forma() == [m, n]))
        {
            return self.fb.ejecutar(e);
        }
        let mut out = Tensor::ceros_f32(&[m, n])?;
        let bp = empaquetar_con_cache(&self.cache, b, k, n, self.tb, false);
        let tmp;
        let _bt;
        let bs: &[f32] = if bp.is_none() && self.tb {
            _bt = contar_bufer(k.saturating_mul(n).saturating_mul(4))?;
            let mut v = ceros_f32_falible(k * n)?;
            trasponer_2d(b.f32s(), k, &mut v, n, k, n);
            tmp = v;
            &tmp
        } else {
            b.f32s()
        };
        let mut gemm = |mm: usize, (oa, _, oc): (usize, usize, usize)| {
            let _panel = if bp.is_none() { Some(contar_panel_gemm_b(mm, n, k, 1, false)?) } else { None };
            match &bp {
                Some(bp) => rutinas::sgemm_lote_emp(mm, &[(oa, oc)], a.f32s(), bp, out.f32s_mut(), hilos()),
                None => rutinas::sgemm_lote(mm, n, k, &[(oa, 0, oc)], a.f32s(), bs, out.f32s_mut(), hilos()),
            }
            .map_err(|x| ejec(x.to_string()))
        };
        // con plazo, por tramos de filas con un punto de control entre tramo y tramo
        if crate::plazo::partir(mac(1, m, n, k)) {
            for (mm, piezas) in crate::plazo::piezas_gemm(m, n, k, &[(0, 0, 0)]) {
                nucleo::presupuesto::comprobar()?;
                gemm(mm, piezas[0])?;
            }
        } else {
            gemm(m, (0, 0, 0))?;
        }
        if let Some(c) = sesgo {
            let (cs, beta) = (c.f32s(), self.beta);
            let o = out.f32s_mut();
            if c.len() == 1 {
                o.iter_mut().for_each(|v| *v += beta * cs[0]);
            } else if fila {
                for fila in o.chunks_mut(n) {
                    fila.iter_mut().zip(cs).for_each(|(v, &s)| *v += beta * s);
                }
            } else {
                o.iter_mut().zip(cs).for_each(|(v, &s)| *v += beta * s);
            }
        }
        Ok(vec![out])
    }
}

// ------------------------------------------------------------------------------------------------------- Transpose

struct Transpose {
    perm: Option<Vec<i64>>,
    fb: Box<dyn Operacion>,
}

/// Fusiona ejes de salida consecutivos que también lo son en la entrada y quita los de tamaño 1.
/// Devuelve (dims de salida, strides de entrada por eje de salida).
fn compactar(dims: &[usize], strides: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut d: Vec<usize> = Vec::new();
    let mut s: Vec<usize> = Vec::new();
    for (&di, &si) in dims.iter().zip(strides) {
        if di == 1 {
            continue;
        }
        if let (Some(dl), Some(sl)) = (d.last_mut(), s.last_mut())
            && *sl == si * di
        {
            *dl *= di;
            *sl = si;
            continue;
        }
        d.push(di);
        s.push(si);
    }
    (d, s)
}

const BLOQUE: usize = 16;

/// `dst[i * ld_dst + j] = src[i + j * ld_src]` para `i < filas`, `j < cols`, en mosaicos para no pasear por la caché.
fn trasponer_2d(src: &[f32], ld_src: usize, dst: &mut [f32], ld_dst: usize, filas: usize, cols: usize) {
    if cols == 2 && ld_dst == 2 {
        // intercalar dos planos (NCHW de 2 canales -> NHWC): tandas de 16 que el compilador vuelve unpck
        let (a, b) = (&src[..], &src[ld_src..]);
        let tandas = filas / 16;
        for t in 0..tandas {
            let (xa, xb) = (&a[t * 16..t * 16 + 16], &b[t * 16..t * 16 + 16]);
            let d = &mut dst[t * 32..t * 32 + 32];
            for k in 0..16 {
                d[2 * k] = xa[k];
                d[2 * k + 1] = xb[k];
            }
        }
        for i in tandas * 16..filas {
            dst[2 * i] = a[i];
            dst[2 * i + 1] = b[i];
        }
        return;
    }
    let mut i0 = 0;
    while i0 < filas {
        let i1 = (i0 + BLOQUE).min(filas);
        let mut j0 = 0;
        while j0 < cols {
            let j1 = (j0 + BLOQUE).min(cols);
            for i in i0..i1 {
                let fila = &mut dst[i * ld_dst + j0..i * ld_dst + j1];
                for (jj, d) in fila.iter_mut().enumerate() {
                    *d = src[i + (j0 + jj) * ld_src];
                }
            }
            j0 = j1;
        }
        i0 = i1;
    }
}

/// Permuta un tensor f32 contiguo: `dims` (de salida) y `st` (stride de entrada de cada eje de salida) ya compactados.
fn permutar(x: &[f32], dims: &[usize], st: &[usize], out: &mut [f32]) {
    let r = dims.len();
    if r == 0 {
        out.copy_from_slice(x);
        return;
    }
    let ost = nucleo::strides_contiguos(dims);
    let ultimo = r - 1;
    // Eje de salida cuyo stride de entrada es 1 (el más rápido de la entrada).
    if st[ultimo] == 1 {
        // El eje rápido coincide: se copian filas contiguas.
        let largo = dims[ultimo];
        recorrer(dims, ultimo, st, &ost, |so, dof| out[dof..dof + largo].copy_from_slice(&x[so..so + largo]));
        return;
    }
    let q = st.iter().position(|&s| s == 1).unwrap_or(0);
    let (filas, cols, ld_src, ld_dst) = (dims[q], dims[ultimo], st[ultimo], ost[q]);
    // Recorre los demás ejes; en cada uno traspone una losa filas x cols.
    let mut sin_par = dims.to_vec();
    sin_par[q] = 1;
    sin_par[ultimo] = 1;
    recorrer(&sin_par, r, st, &ost, |so, dof| trasponer_2d(&x[so..], ld_src, &mut out[dof..], ld_dst, filas, cols));
}

/// Odómetro sobre los primeros `hasta` ejes de `dims` (el resto no se recorre; los ejes de tamaño 1 no avanzan),
/// llamando a `f(offset_entrada, offset_salida)`.
fn recorrer(dims: &[usize], hasta: usize, st: &[usize], ost: &[usize], mut f: impl FnMut(usize, usize)) {
    let total: usize = dims[..hasta].iter().product();
    let mut idx = vec![0usize; hasta];
    let (mut so, mut dof) = (0usize, 0usize);
    for _ in 0..total {
        f(so, dof);
        let mut d = hasta;
        while d > 0 {
            d -= 1;
            idx[d] += 1;
            so += st[d];
            dof += ost[d];
            if idx[d] < dims[d] {
                break;
            }
            so -= st[d] * dims[d];
            dof -= ost[d] * dims[d];
            idx[d] = 0;
        }
    }
}

/// Transpose f32 ya validado (`p` es una permutación de los ejes); `hilos` > 1 reparte la escritura.
fn transponer_f32(x: &Tensor, p: &[usize], hilos: usize) -> Resultado<Tensor> {
    let forma: Vec<usize> = p.iter().map(|&a| x.forma()[a]).collect();
    let st = nucleo::strides_contiguos(x.forma());
    let strides: Vec<usize> = p.iter().map(|&a| st[a]).collect();
    let (d, s) = compactar(&forma, &strides);
    let mut out = Tensor::sin_iniciar_f32(&forma)?;
    let (xs, ys) = (x.f32s(), out.f32s_mut());
    // Memoria pura: se reparte por trozos del eje de salida más externo cuando hay trabajo para varios hilos.
    if hilos > 1 && !d.is_empty() && ys.len() >= 1 << 17 && d[0] >= 2 * hilos {
        let ost = nucleo::strides_contiguos(&d);
        let porcion = d[0].div_ceil(hilos * 4).max(1);
        let tareas: Vec<(usize, &mut [f32])> = ys.chunks_mut(porcion * ost[0]).enumerate().map(|(k, c)| (k * porcion, c)).collect();
        let cola = std::sync::Mutex::new(tareas);
        rutinas::pool::en_paralelo(hilos, &|| {
            while let Some((i0, trozo)) = cola.lock().ok().and_then(|mut c| c.pop()) {
                let mut dk = d.clone();
                dk[0] = trozo.len() / ost[0];
                permutar(&xs[i0 * s[0]..], &dk, &s, trozo);
            }
        });
    } else if hilos > 1 && d.len() >= 2 && ys.len() >= 1 << 17 && d[1] >= 2 && entorno::var_os("SIN_TRANSPOSE_2D").is_none() {
        // Pocos bloques en el eje externo (p. ej. 6 cabezas de atención): se reparte también el segundo eje.
        let ost = nucleo::strides_contiguos(&d);
        let por0 = (hilos * 4).div_ceil(d[0]).max(1);
        let porcion1 = d[1].div_ceil(por0).max(1);
        let mut tareas: Vec<(usize, usize, &mut [f32])> = Vec::new();
        for (i0, bloque) in ys.chunks_mut(ost[0]).enumerate() {
            for (k, c) in bloque.chunks_mut(porcion1 * ost[1]).enumerate() {
                tareas.push((i0, k * porcion1, c));
            }
        }
        let cola = std::sync::Mutex::new(tareas);
        rutinas::pool::en_paralelo(hilos, &|| {
            while let Some((i0, j0, trozo)) = cola.lock().ok().and_then(|mut c| c.pop()) {
                let mut dk = d.clone();
                dk[0] = 1;
                dk[1] = trozo.len() / ost[1];
                permutar(&xs[i0 * s[0] + j0 * s[1]..], &dk, &s, trozo);
            }
        });
    } else {
        permutar(xs, &d, &s, ys);
    }
    Ok(out)
}

impl Operacion for Transpose {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = arg(e, 0, "Transpose")?;
        if x.dtype() != DType::F32 || x.len() == 0 {
            return self.fb.ejecutar(e);
        }
        let rango = x.rango();
        let p: Vec<usize> = match &self.perm {
            None => (0..rango).rev().collect(),
            Some(p) => {
                let mut v = Vec::with_capacity(rango);
                for &a in p {
                    let a = if a < 0 { a + rango as i64 } else { a };
                    if a < 0 || a as usize >= rango {
                        return self.fb.ejecutar(e);
                    }
                    v.push(a as usize);
                }
                v
            }
        };
        let mut vistos = vec![false; rango];
        if p.len() != rango || p.iter().any(|&a| std::mem::replace(&mut vistos[a], true)) {
            return self.fb.ejecutar(e);
        }
        Ok(vec![transponer_f32(x, &p, hilos())?])
    }
}

// ------------------------------------------------------------------------------------------ Aritmética binaria

#[derive(Clone, Copy, Debug)]
pub(crate) enum Aritm {
    Suma,
    Resta,
    Producto,
    Division,
}

struct Binaria {
    f: Aritm,
    fb: Box<dyn Operacion>,
}

#[inline(always)]
fn aplicar(f: Aritm, a: f32, b: f32) -> f32 {
    match f {
        Aritm::Suma => a + b,
        Aritm::Resta => a - b,
        Aritm::Producto => a * b,
        Aritm::Division => a / b,
    }
}

fn fila(f: Aritm, a: &[f32], sa: usize, b: &[f32], sb: usize, o: &mut [f32]) {
    match (sa, sb) {
        (1, 1) => match f {
            Aritm::Suma => o.iter_mut().zip(a).zip(b).for_each(|((o, a), b)| *o = a + b),
            Aritm::Resta => o.iter_mut().zip(a).zip(b).for_each(|((o, a), b)| *o = a - b),
            Aritm::Producto => o.iter_mut().zip(a).zip(b).for_each(|((o, a), b)| *o = a * b),
            Aritm::Division => o.iter_mut().zip(a).zip(b).for_each(|((o, a), b)| *o = a / b),
        },
        (1, _) => {
            let v = b[0];
            match f {
                Aritm::Suma => o.iter_mut().zip(a).for_each(|(o, a)| *o = a + v),
                Aritm::Resta => o.iter_mut().zip(a).for_each(|(o, a)| *o = a - v),
                Aritm::Producto => o.iter_mut().zip(a).for_each(|(o, a)| *o = a * v),
                Aritm::Division => o.iter_mut().zip(a).for_each(|(o, a)| *o = a / v),
            }
        }
        (_, 1) => {
            let v = a[0];
            match f {
                Aritm::Suma => o.iter_mut().zip(b).for_each(|(o, b)| *o = v + b),
                Aritm::Resta => o.iter_mut().zip(b).for_each(|(o, b)| *o = v - b),
                Aritm::Producto => o.iter_mut().zip(b).for_each(|(o, b)| *o = v * b),
                Aritm::Division => o.iter_mut().zip(b).for_each(|(o, b)| *o = v / b),
            }
        }
        _ => o.fill(aplicar(f, a[0], b[0])),
    }
}

impl Operacion for Binaria {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let (a, b) = (arg(e, 0, "Add")?, arg(e, 1, "Add")?);
        if a.dtype() != DType::F32 || b.dtype() != DType::F32 {
            return self.fb.ejecutar(e);
        }
        let forma = forma_broadcast(a.forma(), b.forma())?;
        let (da, db) = (a.f32s(), b.f32s());
        let mut out = Tensor::sin_iniciar_f32(&forma)?;
        let o = out.f32s_mut();
        if o.is_empty() {
            return Ok(vec![out]);
        }
        if a.forma() == b.forma() {
            let t = trozo_elementos(o.len());
            let f = self.f;
            let trabajos: Vec<((&[f32], &[f32]), &mut [f32])> = da.chunks(t).zip(db.chunks(t)).zip(o.chunks_mut(t)).collect();
            repartir(trabajos, |((x, y), z)| fila(f, x, 1, y, 1, z));
            return Ok(vec![out]);
        }
        let (sa, sb) = (strides_lote(a.forma(), &forma), strides_lote(b.forma(), &forma));
        // Compacta ejes que avanzan juntos en A, B y la salida.
        let (mut d, mut ta, mut tb): (Vec<usize>, Vec<usize>, Vec<usize>) = (vec![], vec![], vec![]);
        for i in 0..forma.len() {
            if forma[i] == 1 {
                continue;
            }
            if let (Some(dl), Some(la), Some(lb)) = (d.last_mut(), ta.last_mut(), tb.last_mut())
                && *la == sa[i] * forma[i]
                && *lb == sb[i] * forma[i]
            {
                *dl *= forma[i];
                *la = sa[i];
                *lb = sb[i];
                continue;
            }
            d.push(forma[i]);
            ta.push(sa[i]);
            tb.push(sb[i]);
        }
        if d.is_empty() {
            o[0] = aplicar(self.f, da[0], db[0]);
            return Ok(vec![out]);
        }
        let r = d.len();
        let largo = d[r - 1];
        let (ia, ib) = (ta[r - 1], tb[r - 1]);
        // las filas se reparten en hilos (antes, un solo hilo recorría toda la salida).
        let f = self.f;
        let por_trozo = (trozo_elementos(o.len()) / largo.max(1)).max(1);
        let trabajos: Vec<(usize, &mut [f32])> = o.chunks_mut(por_trozo * largo).enumerate().map(|(i, c)| (i * por_trozo, c)).collect();
        let (d, ta, tb) = (&d, &ta, &tb);
        repartir(trabajos, |(fila0, c)| {
            let mut idx = vec![0usize; r - 1];
            let (mut ofa, mut ofb) = (0usize, 0usize);
            let mut resto = fila0;
            for dd in (0..r - 1).rev() {
                idx[dd] = resto % d[dd];
                resto /= d[dd];
                ofa += idx[dd] * ta[dd];
                ofb += idx[dd] * tb[dd];
            }
            for salida in c.chunks_exact_mut(largo) {
                let (sl_a, sl_b) = (&da[ofa..], &db[ofb..]);
                let (a_s, b_s) = (if ia == 0 { &sl_a[..1] } else { &sl_a[..largo] }, if ib == 0 { &sl_b[..1] } else { &sl_b[..largo] });
                fila(f, a_s, ia, b_s, ib, salida);
                let mut dd = r - 1;
                while dd > 0 {
                    dd -= 1;
                    idx[dd] += 1;
                    ofa += ta[dd];
                    ofb += tb[dd];
                    if idx[dd] < d[dd] {
                        break;
                    }
                    ofa -= ta[dd] * d[dd];
                    ofb -= tb[dd] * d[dd];
                    idx[dd] = 0;
                }
            }
        });
        Ok(vec![out])
    }
}

// ------------------------------------------------------------------------------------------------------------ Resize

struct Resize {
    a: ir::AtribResize,
    v10: bool,
    fb: Box<dyn Operacion>,
}

fn coordenada(modo: ir::CoordResize, x_salida: f32, escala: f32, largo_ent: usize, largo_sal: usize) -> f32 {
    use ir::CoordResize::*;
    match modo {
        HalfPixel => (x_salida + 0.5) / escala - 0.5,
        PytorchHalfPixel => {
            if largo_sal > 1 { (x_salida + 0.5) / escala - 0.5 } else { 0.0 }
        }
        AlignCorners => {
            if largo_sal == 1 { 0.0 } else { x_salida * (largo_ent as f32 - 1.0) / (largo_sal as f32 - 1.0) }
        }
        Asymmetric => x_salida / escala,
    }
}

fn indice_cercano(modo: ir::ModoNearest, x: f32, largo: usize) -> usize {
    use ir::ModoNearest::*;
    let r = match modo {
        Floor => x.floor(),
        Ceil => x.ceil(),
        RoundPreferFloor => {
            if x == x.floor() + 0.5 { x.floor() } else { x.round() }
        }
        RoundPreferCeil => {
            if x == x.floor() + 0.5 { x.ceil() } else { x.round() }
        }
    };
    (r.max(0.0) as usize).min(largo - 1)
}

/// Un punto del eje de salida: posiciones de entrada (a, b), peso de b y si cae en la zona de extrapolación.
#[derive(Clone, Copy)]
struct Punto {
    a: usize,
    b: usize,
    dt: f32,
    fuera: bool,
}

impl Operacion for Resize {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = arg(e, 0, "Resize")?;
        // Tensor NCHWc16 [n, C/16, H, W, 16]: el remuestreo es por píxel-vector de 16 canales (sin conversión de diseño).
        let c16 = x.rango() == 5 && x.layout() == Layout::Nchwc16;
        if (x.rango() != 4 && !c16) || x.dtype() != DType::F32 || x.len() == 0 {
            return self.fb.ejecutar(e);
        }
        let fallo_c16 = |m: &str| -> Resultado<Vec<Tensor>> { Err(ejec(format!("Resize en NCHWc16: {m}"))) };
        let (scales, sizes) = if self.v10 { (e.get(1).copied().flatten(), None) } else { (e.get(2).copied().flatten(), e.get(3).copied().flatten()) };
        let f4: Vec<usize> = if c16 { vec![x.forma()[0], x.forma()[1] * 16, x.forma()[2], x.forma()[3]] } else { x.forma().to_vec() };
        let f = &f4[..];
        let (salida, escalas): (Vec<usize>, Vec<f32>) = if let Some(sz) = sizes.filter(|s| !s.es_vacio()) {
            let Ok(v) = sz.exigir_i64() else { return self.fb.ejecutar(e) };
            if v.len() != 4 || v.iter().any(|&d| d <= 0) {
                return self.fb.ejecutar(e);
            }
            let mut sal: Vec<usize> = v.iter().map(|&d| d as usize).collect();
            if c16 && sal[1] > f[1] - 16 && sal[1] <= f[1] {
                sal[1] = f[1];
            }
            let esc = sal.iter().zip(f).map(|(&o, &i)| o as f32 / i as f32).collect();
            (sal, esc)
        } else if let Some(sc) = scales.filter(|s| !s.es_vacio()) {
            let Ok(v) = sc.exigir_f32() else { return self.fb.ejecutar(e) };
            if v.len() != 4 || v.iter().any(|&s| !(s > 0.0)) {
                return self.fb.ejecutar(e);
            }
            let sal = f.iter().zip(v).map(|(&i, &s)| (i as f32 * s).floor() as usize).collect();
            (sal, v.to_vec())
        } else {
            return self.fb.ejecutar(e);
        };
        if salida.contains(&0) || escalas[0] != 1.0 || escalas[1] != 1.0 || salida[0] != f[0] || salida[1] != f[1] {
            return if c16 { fallo_c16("configuración no soportada") } else { self.fb.ejecutar(e) };
        }
        // `sizes`/`scales` son datos: la forma pedida se comprueba antes de reservar las tablas y la salida.
        nucleo::comprobar_forma(&salida)?;
        let (h, w, oh, ow) = (f[2], f[3], salida[2], salida[3]);
        let lineal = matches!(self.a.modo, ir::ModoResize::Linear);
        if !lineal && !matches!(self.a.modo, ir::ModoResize::Nearest) {
            return if c16 { fallo_c16("modo no soportado") } else { self.fb.ejecutar(e) };
        }
        let align = self.a.coord == ir::CoordResize::AlignCorners;
        let tabla = |n_sal: usize, n_ent: usize, esc: f32| -> Vec<Punto> {
            (0..n_sal)
                .map(|i| {
                    let c = coordenada(self.a.coord, i as f32, esc, n_ent, n_sal);
                    if lineal {
                        let fuera = !align && (c < 0.0 || c > n_ent as f32 - 1.0) && self.a.excluir_fuera;
                        let cc = c.clamp(0.0, n_ent as f32 - 1.0);
                        let a = cc.floor() as usize;
                        Punto { a, b: (a + 1).min(n_ent - 1), dt: cc - a as f32, fuera }
                    } else {
                        let a = indice_cercano(self.a.nearest, c, n_ent);
                        Punto { a, b: a, dt: 0.0, fuera: false }
                    }
                })
                .collect()
        };
        let (ty, tx) = (tabla(oh, h, escalas[2]), tabla(ow, w, escalas[3]));
        let xs = x.f32s();
        let v = if c16 { 16 } else { 1 };
        let planos = if c16 { f[0] * f[1] / 16 } else { f[0] * f[1] };
        let forma_sal: Vec<usize> = if c16 { vec![f[0], f[1] / 16, oh, ow, 16] } else { salida.clone() };
        let mut out = Tensor::sin_iniciar_f32(&forma_sal)?;
        if c16 {
            out = out.con_layout(Layout::Nchwc16);
        }
        let extra = self.a.extrapolacion;
        let filas_banda = 16usize;
        let h_uso = if planos * oh * ow * v >= (1 << 18) { hilos() } else { 1 };
        let cola: Vec<(usize, usize, &mut [f32])> = out
            .f32s_mut()
            .chunks_mut(oh * ow * v)
            .enumerate()
            .flat_map(|(pl, plano)| plano.chunks_mut(filas_banda * ow * v).enumerate().map(move |(bd, b)| (pl, bd, b)))
            .collect();
        let tareas = cola.len();
        let cola = std::sync::Mutex::new(cola);
        let obra = || {
            loop {
                let Some((pl, bd, banda)) = cola.lock().ok().and_then(|mut c| c.pop()) else { break };
                let ent = &xs[pl * h * w * v..][..h * w * v];
                for (ri, fila) in banda.chunks_mut(ow * v).enumerate() {
                    let py = ty[bd * filas_banda + ri];
                    if c16 {
                        if !lineal {
                            let src = &ent[py.a * w * 16..][..w * 16];
                            for (d, px) in fila.chunks_exact_mut(16).zip(&tx) {
                                d.copy_from_slice(&src[px.a * 16..][..16]);
                            }
                        } else if py.fuera {
                            fila.fill(extra);
                        } else {
                            let (r0, r1) = (&ent[py.a * w * 16..][..w * 16], &ent[py.b * w * 16..][..w * 16]);
                            let dy = py.dt;
                            for (d, px) in fila.chunks_exact_mut(16).zip(&tx) {
                                if px.fuera {
                                    d.fill(extra);
                                    continue;
                                }
                                let dx = px.dt;
                                let (a, b) = (px.a * 16, px.b * 16);
                                for c in 0..16 {
                                    let top = r0[a + c] + dx * (r0[b + c] - r0[a + c]);
                                    let bot = r1[a + c] + dx * (r1[b + c] - r1[a + c]);
                                    d[c] = top + dy * (bot - top);
                                }
                            }
                        }
                        continue;
                    }
                    if !lineal {
                        let src = &ent[py.a * w..][..w];
                        for (d, px) in fila.iter_mut().zip(&tx) {
                            *d = src[px.a];
                        }
                    } else if py.fuera {
                        fila.fill(extra);
                    } else {
                        let (r0, r1) = (&ent[py.a * w..][..w], &ent[py.b * w..][..w]);
                        let dy = py.dt;
                        for (d, px) in fila.iter_mut().zip(&tx) {
                            if px.fuera {
                                *d = extra;
                                continue;
                            }
                            let dx = px.dt;
                            let top = r0[px.a] + dx * (r0[px.b] - r0[px.a]);
                            let bot = r1[px.a] + dx * (r1[px.b] - r1[px.a]);
                            *d = top + dy * (bot - top);
                        }
                    }
                }
            }
        };
        let nh = h_uso.min(tareas);
        if nh <= 1 {
            obra();
        } else {
            rutinas::pool::en_paralelo(nh, &obra);
        }
        Ok(vec![out])
    }
}

// --------------------------------------------------------------------------------------------- Elementales

struct Elemental {
    /// `None` = Relu.
    u: Option<Unaria>,
    fb: Box<dyn Operacion>,
}

impl Operacion for Elemental {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = arg(e, 0, "elemental")?;
        if x.dtype() != DType::F32 {
            return self.fb.ejecutar(e);
        }
        let mut out = Tensor::sin_iniciar_f32(x.forma())?;
        match self.u {
            Some(u) => unaria_f32(u, x.f32s(), out.f32s_mut()),
            None => out.f32s_mut().iter_mut().zip(x.f32s()).for_each(|(o, &v)| *o = if v > 0.0 { v } else { 0.0 }),
        }
        Ok(vec![out])
    }
}

/// Raíz cuadrada f32 (correctamente redondeada, igual que `f32::sqrt` de la referencia) repartida en hilos.
struct RaizRapida {
    fb: Box<dyn Operacion>,
}

impl Operacion for RaizRapida {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = arg(e, 0, "Sqrt")?;
        if x.dtype() != DType::F32 {
            return self.fb.ejecutar(e);
        }
        let mut out = Tensor::sin_iniciar_f32(x.forma())?;
        let t = trozo_elementos(x.len());
        let trabajos: Vec<(&[f32], &mut [f32])> = x.f32s().chunks(t).zip(out.f32s_mut().chunks_mut(t)).collect();
        repartir(trabajos, |(xs, os)| os.iter_mut().zip(xs).for_each(|(o, &v)| *o = v.sqrt()));
        Ok(vec![out])
    }
}

/// PRelu con la pendiente por canal (`[C,1,1]`, `[1,C,1,1]`) o escalar sobre una entrada NCHW; lo demás, a la referencia.
struct PReluRapida {
    fb: Box<dyn Operacion>,
}

impl Operacion for PReluRapida {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let (x, s) = (arg(e, 0, "PRelu")?, arg(e, 1, "PRelu")?);
        let f = x.forma();
        let sf = s.forma();
        let por_canal = f.len() == 4
            && s.dtype() == DType::F32
            && x.dtype() == DType::F32
            && (s.len() == 1 && sf.len() <= 4 || sf == [f[1], 1, 1] || sf == [1, f[1], 1, 1]);
        if !por_canal || x.len() == 0 {
            return self.fb.ejecutar(e);
        }
        let (c, plano) = (f[1], f[2] * f[3]);
        let ss = s.f32s();
        let escalar = ss.len() == 1;
        let mut out = Tensor::sin_iniciar_f32(f)?;
        // Un trabajo por (n, canal) agrupado en trozos de planos enteros.
        let por_trozo = trozo_elementos(x.len()).div_ceil(plano.max(1)).max(1);
        let trabajos: Vec<(usize, &[f32], &mut [f32])> = x
            .f32s()
            .chunks(por_trozo * plano)
            .zip(out.f32s_mut().chunks_mut(por_trozo * plano))
            .enumerate()
            .map(|(i, (a, b))| (i * por_trozo, a, b))
            .collect();
        repartir(trabajos, |(p0, xs, os)| {
            for (k, (px, po)) in xs.chunks(plano).zip(os.chunks_mut(plano)).enumerate() {
                let a = if escalar { ss[0] } else { ss[(p0 + k) % c] };
                for (o, &v) in po.iter_mut().zip(px) {
                    *o = if v < 0.0 { a * v } else { v };
                }
            }
        });
        Ok(vec![out])
    }
}

// ------------------------------------------------------------------------------------------- Concat y Slice

struct Concat {
    eje: i64,
    fb: Box<dyn Operacion>,
}

/// Elementos de salida desde los que un Concat se copia en varios hilos (512 KB).
const UMBRAL_COPIA_PARALELA: usize = 1 << 17;

/// Copia pares (origen, destino) en `hilos` hilos si el total pasa de `UMBRAL_COPIA` elementos.
fn copiar_trozos(mut pares: Vec<(&[f32], &mut [f32])>) {
    const UMBRAL_COPIA: usize = UMBRAL_COPIA_PARALELA;
    const TROZO: usize = 1 << 16;
    let total: usize = pares.iter().map(|(s, _)| s.len()).sum();
    if total < UMBRAL_COPIA || hilos() <= 1 {
        for (s, d) in pares {
            d.copy_from_slice(s);
        }
        return;
    }
    let mut trozos: Vec<(&[f32], &mut [f32])> = Vec::new();
    for (s, d) in pares.drain(..) {
        for (cs, cd) in s.chunks(TROZO).zip(d.chunks_mut(TROZO)) {
            trozos.push((cs, cd));
        }
    }
    let n = trozos.len();
    let cola = std::sync::Mutex::new(trozos);
    let obra = || {
        while let Some((s, d)) = cola.lock().ok().and_then(|mut c| c.pop()) {
            d.copy_from_slice(s);
        }
    };
    rutinas::pool::en_paralelo(hilos().min(n), &obra);
}

impl Operacion for Concat {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let mut ts: Vec<&Tensor> = Vec::with_capacity(e.len());
        for i in 0..e.len() {
            ts.push(arg(e, i, "Concat")?);
        }
        let Some(primero) = ts.first() else { return self.fb.ejecutar(e) };
        let rango = primero.rango();
        let eje = if self.eje < 0 { self.eje + rango as i64 } else { self.eje };
        if rango == 0 || eje < 0 || eje as usize >= rango || ts.iter().any(|t| t.dtype() != DType::F32 || t.rango() != rango) {
            return self.fb.ejecutar(e);
        }
        let eje = eje as usize;
        let base = primero.forma();
        if ts.iter().any(|t| t.forma().iter().enumerate().any(|(d, &n)| d != eje && n != base[d])) {
            return self.fb.ejecutar(e);
        }
        let mut forma = base.to_vec();
        forma[eje] = ts.iter().map(|t| t.forma()[eje]).sum();
        let (fuera, dentro): (usize, usize) = (base[..eje].iter().product(), base[eje + 1..].iter().product());
        let mut out = Tensor::sin_iniciar_f32(&forma)?;
        if primero.layout() == Layout::Nchwc16 && ts.iter().all(|t| t.layout() == Layout::Nchwc16) {
            out = out.con_layout(Layout::Nchwc16);
        }
        let total_inner = forma[eje] * dentro;
        if out.len() == 0 {
            return Ok(vec![out]);
        }
        if out.len() < UMBRAL_COPIA_PARALELA || hilos() <= 1 {
            // Pocas copias de trozos cortos: directo, sin armar la lista de pares.
            let mut resto: &mut [f32] = out.f32s_mut();
            for o in 0..fuera {
                let (fila, sig) = resto.split_at_mut(total_inner);
                resto = sig;
                let mut cola: &mut [f32] = fila;
                for t in &ts {
                    let largo = t.forma()[eje] * dentro;
                    let (mio, sig2) = cola.split_at_mut(largo);
                    cola = sig2;
                    mio.copy_from_slice(&t.f32s()[o * largo..][..largo]);
                }
            }
        } else {
            let mut pares: Vec<(&[f32], &mut [f32])> = Vec::new();
            let mut resto: &mut [f32] = out.f32s_mut();
            for o in 0..fuera {
                let (fila, sig) = resto.split_at_mut(total_inner);
                resto = sig;
                let mut cola: &mut [f32] = fila;
                for t in &ts {
                    let largo = t.forma()[eje] * dentro;
                    let (mio, sig2) = cola.split_at_mut(largo);
                    cola = sig2;
                    pares.push((&t.f32s()[o * largo..][..largo], mio));
                }
            }
            copiar_trozos(pares);
        }
        Ok(vec![out])
    }
}

struct Slice {
    fb: Box<dyn Operacion>,
}

impl Operacion for Slice {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    /// Forma de entradas (opset 10+), con pasos y en hilos; lo demás va a la referencia.
    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = arg(e, 0, "Slice")?;
        if !matches!(x.dtype(), DType::F32 | DType::I64) || x.len() == 0 || e.len() < 3 {
            return self.fb.ejecutar(e);
        }
        let ent = |i: usize| -> Option<Option<Vec<i64>>> {
            match e.get(i).copied().flatten() {
                None => Some(None),
                Some(t) => t.exigir_i64().ok().map(|v| Some(v.to_vec())),
            }
        };
        let (Some(Some(ini)), Some(Some(fin)), Some(ejes), Some(pasos)) = (ent(1), ent(2), ent(3), ent(4)) else { return self.fb.ejecutar(e) };
        let f = x.forma();
        let rango = f.len();
        let ejes: Vec<i64> = ejes.unwrap_or_else(|| (0..ini.len() as i64).collect());
        if ini.len() != fin.len() || ejes.len() != ini.len() || pasos.as_ref().is_some_and(|p| p.len() != ini.len() || p.iter().any(|&s| s < 1)) {
            return self.fb.ejecutar(e);
        }
        let mut desde = vec![0usize; rango];
        let mut largo = f.to_vec();
        let mut paso = vec![1usize; rango];
        let mut vistos = vec![false; rango];
        for k in 0..ini.len() {
            let a = if ejes[k] < 0 { ejes[k] + rango as i64 } else { ejes[k] };
            if a < 0 || a as usize >= rango || std::mem::replace(&mut vistos[a as usize], true) {
                return self.fb.ejecutar(e);
            }
            let a = a as usize;
            let d = f[a] as i64;
            let norm = |v: i64| (if v < 0 { v.saturating_add(d) } else { v }).clamp(0, d);
            let (s, t) = (norm(ini[k]), norm(fin[k]));
            let p = pasos.as_ref().map_or(1, |p| p[k]);
            desde[a] = s as usize;
            paso[a] = p as usize;
            largo[a] = ((t - s).max(0) as usize).div_ceil(p as usize);
            if largo[a] <= 1 {
                // Con un solo elemento el paso no importa, y uno de 2^63 desbordaría `st[a] * paso[a]`.
                paso[a] = 1;
            }
        }
        let st = nucleo::strides_contiguos(f);
        let (desde, largo, paso) = (&desde, &largo, &paso);
        let hecho = match x.dtype() {
            DType::F32 => {
                let mut out = Tensor::sin_iniciar_f32(largo)?;
                if out.len() == 0 {
                    return Ok(vec![out]);
                }
                if !cortar(x.f32s(), out.f32s_mut(), f, &st, desde, largo, paso) {
                    return self.fb.ejecutar(e);
                }
                out
            }
            _ => {
                let mut out = Tensor::sin_iniciar_i64(largo)?;
                if out.len() == 0 {
                    return Ok(vec![out]);
                }
                if !cortar(x.i64s(), out.i64s_mut(), f, &st, desde, largo, paso) {
                    return self.fb.ejecutar(e);
                }
                out
            }
        };
        Ok(vec![hecho])
    }
}

/// Copia el corte (`desde`, `largo`, `paso` por eje) de `xs` (forma `f`, strides `st`) a `o`; `false` si no pudo reservar y
/// hay que pasar a la referencia. Sirve para f32 e i64 (solo se copian elementos).
fn cortar<T: Copy + Send + Sync>(xs: &[T], o: &mut [T], f: &[usize], st: &[usize], desde: &[usize], largo: &[usize], paso: &[usize]) -> bool {
    let rango = f.len();
    let est: Vec<usize> = (0..rango).map(|a| st[a] * paso[a]).collect();
    // Última dimensión recortada o con paso: desde ahí hacia dentro todo es contiguo. Con paso 1 la corrida de ese eje es
    // contigua; con paso > 1 cada posición del eje es una unidad y el eje entra en el recorrido externo.
    let corte = (0..rango).rev().find(|&a| largo[a] != f[a] || paso[a] != 1).unwrap_or(0);
    let inner: usize = f[corte + 1..].iter().product();
    // Paso > 1 en el último eje (Focus de YOLO): la unidad es la fila entera, leída con salto, no un elemento por vuelta.
    let salto = if paso[corte] > 1 && corte + 1 == rango { paso[corte] } else { 1 };
    let (n_ext, unidad) = if paso[corte] == 1 {
        (corte, largo[corte] * inner)
    } else if salto > 1 {
        (corte, largo[corte])
    } else {
        (corte + 1, inner)
    };
    let base_off: usize = (0..rango).map(|a| desde[a] * st[a]).sum();
            let externos: usize = largo[..n_ext].iter().product();
    let por_trozo = (trozo_elementos(o.len()) / unidad.max(1)).max(1);
    // pocas unidades externas y cada una grande y contigua (el corte de una vez en el eje de los renglones: una sola
    // unidad de 2.7 MB corría en un hilo): cada unidad se parte en piezas para repartirla.
    if salto == 1 && externos < 2 * hilos() && o.len() >= 2 * MIN_ELEM_PAR && trozo_elementos(o.len()) < o.len() {
        let pieza = trozo_elementos(o.len());
        let mut piezas: Vec<(usize, &mut [T])> = Vec::new();
        if piezas.try_reserve(o.len() / pieza + externos + 1).is_err() {
            return false;
        }
        let mut idx = vec![0usize; n_ext];
        let mut off = base_off;
        for unidad_o in o.chunks_mut(unidad) {
            for (j, sub) in unidad_o.chunks_mut(pieza).enumerate() {
                piezas.push((off + j * pieza, sub));
            }
            let mut d = n_ext;
            while d > 0 {
                d -= 1;
                idx[d] += 1;
                off += est[d];
                if idx[d] < largo[d] {
                    break;
                }
                off -= est[d] * largo[d];
                idx[d] = 0;
            }
        }
        repartir(piezas, |(so, d)| d.copy_from_slice(&xs[so..so + d.len()]));
        return true;
    }
    let trabajos: Vec<(usize, &mut [T])> = o.chunks_mut(por_trozo * unidad).enumerate().map(|(j, c)| (j * por_trozo, c)).collect();
    repartir(trabajos, |(k0, c)| {
        // índice multidimensional y desplazamiento de la unidad k0
        let mut idx = vec![0usize; n_ext];
        let mut resto = k0;
        let mut off = base_off;
        for d in (0..n_ext).rev() {
            idx[d] = resto % largo[d];
            resto /= largo[d];
            off += idx[d] * est[d];
        }
        for fila in c.chunks_mut(unidad) {
            if salto > 1 {
                for (d, &v) in fila.iter_mut().zip(xs[off..].iter().step_by(salto)) {
                    *d = v;
                }
            } else {
                fila.copy_from_slice(&xs[off..][..unidad]);
            }
            let mut d = n_ext;
            while d > 0 {
                d -= 1;
                idx[d] += 1;
                off += est[d];
                if idx[d] < largo[d] {
                    break;
                }
                off -= est[d] * largo[d];
                idx[d] = 0;
            }
        }
    });
    true
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use ir::{Nodo, Op};

    fn nodo(op: Op) -> Nodo {
        Nodo { nombre: "n".into(), dominio: String::new(), opset: 14, op, entradas: vec![], salidas: vec![] }
    }

    fn datos(n: usize, semilla: u32) -> Vec<f32> {
        let mut s = semilla;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / 16777216.0) - 0.5
            })
            .collect()
    }

    fn par(op: Op) -> (Box<dyn Operacion>, Box<dyn Operacion>) {
        let n = nodo(op);
        let mut amp = Registro::referencia();
        ampliar(&mut amp);
        (amp.crear(&n).unwrap(), Registro::referencia().crear(&n).unwrap())
    }

    fn cerca(a: &Tensor, b: &Tensor, tol: f32) {
        assert_eq!(a.forma(), b.forma());
        for (x, y) in a.f32s().iter().zip(b.f32s()) {
            assert!((x - y).abs() <= tol * (1.0 + y.abs()), "{x} vs {y}");
        }
    }

    #[test]
    fn transpose_coincide_con_la_referencia() {
        let casos: &[(&[usize], &[i64])] = &[
            (&[3, 5], &[1, 0]),
            (&[2, 3, 4], &[0, 2, 1]),
            (&[2, 3, 4], &[2, 1, 0]),
            (&[2, 3, 4], &[1, 2, 0]),
            (&[1, 17, 33], &[0, 2, 1]),
            (&[2, 40, 3, 21], &[0, 2, 1, 3]),
            (&[2, 40, 3, 21], &[3, 1, 0, 2]),
            (&[5, 1, 7], &[2, 1, 0]),
            (&[4, 4], &[0, 1]),
        ];
        for (forma, perm) in casos {
            let n: usize = forma.iter().product();
            let x = Tensor::desde_f32(forma, &datos(n, 3)).unwrap();
            let (rap, refe) = par(Op::Transpose { perm: Some(perm.to_vec()) });
            let (a, b) = (rap.ejecutar(&[Some(&x)]).unwrap(), refe.ejecutar(&[Some(&x)]).unwrap());
            assert_eq!(a[0].f32s(), b[0].f32s(), "{forma:?} {perm:?}");
        }
        let x = Tensor::desde_f32(&[2, 3, 4], &datos(24, 3)).unwrap();
        let (rap, refe) = par(Op::Transpose { perm: None });
        assert_eq!(rap.ejecutar(&[Some(&x)]).unwrap()[0].f32s(), refe.ejecutar(&[Some(&x)]).unwrap()[0].f32s());
    }

    #[test]
    fn resize_coincide_con_la_referencia() {
        use ir::{AtribResize, CoordResize, ModoNearest, ModoResize};
        let modos = [
            (ModoResize::Linear, CoordResize::HalfPixel),
            (ModoResize::Linear, CoordResize::AlignCorners),
            (ModoResize::Linear, CoordResize::Asymmetric),
            (ModoResize::Linear, CoordResize::PytorchHalfPixel),
            (ModoResize::Nearest, CoordResize::Asymmetric),
            (ModoResize::Nearest, CoordResize::HalfPixel),
        ];
        for (modo, coord) in modos {
            for (h, w, oh, ow) in [(5usize, 7usize, 11usize, 3usize), (9, 9, 18, 18), (4, 6, 1, 1), (1, 3, 5, 8)] {
                let a = AtribResize { modo, coord, nearest: ModoNearest::RoundPreferFloor, excluir_fuera: false, extrapolacion: 0.0 };
                let n = Nodo { opset: 13, ..nodo(Op::Resize(a)) };
                let x = Tensor::desde_f32(&[1, 2, h, w], &datos(2 * h * w, 8)).unwrap();
                let sizes = Tensor::desde_i64(&[4], &[1, 2, oh as i64, ow as i64]).unwrap();
                let mut amp = Registro::referencia();
                ampliar(&mut amp);
                let (rap, refe) = (amp.crear(&n).unwrap(), Registro::referencia().crear(&n).unwrap());
                let ins = [Some(&x), None, None, Some(&sizes)];
                let (p, q) = (rap.ejecutar(&ins).unwrap(), refe.ejecutar(&ins).unwrap());
                cerca(&p[0], &q[0], 2e-6);
            }
        }
    }

    #[test]
    fn matmul_con_lote_transmitido() {
        let casos: &[(&[usize], &[usize])] = &[(&[2, 1, 5, 7], &[3, 7, 9]), (&[6, 7], &[7, 40]), (&[1, 7], &[7]), (&[7], &[7, 3]), (&[4, 3, 70], &[70, 33])];
        for (fa, fb) in casos {
            let (na, nb): (usize, usize) = (fa.iter().product(), fb.iter().product());
            let (a, b) = (Tensor::desde_f32(fa, &datos(na, 1)).unwrap(), Tensor::desde_f32(fb, &datos(nb, 2)).unwrap());
            let (rap, refe) = par(Op::MatMul);
            let (x, y) = (rap.ejecutar(&[Some(&a), Some(&b)]).unwrap(), refe.ejecutar(&[Some(&a), Some(&b)]).unwrap());
            cerca(&x[0], &y[0], 1e-5);
        }
    }

    #[test]
    fn matmul_con_pesos_empaquetados_en_la_segunda_llamada() {
        let (k, n) = (200usize, 300usize);
        let b = Tensor::desde_f32(&[k, n], &datos(k * n, 9)).unwrap();
        let (rap, refe) = par(Op::MatMul);
        for (i, m) in [3usize, 1, 17, 3, 40].into_iter().enumerate() {
            let a = Tensor::desde_f32(&[2, m, k], &datos(2 * m * k, 10 + i as u32)).unwrap();
            let (x, y) = (rap.ejecutar(&[Some(&a), Some(&b)]).unwrap(), refe.ejecutar(&[Some(&a), Some(&b)]).unwrap());
            cerca(&x[0], &y[0], 1e-4);
        }
        // Otra B distinta con la misma forma no debe reutilizar el empaquetado de la anterior.
        let b2 = Tensor::desde_f32(&[k, n], &datos(k * n, 77)).unwrap();
        let a = Tensor::desde_f32(&[3, k], &datos(3 * k, 5)).unwrap();
        let (x, y) = (rap.ejecutar(&[Some(&a), Some(&b2)]).unwrap(), refe.ejecutar(&[Some(&a), Some(&b2)]).unwrap());
        cerca(&x[0], &y[0], 1e-4);
    }

    #[test]
    fn aritmetica_con_transmision() {
        let casos: &[(&[usize], &[usize])] = &[
            (&[2, 3, 4], &[2, 3, 4]),
            (&[2, 3, 4], &[4]),
            (&[2, 3, 4], &[1]),
            (&[3, 1], &[1, 5]),
            (&[1, 7, 1], &[1, 7, 9]),
            (&[2, 1, 4], &[3, 1]),
            (&[], &[3, 2]),
        ];
        for tipo in ["Add", "Sub", "Mul", "Div"] {
            for (fa, fb) in casos {
                let (na, nb): (usize, usize) = (fa.iter().product(), fb.iter().product());
                let (a, b) = (Tensor::desde_f32(fa, &datos(na, 4)).unwrap(), Tensor::desde_f32(fb, &datos(nb, 5)).unwrap());
                let n = nodo(match tipo {
                    "Add" => Op::Add,
                    "Sub" => Op::Sub,
                    "Div" => Op::Div,
                    _ => Op::Mul,
                });
                let mut amp = Registro::referencia();
                ampliar(&mut amp);
                let (rap, refe) = (amp.crear(&n).unwrap(), Registro::referencia().crear(&n).unwrap());
                let (x, y) = (rap.ejecutar(&[Some(&a), Some(&b)]).unwrap(), refe.ejecutar(&[Some(&a), Some(&b)]).unwrap());
                assert_eq!(x[0].forma(), y[0].forma(), "{tipo} {fa:?} {fb:?}");
                assert_eq!(x[0].f32s(), y[0].f32s(), "{tipo} {fa:?} {fb:?}");
            }
        }
    }

    #[test]
    fn concat_y_slice_coinciden_con_la_referencia() {
        let mut amp = Registro::referencia();
        ampliar(&mut amp);
        for (formas, eje) in [(vec![vec![2usize, 3, 4], vec![2, 5, 4]], 1i64), (vec![vec![1, 2, 3], vec![1, 2, 3], vec![1, 2, 1]], -1), (vec![vec![3, 2], vec![1, 2]], 0)] {
            let n = nodo(Op::Concat { eje });
            let ts: Vec<Tensor> = formas.iter().enumerate().map(|(i, f)| Tensor::desde_f32(f, &datos(f.iter().product(), 20 + i as u32)).unwrap()).collect();
            let ins: Vec<Option<&Tensor>> = ts.iter().map(Some).collect();
            let (a, b) = (amp.crear(&n).unwrap().ejecutar(&ins).unwrap(), Registro::referencia().crear(&n).unwrap().ejecutar(&ins).unwrap());
            assert_eq!(a[0].forma(), b[0].forma());
            assert_eq!(a[0].f32s(), b[0].f32s());
        }
        let x = Tensor::desde_f32(&[3, 6, 5, 4], &datos(360, 31)).unwrap();
        let casos: &[(&[i64], &[i64], &[i64])] = &[(&[1], &[4], &[1]), (&[-3, 0], &[100, 2], &[1, 3]), (&[2], &[-1], &[2]), (&[0, 1], &[3, 6], &[0, 1]), (&[5], &[2], &[1]), (&[1], &[2], &[-1])];
        for (ini, fin, ejes) in casos {
            let n = nodo(Op::Slice { inicios: None, fines: None, ejes: None });
            let (ti, tf, te) = (Tensor::desde_i64(&[ini.len()], ini).unwrap(), Tensor::desde_i64(&[fin.len()], fin).unwrap(), Tensor::desde_i64(&[ejes.len()], ejes).unwrap());
            let ins = [Some(&x), Some(&ti), Some(&tf), Some(&te)];
            let (a, b) = (amp.crear(&n).unwrap().ejecutar(&ins).unwrap(), Registro::referencia().crear(&n).unwrap().ejecutar(&ins).unwrap());
            assert_eq!(a[0].forma(), b[0].forma(), "{ini:?} {fin:?} {ejes:?}");
            assert_eq!(a[0].f32s(), b[0].f32s(), "{ini:?} {fin:?} {ejes:?}");
        }
    }
}

// ------------------------------------------------------------------------------------------------ Softmax y ArgMax

fn eje_norm(eje: i64, rango: usize) -> Option<usize> {
    let e = if eje < 0 { eje + rango as i64 } else { eje };
    (e >= 0 && (e as usize) < rango).then_some(e as usize)
}

pub(crate) const UMBRAL_SOFTMAX: usize = 4096;
/// Largo mínimo de fila del Softmax vectorial en grafos SIN TopK/NMS/bucles (clasificadores, transformers de texto, audio,
/// profundidad...): ahí nada se decide por un empate de 1e-7 y la referencia en f64 es demasiado lenta.
pub(crate) const UMBRAL_SOFTMAX_LIBRE: usize = 64;
/// Dentro de los cuerpos de Loop/If (decodificadores autorregresivos) las filas son cortas pero se repiten por iteración:
/// ahí el Softmax vectorial vale desde 8 elementos (su salida no alimenta TopK/NMS de detectores).
const UMBRAL_SOFTMAX_CUERPO: usize = 8;

/// Registro para los cuerpos de Loop/If: lo de `ampliar` más el Softmax vectorial en filas cortas.
pub fn ampliar_cuerpo(r: &mut Registro) {
    ampliar(r);
    if entorno::var_os("SOFTMAX_CUERPO_REF").is_none() {
        r.reemplazar("", "Softmax", |n| match &n.op {
            ir::Op::Softmax { eje } => Ok(Box::new(SoftmaxRapido {
                eje: eje.unwrap_or(if n.opset < 13 { 1 } else { -1 }),
                aplanar: n.opset < 13,
                umbral: UMBRAL_SOFTMAX_CUERPO,
                fb: ref_op(n)?,
            })),
            _ => ref_op(n),
        });
    }
}

/// Como `ampliar_cuerpo`, con el MatMul de `B` repetida en bf16 (`Precision::Bf16`): empaqueta en bf16 la segunda vez que
/// llega la misma `B` (la primera llamada va en f32).
pub fn ampliar_cuerpo_bf16(r: &mut Registro) {
    ampliar_cuerpo(r);
    r.reemplazar("", "MatMul", |n| Ok(Box::new(MatMul { bf16: true, ..MatMul::nuevo(ref_op(n)?) })));
}

struct SoftmaxRapido {
    umbral: usize,
    eje: i64,
    aplanar: bool,
    fb: Box<dyn Operacion>,
}

impl Operacion for SoftmaxRapido {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = arg(e, 0, "Softmax")?;
        let f = x.forma();
        let Some(eje) = eje_norm(self.eje, f.len()).filter(|_| x.dtype() == DType::F32) else { return self.fb.ejecutar(e) };
        // Solo cuando el eje a normalizar es contiguo (los últimos): filas de `n` elementos seguidos.
        let n = if self.aplanar { f[eje..].iter().product::<usize>() } else if eje + 1 == f.len() { f[eje] } else { return self.fb.ejecutar(e) };
        // Las filas cortas (atencion de detectores) cuestan poco y su salida alimenta TopK/NMS, que se invierte con
        // diferencias de 1e-7: se dejan en la referencia (f64) para no mover empates en el borde de la seleccion.
        if n < self.umbral {
            // Mismas cuentas en f64 que la referencia (máximo en f32, suma en el orden de las columnas), con cada exp
            // calculada una sola vez y las filas repartidas en hilos: bit a bit el resultado de la referencia.
            if n == 0 || n > 8 {
                return self.fb.ejecutar(e);
            }
            let mut out = Tensor::sin_iniciar_f32(f)?;
            let filas_por_trozo = trozo_minimo(x.len(), 1 << 12).div_ceil(n).max(1);
            let trabajos: Vec<(&[f32], &mut [f32])> = x.f32s().chunks(filas_por_trozo * n).zip(out.f32s_mut().chunks_mut(filas_por_trozo * n)).collect();
            repartir(trabajos, |(xs, os)| {
                for (fx, fo) in xs.chunks_exact(n).zip(os.chunks_exact_mut(n)) {
                    let mx = fx.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                    let mut ex = [0.0f64; 8];
                    let mut suma = 0.0f64;
                    for (k, &v) in fx.iter().enumerate() {
                        ex[k] = (v as f64 - mx).exp();
                        suma += ex[k];
                    }
                    for (k, o) in fo.iter_mut().enumerate() {
                        *o = (ex[k] / suma) as f32;
                    }
                }
            });
            return Ok(vec![out]);
        }
        let mut out = Tensor::sin_iniciar_f32(f)?;
        rutinas::softmax_filas_f32_h(x.f32s(), out.f32s_mut(), n, hilos(), 1 << 14);
        Ok(vec![out])
    }
}

/// `Pow(x, c)` con exponente escalar constante: `x*x` (2), `x*x*x` (3), `sqrt` (0.5), como hace ONNX Runtime. Otros exponentes
/// y formas raras siguen en la referencia.
struct PotenciaRapida {
    fb: Box<dyn Operacion>,
}

impl Operacion for PotenciaRapida {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let (x, y) = (arg(e, 0, "Pow")?, arg(e, 1, "Pow")?);
        let exponente = if y.len() == 1 {
            match y.dtype() {
                DType::F32 => Some(y.f32s()[0]),
                DType::I64 => Some(y.i64s()[0] as f32),
                _ => None,
            }
        } else {
            None
        };
        // Con Y de más rango que X (X escalar, Y `[1]`) la salida toma la forma de Y: eso lo hace la referencia.
        let Some(c) = exponente.filter(|&c| x.dtype() == DType::F32 && y.rango() <= x.rango() && (c == 2.0 || c == 3.0 || c == 0.5)) else {
            return self.fb.ejecutar(e);
        };
        let mut out = Tensor::sin_iniciar_f32(x.forma())?;
        let (xs, o) = (x.f32s(), out.f32s_mut());
        if c == 2.0 {
            o.iter_mut().zip(xs).for_each(|(o, &v)| *o = v * v);
        } else if c == 3.0 {
            o.iter_mut().zip(xs).for_each(|(o, &v)| *o = v * v * v);
        } else {
            o.iter_mut().zip(xs).for_each(|(o, &v)| *o = v.sqrt());
        }
        Ok(vec![out])
    }
}

struct ArgMaxRapido {
    eje: i64,
    mantener: bool,
    ultimo: bool,
    fb: Box<dyn Operacion>,
}

impl Operacion for ArgMaxRapido {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = arg(e, 0, "ArgMax")?;
        let f = x.forma();
        let Some(eje) = eje_norm(self.eje, f.len()).filter(|&a| x.dtype() == DType::F32 && a + 1 == f.len() && f[a] > 0) else { return self.fb.ejecutar(e) };
        let n = f[eje];
        let filas: usize = f[..eje].iter().product();
        let mut sal = vec![0i64; filas];
        rutinas::argmax_filas_f32(x.f32s(), n, self.ultimo, &mut sal);
        let forma: Vec<usize> = if self.mantener { f[..eje].iter().copied().chain([1]).collect() } else { f[..eje].to_vec() };
        Ok(vec![Tensor::desde_i64(&forma, &sal)?])
    }
}

fn softmax_con(n: &ir::Nodo, umbral: usize) -> Resultado<Box<dyn Operacion>> {
    match &n.op {
        ir::Op::Softmax { eje } => Ok(Box::new(SoftmaxRapido { umbral, eje: eje.unwrap_or(if n.opset < 13 { 1 } else { -1 }), aplanar: n.opset < 13, fb: ref_op(n)? })),
        _ => ref_op(n),
    }
}

pub(crate) fn ampliar_vectoriales(r: &mut Registro, umbral_softmax: usize) {
    r.reemplazar("", "Erf", |n| Ok(Box::new(Elemental { u: Some(Unaria::Erf), fb: ref_op(n)? })));
    r.reemplazar("", "Pow", |n| Ok(Box::new(PotenciaRapida { fb: ref_op(n)? })));
    if umbral_softmax >= UMBRAL_SOFTMAX {
        r.reemplazar("", "Softmax", |n| softmax_con(n, UMBRAL_SOFTMAX));
    } else {
        r.reemplazar("", "Softmax", |n| softmax_con(n, UMBRAL_SOFTMAX_LIBRE));
    }
    r.reemplazar("", "ArgMax", |n| match &n.op {
        ir::Op::General(og) if og.tipo == "ArgMax" => Ok(Box::new(ArgMaxRapido {
            eje: og.entero("axis").unwrap_or(0),
            mantener: og.entero("keepdims").unwrap_or(1) != 0,
            ultimo: og.entero("select_last_index").unwrap_or(0) != 0,
            fb: ref_op(n)?,
        })),
        _ => ref_op(n),
    });
}

// ------------------------------------------------------------------------------------------------------------- Pad

/// Pad constante en f32 (pads no negativos, sin entrada de ejes): rellena el valor y copia filas contiguas.
struct PadRapido {
    reflejo: bool,
    v11: bool,
    pads_attr: Option<Vec<i64>>,
    valor_attr: f32,
    fb: Box<dyn Operacion>,
}

impl Operacion for PadRapido {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = arg(e, 0, "Pad")?;
        let r = x.rango();
        if x.dtype() != DType::F32 || r == 0 || (self.v11 && e.get(3).copied().flatten().is_some()) {
            return self.fb.ejecutar(e);
        }
        let (pads, valor): (Vec<i64>, f32) = if self.v11 {
            let Some(p) = e.get(1).copied().flatten().filter(|t| t.dtype() == DType::I64) else { return self.fb.ejecutar(e) };
            let valor = match e.get(2).copied().flatten() {
                None => 0.0,
                Some(t) if t.dtype() == DType::F32 && t.len() == 1 => t.f32s()[0],
                Some(_) => return self.fb.ejecutar(e),
            };
            (p.i64s().to_vec(), valor)
        } else {
            match &self.pads_attr {
                Some(p) => (p.clone(), self.valor_attr),
                None => return self.fb.ejecutar(e),
            }
        };
        if pads.len() != 2 * r || pads.iter().any(|&p| p < 0) {
            return self.fb.ejecutar(e);
        }
        let f = x.forma();
        let Some(forma) = (0..r).map(|d| f[d].checked_add(pads[d] as usize)?.checked_add(pads[r + d] as usize)).collect::<Option<Vec<usize>>>() else {
            return Err(ejec("Pad: la forma desborda"));
        };
        nucleo::comprobar_forma(&forma)?;
        // sin relleno (swin2sr rellena al múltiplo de la ventana, y ya lo es) la salida ES la entrada: no se copia.
        if pads.iter().all(|&p| p == 0) {
            return Ok(vec![x.clone()]);
        }
        if self.reflejo && (0..r).any(|d| f[d] < 2 && (pads[d] > 0 || pads[r + d] > 0) || pads[d] as usize >= f[d].max(1) || pads[r + d] as usize >= f[d].max(1)) {
            return self.fb.ejecutar(e);
        }
        let mut out = Tensor::sin_iniciar_f32(&forma)?;
        let o = out.f32s_mut();
        let xs = x.f32s();
        if self.reflejo {
            // mapa de índices de salida a entrada por eje; copia fila a fila
            let mapas: Vec<Vec<usize>> = (0..r)
                .map(|d| {
                    let n = f[d] as i64;
                    (0..forma[d] as i64)
                        .map(|i| {
                            let p = i - pads[d];
                            (if p < 0 { -p } else if p >= n { 2 * (n - 1) - p } else { p }) as usize
                        })
                        .collect()
                })
                .collect();
            if xs.is_empty() {
                return self.fb.ejecutar(e);
            }
            let (ist, ost) = (nucleo::strides_contiguos(f), nucleo::strides_contiguos(&forma));
            let (lo, lf, li) = (forma[r - 1], pads[r - 1] as usize, f[r - 1]);
            let mut idx = vec![0usize; r - 1];
            let filas: usize = forma[..r - 1].iter().product();
            for _ in 0..filas {
                let (mut src, mut dst) = (0usize, 0usize);
                for d in 0..r - 1 {
                    src += mapas[d][idx[d]] * ist[d];
                    dst += idx[d] * ost[d];
                }
                let (fila_s, fila_d) = (&xs[src..src + li], &mut o[dst..dst + lo]);
                fila_d[lf..lf + li].copy_from_slice(fila_s);
                for j in (0..lf).chain(lf + li..lo) {
                    fila_d[j] = fila_s[mapas[r - 1][j]];
                }
                for d in (0..r - 1).rev() {
                    idx[d] += 1;
                    if idx[d] < forma[d] {
                        break;
                    }
                    idx[d] = 0;
                }
            }
            return Ok(vec![out]);
        }
        o.fill(valor);
        let largo = f[r - 1];
        if largo == 0 || xs.is_empty() {
            return Ok(vec![out]);
        }
        let ost = nucleo::strides_contiguos(&forma);
        let filas = xs.len() / largo;
        let mut idx = vec![0usize; r - 1];
        for fila in 0..filas {
            let mut dst = pads[r - 1] as usize;
            for d in 0..r - 1 {
                dst += (idx[d] + pads[d] as usize) * ost[d];
            }
            o[dst..dst + largo].copy_from_slice(&xs[fila * largo..(fila + 1) * largo]);
            for d in (0..r - 1).rev() {
                idx[d] += 1;
                if idx[d] < f[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        Ok(vec![out])
    }
}

pub(crate) fn ampliar_pad(r: &mut Registro) {
    r.reemplazar("", "Pad", |n| match &n.op {
        ir::Op::General(og) if og.tipo == "Pad" && matches!(og.cadena("mode").unwrap_or("constant"), "constant" | "reflect") => Ok(Box::new(PadRapido {
            reflejo: og.cadena("mode") == Some("reflect"),
            v11: n.opset >= 11,
            pads_attr: og.enteros("pads").map(|p| p.to_vec()),
            valor_attr: og.real("value").unwrap_or(0.0),
            fb: ref_op(n)?,
        })),
        _ => ref_op(n),
    });
}

#[cfg(test)]
mod pruebas_transpose {
    use super::*;

    fn ingenuo(x: &[f32], forma: &[usize], p: &[usize]) -> Vec<f32> {
        let r = forma.len();
        let st = nucleo::strides_contiguos(forma);
        let fo: Vec<usize> = p.iter().map(|&a| forma[a]).collect();
        let total: usize = fo.iter().product();
        let mut out = vec![0f32; total];
        let mut idx = vec![0usize; r];
        for o in out.iter_mut() {
            *o = x[(0..r).map(|d| idx[d] * st[p[d]]).sum::<usize>()];
            for d in (0..r).rev() {
                idx[d] += 1;
                if idx[d] < fo[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        out
    }

    #[test]
    fn transpose_coincide_con_el_ingenuo_en_serie_y_en_paralelo() {
        let casos: Vec<(Vec<usize>, Vec<usize>)> = vec![
            (vec![1, 2, 300, 1024], vec![0, 2, 3, 1]),
            (vec![2, 37, 1001], vec![2, 0, 1]),
            (vec![3, 5, 7, 11], vec![3, 2, 1, 0]),
            (vec![64, 40, 130], vec![0, 2, 1]),
            (vec![40, 64, 130], vec![1, 0, 2]),
            (vec![1, 2, 50000], vec![0, 2, 1]),
            (vec![2, 70000], vec![1, 0]),
        ];
        for (forma, p) in casos {
            let n: usize = forma.iter().product();
            let datos: Vec<f32> = (0..n).map(|i| (i as f32) * 0.37 - 5.0).collect();
            let x = Tensor::desde_f32(&forma, &datos).unwrap();
            let esperado = ingenuo(&datos, &forma, &p);
            for hilos in [1usize, 4, 8] {
                let y = transponer_f32(&x, &p, hilos).unwrap();
                assert_eq!(y.f32s(), &esperado[..], "forma {forma:?} perm {p:?} hilos {hilos}");
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------------ Conv 1-D (GEMM)

/// Conv de altura 1 (`H = 1`, `kh = 1`, un grupo, sin dilatación) como `im2col` + GEMM con los pesos `[M, cin*kw]`
/// empaquetados (se retienen desde la segunda llamada con los mismos pesos). Para ventanas largas de pocos canales
/// (STFT de los VAD), donde la capa NCHWc16 desperdicia 15 de 16 carriles. Acumula en f32 como el MatMul.
struct ConvGemm {
    paso: usize,
    pad_i: usize,
    pad_d: usize,
    fb: Box<dyn Operacion>,
    cache: std::sync::Mutex<CacheB>,
}

impl Operacion for ConvGemm {
    fn inferir_formas(&self, e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        self.fb.inferir_formas(e)
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let (Some(x), Some(w)) = (e.first().copied().flatten(), e.get(1).copied().flatten()) else { return self.fb.ejecutar(e) };
        let sesgo = e.get(2).copied().flatten();
        if x.dtype() != DType::F32 || w.dtype() != DType::F32 || x.rango() != 4 || w.rango() != 4 {
            return self.fb.ejecutar(e);
        }
        let (n, cin, h, wd) = (x.forma()[0], x.forma()[1], x.forma()[2], x.forma()[3]);
        let (m, cin_g, kh, kw) = (w.forma()[0], w.forma()[1], w.forma()[2], w.forma()[3]);
        // los pads son atributos del modelo (hasta i64::MAX): la suma se comprueba
        let Some(ancho) = wd.checked_add(self.pad_i).and_then(|v| v.checked_add(self.pad_d)) else { return self.fb.ejecutar(e) };
        if h != 1 || kh != 1 || cin_g != cin || m == 0 || cin == 0 || kw == 0 || ancho < kw || n == 0 {
            return self.fb.ejecutar(e);
        }
        if let Some(b) = sesgo
            && (b.dtype() != DType::F32 || b.len() != m)
        {
            return self.fb.ejecutar(e);
        }
        let ow = (ancho - kw) / self.paso + 1;
        let k = cin * kw;
        if ow.checked_mul(k).is_none_or(|v| v > (1 << 26)) {
            return self.fb.ejecutar(e);
        }
        let xs = x.f32s();
        let mut out = Tensor::sin_iniciar_f32(&[n, m, 1, ow])?;
        let bp = empaquetar_con_cache(&self.cache, w, k, m, true, false);
        // los temporales (cols, c y la W traspuesta) cuentan en el presupuesto antes de reservarse y la reserva es falible
        let nwt = if bp.is_none() { k.saturating_mul(m) } else { 0 };
        let _tmp = contar_bufer(ow.saturating_mul(k).saturating_add(ow.saturating_mul(m)).saturating_add(nwt).saturating_mul(4))?;
        let mut cols = ceros_f32_falible(ow * k)?;
        let mut c = ceros_f32_falible(ow * m)?;
        let wt: Vec<f32> = if bp.is_none() {
            let mut v = ceros_f32_falible(k * m)?;
            trasponer_2d(w.f32s(), k, &mut v, m, k, m);
            v
        } else {
            Vec::new()
        };
        let vigilar = crate::plazo::partir(mac(n, ow, m, k));
        for b in 0..n {
            let xb = &xs[b * cin * wd..][..cin * wd];
            for p in 0..ow {
                let fila = &mut cols[p * k..][..k];
                for ch in 0..cin {
                    let src = &xb[ch * wd..][..wd];
                    let dst = &mut fila[ch * kw..][..kw];
                    let ini = p * self.paso;
                    for (j, d) in dst.iter_mut().enumerate() {
                        let q = ini + j;
                        *d = if q >= self.pad_i && q - self.pad_i < wd { src[q - self.pad_i] } else { 0.0 };
                    }
                }
            }
            c.iter_mut().for_each(|v| *v = 0.0);
            let mut gemm = |mm: usize, (oa, _, oc): (usize, usize, usize)| {
                let _panel = if bp.is_none() { Some(contar_panel_gemm_b(mm, m, k, 1, false)?) } else { None };
                match &bp {
                    Some(bp) => rutinas::sgemm_lote_emp(mm, &[(oa, oc)], &cols, bp, &mut c, hilos()),
                    None => rutinas::sgemm_lote(mm, m, k, &[(oa, 0, oc)], &cols, &wt, &mut c, hilos()),
                }
                .map_err(|x| ejec(x.to_string()))
            };
            // el trabajo lo ponen el núcleo y el lote (n hasta 2^26 de 2^30 MAC cada uno): con plazo, un punto de
            // control por lote y, si el lote es grande, por tramo de filas
            if vigilar {
                for (mm, piezas) in crate::plazo::piezas_gemm(ow, m, k, &[(0, 0, 0)]) {
                    nucleo::presupuesto::comprobar()?;
                    gemm(mm, piezas[0])?;
                }
            } else {
                gemm(ow, (0, 0, 0))?;
            }
            let os = &mut out.f32s_mut()[b * m * ow..][..m * ow];
            for ch in 0..m {
                let sb = sesgo.map_or(0.0, |s| s.f32s()[ch]);
                for p in 0..ow {
                    os[ch * ow + p] = c[p * m + ch] + sb;
                }
            }
        }
        Ok(vec![out])
    }
}

#[cfg(test)]
mod pruebas_binaria_difusion {
    use super::*;
    use ir::{Nodo, Op};

    /// la aritmética con difusión repartida en hilos da los mismos bits que la referencia.
    #[test]
    fn binaria_con_difusion_coincide_bit_a_bit() {
        let casos: &[(&[usize], &[usize])] = &[
            (&[1, 4, 33, 32], &[1, 4, 33, 1]),
            (&[3, 5, 7], &[7]),
            (&[2, 1, 129], &[2, 9, 1]),
            (&[64, 1], &[1, 301]),
            (&[1], &[5, 5, 5]),
            (&[8, 130, 17], &[8, 1, 17]),
            (&[1, 2, 600, 64], &[1, 2, 600, 1]),
            (&[130, 128, 3], &[130, 128, 3]),
        ];
        for op in [Op::Add, Op::Sub, Op::Mul, Op::Div] {
            let n = Nodo { nombre: "n".into(), dominio: String::new(), opset: 14, op: op.clone(), entradas: vec![], salidas: vec![] };
            let mut amp = Registro::referencia();
            ampliar(&mut amp);
            let (rap, refe) = (amp.crear(&n).unwrap(), Registro::referencia().crear(&n).unwrap());
            for &(fa, fb) in casos {
                let datos = |f: &[usize], k: u32| -> Tensor {
                    let n: usize = f.iter().product();
                    let v: Vec<f32> = (0..n).map(|i| (((i as u32).wrapping_mul(2654435761).wrapping_add(k) >> 9) as f32 / 8388608.0) - 0.5).collect();
                    Tensor::desde_f32(f, &v).unwrap()
                };
                let (a, b) = (datos(fa, 1), datos(fb, 2));
                let (p, q) = (rap.ejecutar(&[Some(&a), Some(&b)]).unwrap(), refe.ejecutar(&[Some(&a), Some(&b)]).unwrap());
                assert_eq!(p[0].forma(), q[0].forma(), "{fa:?} {fb:?}");
                let (bp, bq): (Vec<u32>, Vec<u32>) = (p[0].f32s().iter().map(|v| v.to_bits()).collect(), q[0].f32s().iter().map(|v| v.to_bits()).collect());
                assert_eq!(bp, bq, "{op:?} {fa:?} {fb:?}");
            }
        }
    }
}
