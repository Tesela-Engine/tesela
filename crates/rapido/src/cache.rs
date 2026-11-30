//! Caché en disco del plan compilado del rec (endurecido, formato 3).
//!
//! Guarda lo que `compilar` produce DESPUÉS de leer el protobuf, plegar constantes y recorrer el grafo (los pasos con sus
//! parámetros), y al cargar reconstruye las capas con los mismos constructores (`ConvDensa::nueva`, `Depthwise::nueva`):
//! así se salta el protobuf, la conversión de tensores y los pases. El empaquetado lo hace el constructor del proceso que
//! carga, para la ISA de ese proceso: el contenido del archivo no depende de la ISA ni de la CPU (lo prueba
//! `cache_igual_en_toda_isa`), y por eso el caché no se liga a ellas.
//!
//! A qué está ligado un caché (cualquier diferencia = se descarta, se recompila y se reescribe):
//! - magia y `FORMATO`;
//! - `MOTOR`: versión del paquete y huella de las fuentes del compilador (`build.rs`), así un binario de otra compilación
//!   nunca acepta un plan viejo aunque nadie haya subido `FORMATO`;
//! - sha256 del .onnx de origen, calculado sobre los bytes que se compilarían;
//! - HMAC-SHA256 de toda la cabecera y el cuerpo con una clave por usuario (`clave_local`), guardada fuera de la carpeta
//!   del caché, en la carpeta privada del usuario: quien puede escribir la carpeta del caché pero no leer esa clave (otro
//!   usuario con una carpeta compartida) no puede fabricar un caché que pase como válido.
//!
//! Y, aunque el HMAC pase (quien tenga la clave es el propio usuario), el cuerpo se valida entero antes de ejecutar nada:
//! cada lectura acotada, valores definidos una sola vez y antes de usarse, canales y altos coherentes paso a paso,
//! geometrías y vectores con los tamaños que produce el compilador, flotantes finitos y topes de tamaño (archivo, pasos,
//! flotantes leídos y empaquetados). Un archivo manipulado no puede leer ni escribir fuera de límites, ni entrar en pánico,
//! ni pedir memoria sin tope; en el peor caso (con la clave) cambia los pesos, igual que cambiando el .onnx.
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use nucleo::{ErrorMotor, Resultado};
use rutinas::{Activacion, ConvDensa, Depthwise, Formato, Geom, Params};
use sha2::{Digest, Sha256};

use crate::plan::{Ent, Paso, Plan};

const MAGIA: &[u8; 8] = b"MOTORPLN";
/// Súbase al cambiar el formato del cuerpo o el significado de los pasos (2: alto de entrada y hardswish fundido; 3:
/// HMAC con clave por usuario, huella de las fuentes y validación estructural). Un caché de otro formato se descarta.
const FORMATO: u32 = 3;
const MOTOR: &str = concat!("rapido ", env!("CARGO_PKG_VERSION"), " ", env!("RAPIDO_HUELLA"));
/// Topes contra agotamiento de memoria (el rec real: ~8 MB de archivo, ~140 pasos, ~2 M flotantes).
const MAX_ARCHIVO: u64 = 256 << 20;
const MAX_PASOS: usize = 4096;
const MAX_TEXTO: usize = 4096;
const MAX_CANALES: usize = 4096;
const MAX_NUCLEO: usize = 15;
const MAX_ZANCADA: usize = 8;
const MAX_ALTO: usize = 4096;
const MAX_CLASES: usize = 1 << 20;
const MAX_CABEZAS: usize = 64;
/// Columnas que un valor puede tener de más que la línea (los rellenos pueden ensanchar; el rec real: 0).
const MAX_COLUMNAS_EXTRA: usize = 256;
/// Flotantes por columna de la línea que suman los búferes de activación de un trabajador (suma, por búfer, del mayor
/// `canales16 × alto` que aloja). El rec real usa unos pocos miles; con este tope, una línea de 3200 columnas no pide
/// más de ~0.9 GB aunque el plan esté hecho a mano para agotar la memoria.
const MAX_FLOTANTES_COLUMNA: usize = 1 << 16;
/// Flotantes que el caché puede hacer reservar en total (leídos más empaquetados): 128 M = 512 MB.
const MAX_FLOTANTES: usize = 128 << 20;
/// Archivo de la clave del HMAC, dentro de `carpeta_privada()`.
const ARCHIVO_CLAVE: &str = "clave_cache_planes.bin";

/// Clave del HMAC del caché (32 bytes).
pub type Clave = [u8; 32];

/// Cómo salió `compilar_con_cache`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Origen {
    /// Se cargó del caché (verificado).
    Acierto,
    /// No había caché: se compiló y se guardó.
    Fallo,
    /// Había un caché que no pasó la verificación (motivo): se compiló y se reescribió.
    Descartado(String),
    /// No se pudo usar caché (sin carpeta privada para la clave, o la clave no es segura): se compiló sin leer ni escribir.
    Desactivado(String),
}

fn err(m: impl Into<String>) -> ErrorMotor {
    ErrorMotor::Entrada(m.into())
}

/// Suma de comprobación rápida (4 carriles de 64 bits). No es criptográfica; se conserva para quien la use fuera del
/// caché (el caché de formato 3 usa HMAC-SHA256).
pub fn suma(b: &[u8]) -> u64 {
    const P: u64 = 0x9E37_79B1_85EB_CA87;
    let mut a = [0x243F_6A88_85A3_08D3u64, 0x1319_8A2E_0370_7344, 0xA409_3822_299F_31D0, 0x082E_FA98_EC4E_6C89];
    let mut trozos = b.chunks_exact(32);
    for t in &mut trozos {
        for (l, acc) in a.iter_mut().enumerate() {
            let w = u64::from_le_bytes(t[l * 8..l * 8 + 8].try_into().unwrap_or([0; 8]));
            *acc = (*acc ^ w).wrapping_mul(P).rotate_left(31);
        }
    }
    let mut h = b.len() as u64;
    for x in trozos.remainder() {
        h = (h ^ *x as u64).wrapping_mul(P).rotate_left(5);
    }
    for acc in a {
        h = (h ^ acc).wrapping_mul(P).rotate_left(27);
    }
    h
}

/// HMAC-SHA256 (RFC 2104) de la concatenación de `partes`.
fn hmac(clave: &Clave, partes: &[&[u8]]) -> [u8; 32] {
    let mut k = [0u8; 64];
    k[..32].copy_from_slice(clave);
    let mut i = Sha256::new();
    i.update(k.map(|b| b ^ 0x36));
    for p in partes {
        i.update(p);
    }
    let interno = i.finalize();
    let mut o = Sha256::new();
    o.update(k.map(|b| b ^ 0x5c));
    o.update(interno);
    o.finalize().into()
}

fn iguales(a: &[u8; 32], b: &[u8; 32]) -> bool {
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

struct Escritor(Vec<u8>);

impl Escritor {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn n(&mut self, v: usize) {
        self.u64(v as u64);
    }
    fn f32(&mut self, v: f32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn texto(&mut self, s: &str) {
        self.n(s.len());
        self.0.extend_from_slice(s.as_bytes());
    }
    fn f32s(&mut self, v: &[f32]) {
        self.n(v.len());
        self.0.reserve(v.len() * 4);
        for x in v {
            self.0.extend_from_slice(&x.to_le_bytes());
        }
    }
    fn opt_f32s(&mut self, v: Option<&[f32]>) {
        match v {
            Some(x) => {
                self.u8(1);
                self.f32s(x);
            }
            None => self.u8(0),
        }
    }
    fn par(&mut self, p: Option<(&[f32], &[f32])>) {
        match p {
            Some((a, b)) => {
                self.u8(1);
                self.f32s(a);
                self.f32s(b);
            }
            None => self.u8(0),
        }
    }
    fn opt_n(&mut self, v: Option<usize>) {
        match v {
            Some(x) => {
                self.u8(1);
                self.n(x);
            }
            None => self.u8(0),
        }
    }
    fn geom(&mut self, g: &Geom) {
        for v in [g.cin, g.cout, g.kh, g.kw, g.sh, g.sw, g.pt, g.pl, g.pb, g.pr] {
            self.n(v);
        }
    }
    fn params(&mut self, p: &Params) {
        self.f32s(&p.pesos);
        self.opt_f32s(p.sesgo.as_deref());
        self.opt_f32s(p.escala.as_deref());
        self.opt_f32s(p.desplazamiento.as_deref());
        match p.activacion {
            Activacion::Ninguna => self.u8(0),
            Activacion::Relu => self.u8(1),
            Activacion::HardSwish => self.u8(2),
            Activacion::HardSigmoid { alfa, beta } => {
                self.u8(3);
                self.f32(alfa);
                self.f32(beta);
            }
            Activacion::Gelu => self.u8(4),
            Activacion::Swish => self.u8(5),
            Activacion::Acotar { min, max } => {
                self.u8(6);
                self.f32(min);
                self.f32(max);
            }
        }
        self.u8(p.residual_antes as u8);
    }
    fn ent(&mut self, e: Ent) {
        match e {
            Ent::Entrada => self.u8(0),
            Ent::V(v) => {
                self.u8(1);
                self.n(v);
            }
        }
    }
}

struct Lector<'a> {
    b: &'a [u8],
    pos: usize,
    n_vid: usize,
    /// Flotantes reservados hasta ahora (leídos y empaquetados), contra `MAX_FLOTANTES`.
    flotantes: usize,
}

impl<'a> Lector<'a> {
    fn nuevo(b: &'a [u8]) -> Lector<'a> {
        Lector { b, pos: 0, n_vid: usize::MAX, flotantes: 0 }
    }
    fn toma(&mut self, n: usize) -> Resultado<&'a [u8]> {
        let fin = self.pos.checked_add(n).filter(|&f| f <= self.b.len()).ok_or_else(|| err("caché truncado"))?;
        let s = &self.b[self.pos..fin];
        self.pos = fin;
        Ok(s)
    }
    fn u8(&mut self) -> Resultado<u8> {
        Ok(self.toma(1)?[0])
    }
    fn bool(&mut self) -> Resultado<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(err("booleano inválido")),
        }
    }
    fn u32(&mut self) -> Resultado<u32> {
        Ok(u32::from_le_bytes(self.toma(4)?.try_into().map_err(|_| err("caché truncado"))?))
    }
    fn u64(&mut self) -> Resultado<u64> {
        Ok(u64::from_le_bytes(self.toma(8)?.try_into().map_err(|_| err("caché truncado"))?))
    }
    fn n(&mut self) -> Resultado<usize> {
        usize::try_from(self.u64()?).map_err(|_| err("conteo fuera de rango"))
    }
    /// Un entero acotado a `1..=max`.
    fn rango(&mut self, que: &str, max: usize) -> Resultado<usize> {
        let v = self.n()?;
        if v == 0 || v > max {
            return Err(err(format!("{que} fuera de rango ({v})")));
        }
        Ok(v)
    }
    fn f32(&mut self) -> Resultado<f32> {
        let v = f32::from_le_bytes(self.toma(4)?.try_into().map_err(|_| err("caché truncado"))?);
        if !v.is_finite() {
            return Err(err("flotante no finito"));
        }
        Ok(v)
    }
    fn texto(&mut self) -> Resultado<String> {
        let n = self.n()?;
        if n > MAX_TEXTO {
            return Err(err("texto demasiado largo"));
        }
        String::from_utf8(self.toma(n)?.to_vec()).map_err(|_| err("texto no UTF-8"))
    }
    /// Cuenta `n` flotantes contra el tope total.
    fn reserva(&mut self, n: usize) -> Resultado<()> {
        self.flotantes = self.flotantes.checked_add(n).filter(|&t| t <= MAX_FLOTANTES).ok_or_else(|| err("el caché pide demasiada memoria"))?;
        Ok(())
    }
    fn f32s(&mut self) -> Resultado<Vec<f32>> {
        let n = self.n()?;
        let bytes = n.checked_mul(4).ok_or_else(|| err("conteo desbordado"))?;
        let crudo = self.toma(bytes)?;
        self.reserva(n)?;
        let v: Vec<f32> = crudo.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if !v.iter().all(|x| x.is_finite()) {
            return Err(err("flotante no finito"));
        }
        Ok(v)
    }
    /// Vector de exactamente `n` flotantes.
    fn f32s_de(&mut self, que: &str, n: usize) -> Resultado<Vec<f32>> {
        let v = self.f32s()?;
        if v.len() != n {
            return Err(err(format!("{que}: {} valores, se esperaban {n}", v.len())));
        }
        Ok(v)
    }
    fn opt_f32s(&mut self) -> Resultado<Option<Vec<f32>>> {
        Ok(if self.bool()? { Some(self.f32s()?) } else { None })
    }
    /// Par de vectores por canal opcional, cada uno de exactamente `n`.
    fn par_de(&mut self, n: usize) -> Resultado<Option<(Vec<f32>, Vec<f32>)>> {
        Ok(if self.bool()? { Some((self.f32s_de("afín", n)?, self.f32s_de("afín", n)?)) } else { None })
    }
    fn vid(&mut self) -> Resultado<usize> {
        let v = self.n()?;
        if v >= self.n_vid {
            return Err(err("índice de valor fuera de rango"));
        }
        Ok(v)
    }
    fn opt_vid(&mut self) -> Resultado<Option<usize>> {
        Ok(if self.bool()? { Some(self.vid()?) } else { None })
    }
    fn geom(&mut self) -> Resultado<Geom> {
        let cin = self.rango("cin", MAX_CANALES)?;
        let cout = self.rango("cout", MAX_CANALES)?;
        let kh = self.rango("kh", MAX_NUCLEO)?;
        let kw = self.rango("kw", MAX_NUCLEO)?;
        let sh = self.rango("sh", MAX_ZANCADA)?;
        let sw = self.rango("sw", MAX_ZANCADA)?;
        let mut pads = [0usize; 4];
        for p in &mut pads {
            *p = self.n()?;
            if *p >= MAX_NUCLEO {
                return Err(err("relleno fuera de rango"));
            }
        }
        Ok(Geom { cin, cout, kh, kw, sh, sw, pt: pads[0], pl: pads[1], pb: pads[2], pr: pads[3] })
    }
    /// Parámetros de una capa de geometría `g` con `cpg` canales de entrada por grupo (todos en densa, 1 en depthwise).
    fn params(&mut self, g: &Geom, cpg: usize) -> Resultado<Params> {
        let n_pesos = g.cout * cpg * g.kh * g.kw; // acotado por los topes de `geom`: no desborda
        let pesos = self.f32s_de("pesos", n_pesos)?;
        let mut por_canal = || -> Resultado<Option<Vec<f32>>> {
            let v = self.opt_f32s()?;
            if let Some(x) = &v
                && x.len() != g.cout
            {
                return Err(err("vector por canal de largo distinto a cout"));
            }
            Ok(v)
        };
        let (sesgo, escala, desplazamiento) = (por_canal()?, por_canal()?, por_canal()?);
        let activacion = match self.u8()? {
            0 => Activacion::Ninguna,
            1 => Activacion::Relu,
            2 => Activacion::HardSwish,
            3 => Activacion::HardSigmoid { alfa: self.f32()?, beta: self.f32()? },
            4 => Activacion::Gelu,
            5 => Activacion::Swish,
            6 => Activacion::Acotar { min: self.f32()?, max: self.f32()? },
            _ => return Err(err("activación desconocida")),
        };
        Ok(Params { pesos, sesgo, escala, desplazamiento, activacion, residual_antes: self.bool()? })
    }
    fn ent(&mut self) -> Resultado<Ent> {
        match self.u8()? {
            0 => Ok(Ent::Entrada),
            1 => Ok(Ent::V(self.vid()?)),
            _ => Err(err("entrada desconocida")),
        }
    }
}

/// Error si el plan no se puede volcar fielmente (capas bf16 o INT8: su forma empaquetada depende de la CPU y el
/// formato solo guarda pesos f32).
fn volcable(plan: &Plan) -> Resultado<()> {
    for p in &plan.pasos {
        if let Paso::Conv { c, .. } = p
            && (c.es_bf16() || c.es_int8())
        {
            return Err(err("el caché solo guarda planes f32"));
        }
    }
    Ok(())
}

fn volcar(plan: &Plan) -> Vec<u8> {
    let mut w = Escritor(Vec::new());
    w.n(plan.n_vid);
    w.n(plan.clases);
    w.n(plan.alto);
    w.n(plan.pasos.len());
    for p in &plan.pasos {
        match p {
            Paso::Conv { c, ent, sal, res, desc } => {
                w.u8(0);
                w.geom(c.geom());
                w.u8(matches!(c.formato(), Formato::Nchw) as u8);
                w.params(c.params());
                w.par(c.posafin());
                w.ent(*ent);
                w.n(*sal);
                w.opt_n(*res);
                w.texto(desc);
            }
            Paso::Dw { c, ent, sal, desc } => {
                w.u8(1);
                w.geom(c.geom());
                w.params(c.params());
                w.n(*ent);
                w.n(*sal);
                w.texto(desc);
            }
            Paso::Afin { v, a, b } => {
                w.u8(2);
                w.n(*v);
                w.f32s(a);
                w.f32s(b);
            }
            Paso::Swish { v } => {
                w.u8(3);
                w.n(*v);
            }
            Paso::Gap { ent, sal, post } => {
                w.u8(4);
                w.n(*ent);
                w.n(*sal);
                w.par(post.as_ref().map(|(a, b)| (a.as_slice(), b.as_slice())));
            }
            Paso::AvgPool { ent, sal, k, s, post } => {
                w.u8(5);
                w.n(*ent);
                w.n(*sal);
                for v in [k.0, k.1, s.0, s.1] {
                    w.n(v);
                }
                w.par(post.as_ref().map(|(a, b)| (a.as_slice(), b.as_slice())));
            }
            Paso::EscalaSe { x, s, a, b } => {
                w.u8(6);
                w.n(*x);
                w.n(*s);
                w.f32s(a);
                w.f32s(b);
            }
            Paso::Concat { a, b, sal } => {
                w.u8(7);
                w.n(*a);
                w.n(*b);
                w.n(*sal);
            }
            Paso::LayerNorm { ent, sal, gamma, beta, eps, c } => {
                w.u8(8);
                w.n(*ent);
                w.n(*sal);
                w.f32s(gamma);
                w.f32s(beta);
                w.f32(*eps);
                w.n(*c);
            }
            Paso::Atencion { ent, sal, heads, dim, escala } => {
                w.u8(9);
                w.n(*ent);
                w.n(*sal);
                w.n(*heads);
                w.n(*dim);
                w.f32(*escala);
            }
            Paso::Salida { ent, clases } => {
                w.u8(10);
                w.n(*ent);
                w.n(*clases);
            }
        }
    }
    w.0
}

/// Forma estática de un valor del plan: canales, alto y cuántas columnas puede tener de más respecto del ancho de la
/// línea (el ancho exacto depende de la línea y lo comprueba `Plan::correr`).
#[derive(Clone, Copy)]
struct Forma {
    c: usize,
    h: usize,
    e: usize,
}

/// Seguimiento de formas y de la regla «cada valor se define una vez y antes de leerse».
struct Formas(Vec<Option<Forma>>);

impl Formas {
    fn de(&self, v: usize) -> Resultado<Forma> {
        self.0.get(v).copied().flatten().ok_or_else(|| err("se lee un valor antes de definirlo"))
    }
    fn define(&mut self, v: usize, f: Forma) -> Resultado<()> {
        if f.c == 0 || f.c > MAX_CANALES * 2 || f.h == 0 || f.h > MAX_ALTO || f.e > MAX_COLUMNAS_EXTRA {
            return Err(err("forma de salida fuera de rango"));
        }
        let celda = self.0.get_mut(v).ok_or_else(|| err("índice de valor fuera de rango"))?;
        if celda.is_some() {
            return Err(err("un valor se define dos veces"));
        }
        *celda = Some(f);
        Ok(())
    }
}

fn pad16(c: usize) -> usize {
    c.div_ceil(16) * 16
}

/// Alto de salida de una ventana `k` con zancada `s` y rellenos `p0 + p1` sobre un alto `h`.
fn alto_salida(h: usize, k: usize, s: usize, p0: usize, p1: usize) -> Resultado<usize> {
    let hp = h + p0 + p1;
    if hp < k {
        return Err(err("entrada menor que el núcleo"));
    }
    Ok((hp - k) / s + 1)
}

/// Lee y valida el cuerpo del caché y reconstruye el plan. Toda la validación ocurre aquí, antes de que exista un `Plan`:
/// lo que devuelve `Ok` es un plan que `Plan::correr` puede ejecutar sin pánico para cualquier ancho.
pub fn leer_plan(cuerpo: &[u8]) -> Resultado<Plan> {
    leer_validado(cuerpo).map(|(p, _)| p)
}

/// `leer_plan` que además devuelve los flotantes por columna que retiene un trabajador.
fn leer_validado(cuerpo: &[u8]) -> Resultado<(Plan, usize)> {
    let mut r = Lector::nuevo(cuerpo);
    let n_vid = r.n()?;
    let clases = r.rango("clases", MAX_CLASES)?;
    let alto = r.rango("alto de entrada", MAX_ALTO)?;
    let n = r.rango("pasos", MAX_PASOS)?;
    if n_vid == 0 || n_vid > 2 * n + 2 {
        return Err(err("número de valores fuera de rango"));
    }
    r.n_vid = n_vid;
    let mut formas = Formas(vec![None; n_vid]);
    let mut pasos = Vec::with_capacity(n);
    for i in 0..n {
        let paso = match r.u8()? {
            0 => {
                let g = r.geom()?;
                let nchw = r.bool()?;
                let fmt = if nchw { Formato::Nchw } else { Formato::Nchwc16 };
                let p = r.params(&g, g.cin)?;
                let post = r.par_de(g.cout)?;
                let ent = r.ent()?;
                let (h, e0) = match (ent, nchw) {
                    (Ent::Entrada, true) if g.cin == 3 => (alto, 0),
                    (Ent::V(v), false) if formas.de(v)?.c == g.cin => (formas.de(v)?.h, formas.de(v)?.e),
                    _ => return Err(err("convolución: entrada, formato y canales no cuadran")),
                };
                let oh = alto_salida(h, g.kh, g.sh, g.pt, g.pb)?;
                let sal = r.vid()?;
                let res = r.opt_vid()?;
                if let Some(rv) = res {
                    let f = formas.de(rv)?;
                    if f.c != g.cout || f.h != oh {
                        return Err(err("residual de forma distinta a la salida"));
                    }
                }
                let desc = r.texto()?;
                let cieff = if nchw { g.cin } else { pad16(g.cin) };
                r.reserva(pad16(g.cout) * g.kh * g.kw * cieff)?;
                formas.define(sal, Forma { c: g.cout, h: oh, e: e0 + (g.pl + g.pr + 1).saturating_sub(g.kw) })?;
                let mut c = ConvDensa::nueva(g, fmt, p).map_err(|e| err(format!("capa del caché: {e}")))?;
                if let Some((a, b)) = post {
                    c = c.con_posafin(&a, &b).map_err(|e| err(format!("afín del caché: {e}")))?;
                }
                Paso::Conv { c, ent, sal, res, desc }
            }
            1 => {
                let g = r.geom()?;
                if g.cin != g.cout {
                    return Err(err("depthwise exige cin == cout"));
                }
                let p = r.params(&g, 1)?;
                let (ent, sal) = (r.vid()?, r.vid()?);
                let f = formas.de(ent)?;
                if f.c != g.cin {
                    return Err(err("depthwise: canales de entrada distintos"));
                }
                let oh = alto_salida(f.h, g.kh, g.sh, g.pt, g.pb)?;
                let desc = r.texto()?;
                r.reserva(pad16(g.cin) * g.kh * g.kw)?;
                formas.define(sal, Forma { c: g.cout, h: oh, e: f.e + (g.pl + g.pr + 1).saturating_sub(g.kw) })?;
                let c = Depthwise::nueva(g, p).map_err(|e| err(format!("depthwise del caché: {e}")))?;
                Paso::Dw { c, ent, sal, desc }
            }
            2 => {
                let v = r.vid()?;
                let c = formas.de(v)?.c;
                Paso::Afin { v, a: r.f32s_de("afín", pad16(c))?, b: r.f32s_de("afín", pad16(c))? }
            }
            3 => {
                let v = r.vid()?;
                formas.de(v)?;
                Paso::Swish { v }
            }
            4 => {
                let (ent, sal) = (r.vid()?, r.vid()?);
                let f = formas.de(ent)?;
                let post = r.par_de(pad16(f.c))?;
                formas.define(sal, Forma { c: f.c, h: 1, e: 0 })?;
                Paso::Gap { ent, sal, post }
            }
            5 => {
                let (ent, sal) = (r.vid()?, r.vid()?);
                let k = (r.rango("ventana", MAX_ALTO)?, r.rango("ventana", MAX_ALTO)?);
                let s = (r.rango("zancada", MAX_ALTO)?, r.rango("zancada", MAX_ALTO)?);
                let f = formas.de(ent)?;
                let post = r.par_de(pad16(f.c))?;
                formas.define(sal, Forma { c: f.c, h: alto_salida(f.h, k.0, s.0, 0, 0)?, e: f.e })?;
                Paso::AvgPool { ent, sal, k, s, post }
            }
            6 => {
                let (x, s) = (r.vid()?, r.vid()?);
                let (fx, fs) = (formas.de(x)?, formas.de(s)?);
                if fs.c != fx.c || fs.h != 1 {
                    return Err(err("compuerta SE de forma distinta"));
                }
                Paso::EscalaSe { x, s, a: r.f32s_de("SE", pad16(fx.c))?, b: r.f32s_de("SE", pad16(fx.c))? }
            }
            7 => {
                let (a, b, sal) = (r.vid()?, r.vid()?, r.vid()?);
                let (fa, fb) = (formas.de(a)?, formas.de(b)?);
                if fa.c % 16 != 0 || fb.c % 16 != 0 || fa.h != fb.h {
                    return Err(err("concat de formas incompatibles"));
                }
                formas.define(sal, Forma { c: fa.c + fb.c, h: fa.h, e: fa.e.max(fb.e) })?;
                Paso::Concat { a, b, sal }
            }
            8 => {
                let (ent, sal) = (r.vid()?, r.vid()?);
                let f = formas.de(ent)?;
                let (gamma, beta) = (r.f32s_de("gamma", pad16(f.c))?, r.f32s_de("beta", pad16(f.c))?);
                let eps = r.f32()?;
                let c = r.n()?;
                if c != f.c || eps <= 0.0 {
                    return Err(err("layernorm: canales o épsilon inválidos"));
                }
                formas.define(sal, Forma { c, h: f.h, e: f.e })?;
                Paso::LayerNorm { ent, sal, gamma, beta, eps, c }
            }
            9 => {
                let (ent, sal) = (r.vid()?, r.vid()?);
                let heads = r.rango("cabezas", MAX_CABEZAS)?;
                let dim = r.rango("dimensión de cabeza", 16)?;
                let escala = r.f32()?;
                let f = formas.de(ent)?;
                if f.c.div_ceil(16) != 3 * heads || f.h != 1 {
                    return Err(err("atención: qkv de forma distinta"));
                }
                formas.define(sal, Forma { c: heads * 16, h: 1, e: f.e })?;
                Paso::Atencion { ent, sal, heads, dim, escala }
            }
            10 => {
                let ent = r.vid()?;
                let c = r.n()?;
                if i + 1 != n || c != clases || formas.de(ent)?.c != clases {
                    return Err(err("la salida debe ser el último paso y tener las clases del plan"));
                }
                Paso::Salida { ent, clases: c }
            }
            _ => return Err(err("paso desconocido")),
        };
        pasos.push(paso);
    }
    if !matches!(pasos.last(), Some(Paso::Salida { .. })) {
        return Err(err("el plan no termina en la salida"));
    }
    if r.pos != cuerpo.len() {
        return Err(err("bytes sobrantes en el caché"));
    }
    let plan = Plan::nuevo(pasos, n_vid, clases, alto);
    let por_columna = flotantes_por_columna(&plan, &formas);
    if por_columna > MAX_FLOTANTES_COLUMNA {
        return Err(err("las activaciones del plan pasan del tope de memoria por columna"));
    }
    Ok((plan, por_columna))
}

/// Suma, por búfer de activación, del mayor `canales16 × alto` que aloja: flotantes por columna de la línea que retiene un
/// trabajador (más las columnas extra, acotadas aparte).
fn flotantes_por_columna(plan: &Plan, formas: &Formas) -> usize {
    let mut por_buf = vec![0usize; plan.n_bufs];
    for (v, f) in formas.0.iter().enumerate() {
        if let (Some(f), Some(&b)) = (f, plan.buf_de.get(v))
            && let Some(m) = por_buf.get_mut(b)
        {
            *m = (*m).max(pad16(f.c) * f.h);
        }
    }
    por_buf.iter().sum()
}

/// Flotantes por columna que retiene un trabajador con el plan de `cuerpo` (diagnóstico; `None` si no es válido).
pub fn flotantes_por_columna_de(cuerpo: &[u8]) -> Option<usize> {
    leer_validado(cuerpo).ok().map(|(_, n)| n)
}

fn sha(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// Cabecera de un caché ya leído: lo que va antes del HMAC, el origen y el cuerpo.
struct Partes<'a> {
    firmado: &'a [u8],
    origen: [u8; 32],
    mac: [u8; 32],
    cuerpo: &'a [u8],
}

fn partes(datos: &[u8]) -> Resultado<Partes<'_>> {
    let mut r = Lector::nuevo(datos);
    if r.toma(8)? != MAGIA {
        return Err(err("magia distinta"));
    }
    if r.u32()? != FORMATO {
        return Err(err("versión de formato distinta"));
    }
    let motor = r.texto()?;
    if motor != MOTOR {
        return Err(err(format!("otra compilación del motor ({motor})")));
    }
    let mut origen = [0u8; 32];
    origen.copy_from_slice(r.toma(32)?);
    let largo = r.n()?;
    let fin_firmado = r.pos;
    let mut mac = [0u8; 32];
    mac.copy_from_slice(r.toma(32)?);
    let cuerpo = r.toma(largo)?;
    if r.pos != datos.len() {
        return Err(err("bytes sobrantes tras el cuerpo"));
    }
    Ok(Partes { firmado: &datos[..fin_firmado], origen, mac, cuerpo })
}

/// Contenido completo de un caché para `plan` (cabecera, HMAC y cuerpo).
fn serializar(plan: &Plan, origen: &[u8; 32], clave: &Clave) -> Resultado<Vec<u8>> {
    volcable(plan)?;
    let cuerpo = volcar(plan);
    let mut w = Escritor(Vec::with_capacity(cuerpo.len() + 256));
    w.0.extend_from_slice(MAGIA);
    w.u32(FORMATO);
    w.texto(MOTOR);
    w.0.extend_from_slice(origen);
    w.n(cuerpo.len());
    let mac = hmac(clave, &[&w.0, &cuerpo]);
    w.0.extend_from_slice(&mac);
    w.0.extend_from_slice(&cuerpo);
    Ok(w.0)
}

/// Lee `ruta` con tope de tamaño; `None` si no existe. Rechaza lo que no sea un archivo regular (dispositivos, tuberías,
/// carpetas) sin bloquearse en ellos.
fn leer_acotado(ruta: &Path) -> Resultado<Option<Vec<u8>>> {
    let meta = match std::fs::metadata(ruta) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(err(format!("no se puede inspeccionar el caché: {e}"))),
    };
    if !meta.is_file() {
        return Err(err("el caché no es un archivo regular"));
    }
    if meta.len() > MAX_ARCHIVO {
        return Err(err("el caché pasa del tamaño máximo"));
    }
    let mut op = std::fs::OpenOptions::new();
    op.read(true);
    #[cfg(target_os = "linux")]
    {
        // O_NONBLOCK: si entre la inspección y la apertura el archivo se cambió por una tubería, no se bloquea
        use std::os::unix::fs::OpenOptionsExt;
        op.custom_flags(0o4000);
    }
    let f = op.open(ruta).map_err(|e| err(format!("no se puede abrir el caché: {e}")))?;
    if !f.metadata().map(|m| m.is_file()).unwrap_or(false) {
        return Err(err("el caché no es un archivo regular"));
    }
    let mut datos = Vec::with_capacity(meta.len() as usize);
    f.take(MAX_ARCHIVO + 1).read_to_end(&mut datos).map_err(|e| err(format!("no se puede leer el caché: {e}")))?;
    if datos.len() as u64 > MAX_ARCHIVO {
        return Err(err("el caché pasa del tamaño máximo"));
    }
    Ok(Some(datos))
}

/// 64 bits impredecibles para nombres de temporales y como semilla de la clave: `RandomState` siembra sus claves de
/// SipHash desde el generador del sistema operativo una vez por hilo, así que cada hilo nuevo aporta entropía fresca.
fn azar_u64() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    static CONTADOR: AtomicU64 = AtomicU64::new(0);
    h.write_u64(CONTADOR.fetch_add(1, Ordering::Relaxed));
    h.finish()
}

/// 32 bytes para la clave: SHA-256 de la salida de `RandomState` en varios hilos nuevos (cada uno con claves del
/// generador del sistema), más el reloj, el PID y direcciones (ASLR).
fn azar_clave() -> Clave {
    let mut h = Sha256::new();
    for _ in 0..4 {
        let parte = std::thread::spawn(|| [azar_u64(), azar_u64()]).join().unwrap_or([0, 0]);
        h.update(parte[0].to_le_bytes());
        h.update(parte[1].to_le_bytes());
    }
    let reloj = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    h.update(reloj.to_le_bytes());
    h.update(std::process::id().to_le_bytes());
    h.update((&h as *const _ as usize).to_le_bytes());
    h.finalize().into()
}

/// Carpeta privada del usuario para el motor: `%LOCALAPPDATA%\Tesela` en Windows (con ACL solo del usuario por
/// defecto) y `$XDG_CACHE_HOME/tesela` o `~/.cache/tesela` en Unix (se crea con permisos 0700). `None` si el
/// entorno no la define con una ruta absoluta.
pub fn carpeta_privada() -> Option<PathBuf> {
    let abs = |v: Option<std::ffi::OsString>| v.map(PathBuf::from).filter(|p| p.is_absolute());
    if cfg!(windows) {
        abs(std::env::var_os("LOCALAPPDATA")).map(|d| d.join("Tesela"))
    } else {
        abs(std::env::var_os("XDG_CACHE_HOME"))
            .or_else(|| abs(std::env::var_os("HOME")).map(|h| h.join(".cache")))
            .map(|d| d.join("tesela"))
    }
}

/// Carpeta del caché de planes por defecto: `carpeta_privada()/planes`.
pub fn carpeta_cache_por_defecto() -> Option<PathBuf> {
    carpeta_privada().map(|d| d.join("planes"))
}

fn crear_carpeta_privada(d: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(d)
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(d)
    }
}

/// Crea `ruta` con `contenido` solo si no existe (nunca sigue un enlace ni pisa un archivo ajeno), con permisos 0600 en
/// Unix. Si otro proceso la creó antes, se queda la suya (quien llama la vuelve a leer).
fn crear_sin_pisar(ruta: &Path, contenido: &[u8]) -> std::io::Result<()> {
    let tmp = ruta.with_file_name(format!("{}.tmp-{}-{:016x}", ruta.file_name().and_then(|n| n.to_str()).unwrap_or("x"), std::process::id(), azar_u64()));
    escribir_nuevo(&tmp, contenido)?;
    // enlace duro: atómico y falla si el destino ya existe; así nadie lee nunca una clave a medio escribir
    let r = std::fs::hard_link(&tmp, ruta);
    let _ = std::fs::remove_file(&tmp);
    match r {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(e) => Err(e),
    }
}

/// Crea un archivo nuevo para escribir (falla si ya existe, también si es un enlace colgante); 0600 en Unix.
fn crear_nuevo(ruta: &Path) -> std::io::Result<std::fs::File> {
    let mut op = std::fs::OpenOptions::new();
    op.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        op.mode(0o600);
    }
    op.open(ruta)
}

/// Escribe un archivo nuevo (ver `crear_nuevo`). Si algo falla a medias, lo borra.
fn escribir_nuevo(ruta: &Path, contenido: &[u8]) -> std::io::Result<()> {
    let mut f = crear_nuevo(ruta)?;
    let r = f.write_all(contenido).and_then(|_| f.flush());
    drop(f);
    if r.is_err() {
        let _ = std::fs::remove_file(ruta);
    }
    r
}

/// Lee una clave existente: archivo regular de 32 bytes y, en Unix, sin permisos para el grupo ni para otros.
fn leer_clave(ruta: &Path) -> Result<Clave, String> {
    let meta = std::fs::symlink_metadata(ruta).map_err(|e| format!("clave: {e}"))?;
    if !meta.is_file() {
        return Err("la clave del caché no es un archivo regular".into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o077 != 0 {
            return Err("la clave del caché es legible por otros usuarios".into());
        }
    }
    // con tope (una clave de 32 bytes no necesita más) y en una sola apertura: `fs::read` leía lo que hubiera
    let v = nucleo::archivo::leer_acotado(ruta, 64).map_err(|e| format!("clave: {e}"))?;
    v.as_slice().try_into().map_err(|_| "la clave del caché no tiene 32 bytes".to_string())
}

/// Clave del HMAC de los cachés de este usuario, en `dir` (se crea la primera vez, con azar del sistema).
pub fn clave_en(dir: &Path) -> Result<Clave, String> {
    let ruta = dir.join(ARCHIVO_CLAVE);
    match leer_clave(&ruta) {
        Ok(k) => return Ok(k),
        Err(e) if ruta.exists() || std::fs::symlink_metadata(&ruta).is_ok() => return Err(e),
        Err(_) => {}
    }
    crear_carpeta_privada(dir).map_err(|e| format!("carpeta de la clave: {e}"))?;
    crear_sin_pisar(&ruta, &azar_clave()).map_err(|e| format!("crear la clave: {e}"))?;
    leer_clave(&ruta)
}

/// Clave del HMAC de este usuario (en `carpeta_privada()`), leída una vez por proceso.
pub fn clave_local() -> Result<Clave, String> {
    static CLAVE: OnceLock<Result<Clave, String>> = OnceLock::new();
    CLAVE
        .get_or_init(|| {
            let dir = carpeta_privada().ok_or("sin carpeta privada del usuario (LOCALAPPDATA o HOME)")?;
            clave_en(&dir)
        })
        .clone()
}

static TEMPORALES: AtomicU64 = AtomicU64::new(0);

/// Escritura atómica del caché: temporal con nombre único creado en exclusiva, y renombrado encima del destino. Un lector
/// ve el archivo viejo o el nuevo entero, nunca uno a medias; dos escritores no comparten temporal. Si algo falla, no
/// queda temporal. `contenido` se calcula después de crear el temporal: una carpeta sin permiso de escritura no paga
/// serializar y firmar 8 MB en cada arranque. Se escribe por el MISMO descriptor que creó el temporal en exclusiva:
/// reabrirlo por su nombre seguiría un enlace que otro usuario con escritura en la carpeta plantara en esa ventana (la
/// de serializar y firmar, decenas de ms) y truncaría el archivo al que apunta.
fn guardar(ruta: &Path, contenido: impl FnOnce() -> Option<Vec<u8>>) -> std::io::Result<()> {
    if let Some(d) = ruta.parent().filter(|d| !d.as_os_str().is_empty()) {
        crear_carpeta_privada(d)?;
    }
    let nombre = ruta.file_name().and_then(|n| n.to_str()).unwrap_or("plan");
    let tmp = ruta.with_file_name(format!("{nombre}.tmp-{}-{}-{:016x}", std::process::id(), TEMPORALES.fetch_add(1, Ordering::Relaxed), azar_u64()));
    let mut f = crear_nuevo(&tmp)?;
    let Some(c) = contenido() else {
        drop(f);
        let _ = std::fs::remove_file(&tmp);
        return Ok(());
    };
    let r = f.write_all(&c).and_then(|_| f.flush());
    drop(f);
    if let Err(e) = r {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, ruta) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    limpiar_temporales(ruta, nombre);
    Ok(())
}

/// Borra temporales de este caché con más de una hora (los de un proceso que murió entre escribir y renombrar).
fn limpiar_temporales(ruta: &Path, nombre: &str) {
    let Some(dir) = ruta.parent() else { return };
    let Ok(rd) = std::fs::read_dir(if dir.as_os_str().is_empty() { Path::new(".") } else { dir }) else { return };
    let prefijo = format!("{nombre}.tmp-");
    for e in rd.flatten().take(10_000) {
        let viejo = e
            .metadata()
            .ok()
            .filter(|m| m.is_file())
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|d| d.as_secs() > 3600);
        if viejo && e.file_name().to_str().is_some_and(|n| n.starts_with(&prefijo)) {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

/// Como `compilar`, con caché en `ruta` firmado con la clave del usuario (`clave_local`). Sin carpeta privada para la
/// clave, compila sin caché (`Origen::Desactivado`).
pub fn compilar_con_cache(bytes: &[u8], ruta: &Path) -> Resultado<(Plan, Origen)> {
    match clave_local() {
        Ok(k) => compilar_con_cache_y_clave(bytes, ruta, &k),
        Err(m) => Ok((crate::compilar(bytes)?, Origen::Desactivado(m))),
    }
}

/// Como `compilar_con_cache`, con una clave explícita. Mientras se lee y se valida el caché, en otros dos hilos se
/// calculan el sha256 del .onnx y el HMAC; el plan cargado solo se usa si ambos coinciden. Un caché ausente, viejo,
/// manipulado o dañado nunca es un error: se compila y se reescribe (si la escritura falla, se ignora).
pub fn compilar_con_cache_y_clave(bytes: &[u8], ruta: &Path, clave: &Clave) -> Resultado<(Plan, Origen)> {
    let (hash, cargado) = std::thread::scope(|sc| {
        let h = sc.spawn(|| sha(bytes));
        let cargado = match leer_acotado(ruta) {
            Ok(None) => None,
            Err(e) => Some(Err(e)),
            Ok(Some(datos)) => Some(partes(&datos).and_then(|p| {
                std::thread::scope(|s2| {
                    let mac = s2.spawn(|| iguales(&hmac(clave, &[p.firmado, p.cuerpo]), &p.mac));
                    // el cuerpo se valida a la vez que el HMAC: el lector está hecho para entradas hostiles
                    let plan = leer_plan(p.cuerpo);
                    match mac.join() {
                        Ok(true) => plan.map(|pl| (p.origen, pl)),
                        _ => Err(err("HMAC distinto (caché manipulado, de otro usuario o dañado)")),
                    }
                })
            })),
        };
        (h.join().map_err(|_| err("pánico al calcular el sha256")), cargado)
    });
    let hash = hash?;
    let motivo = match cargado {
        Some(Ok((origen, plan))) if iguales(&origen, &hash) => return Ok((plan, Origen::Acierto)),
        Some(Ok(_)) => Some("el .onnx de origen cambió (sha256 distinto)".to_string()),
        Some(Err(e)) => Some(format!("{e:?}")),
        None => None,
    };
    let plan = crate::compilar(bytes)?;
    let _ = guardar(ruta, || serializar(&plan, &hash, clave).ok());
    Ok((plan, motivo.map(Origen::Descartado).unwrap_or(Origen::Fallo)))
}

/// Contenido del caché que escribiría `compilar_con_cache_y_clave` para estos bytes (pruebas y fuzzer).
pub fn contenido_cache(bytes: &[u8], clave: &Clave) -> Resultado<Vec<u8>> {
    serializar(&crate::compilar(bytes)?, &sha(bytes), clave)
}

/// Cuerpo de un plan (sin cabecera): semilla del fuzzer y pruebas de la validación.
pub fn cuerpo_de(plan: &Plan) -> Resultado<Vec<u8>> {
    volcable(plan)?;
    Ok(volcar(plan))
}

/// Re-firma `datos` (un caché quizá alterado) con `clave` si la cabecera se puede leer: simula a quien tiene la clave y
/// cambia el cuerpo, para probar que la validación estructural aguanta sola.
pub fn refirmar(datos: &mut [u8], clave: &Clave) -> bool {
    let Ok(p) = partes(datos) else { return false };
    let (n_firmado, n_cuerpo) = (p.firmado.len(), p.cuerpo.len());
    let mac = hmac(clave, &[p.firmado, p.cuerpo]);
    let ini = n_firmado;
    if datos.len() < ini + 32 + n_cuerpo {
        return false;
    }
    datos[ini..ini + 32].copy_from_slice(&mac);
    true
}

/// Geometría y parámetros de una capa sintética (pesos pequeños y distintos).
fn capa(w: &mut Escritor, cin: usize, cout: usize, k: usize, s: usize, p: usize, cpg: usize, act: u8) {
    w.geom(&Geom { cin, cout, kh: k, kw: k, sh: s, sw: s, pt: p, pl: p, pb: p, pr: p });
    let n = cout * cpg * k * k;
    w.f32s(&(0..n).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.05).collect::<Vec<_>>());
    w.opt_f32s(Some(&(0..cout).map(|i| i as f32 * 0.01).collect::<Vec<_>>()));
    w.opt_f32s(None);
    w.opt_f32s(None);
    match act {
        3 => {
            w.u8(3);
            w.f32(0.2);
            w.f32(0.5);
        }
        a => w.u8(a.min(5)),
    }
    w.u8(0);
}

/// Cuerpo de un plan sintético pequeño (~12 KB) que usa los 11 tipos de paso (alto 48, 20 clases, 10 valores): semilla
/// del fuzzer y base de las pruebas de mutación.
pub fn cuerpo_sintetico() -> Vec<u8> {
    let mut w = Escritor(Vec::new());
    let (n_vid, clases, alto) = (10usize, 20usize, 48usize);
    let v16 = |x: f32| vec![x; 16];
    w.n(n_vid);
    w.n(clases);
    w.n(alto);
    w.n(14);
    // 0: conv de la entrada 3->16 3x3 s2 (NCHW) -> v0 [16, 24]
    w.u8(0);
    w.geom(&Geom { cin: 3, cout: 16, kh: 3, kw: 3, sh: 2, sw: 2, pt: 1, pl: 1, pb: 1, pr: 1 });
    w.u8(1);
    let mut t = Escritor(Vec::new());
    capa(&mut t, 3, 16, 3, 2, 1, 3, 2);
    w.0.extend_from_slice(&t.0[80..]);
    w.par(None);
    w.ent(Ent::Entrada);
    w.n(0);
    w.opt_n(None);
    w.texto("conv0");
    // 1: depthwise v0 -> v1
    w.u8(1);
    capa(&mut w, 16, 16, 3, 1, 1, 1, 1);
    w.n(0);
    w.n(1);
    w.texto("dw");
    // 2: swish v1
    w.u8(3);
    w.n(1);
    // 3: gap v1 -> v2
    w.u8(4);
    w.n(1);
    w.n(2);
    w.par(None);
    // 4: conv v2 -> v3 (16->16 1x1, hardsigmoid): compuerta SE
    w.u8(0);
    let mut t = Escritor(Vec::new());
    capa(&mut t, 16, 16, 1, 1, 0, 16, 3);
    w.0.extend_from_slice(&t.0[..80]);
    w.u8(0);
    w.0.extend_from_slice(&t.0[80..]);
    w.par(None);
    w.ent(Ent::V(2));
    w.n(3);
    w.opt_n(None);
    w.texto("se");
    // 5: escala SE de v1 con v3
    w.u8(6);
    w.n(1);
    w.n(3);
    w.f32s(&v16(1.0));
    w.f32s(&v16(0.0));
    // 6: afín suelto sobre v1
    w.u8(2);
    w.n(1);
    w.f32s(&v16(0.9));
    w.f32s(&v16(0.1));
    // 7: concat v1, v0 -> v4 [32, 24]
    w.u8(7);
    w.n(1);
    w.n(0);
    w.n(4);
    // 8: conv v4 -> v5 (32->48 1x1) con afín posterior
    w.u8(0);
    let mut t = Escritor(Vec::new());
    capa(&mut t, 32, 48, 1, 1, 0, 32, 0);
    w.0.extend_from_slice(&t.0[..80]);
    w.u8(0);
    w.0.extend_from_slice(&t.0[80..]);
    w.par(Some((&vec![1.0; 48], &vec![0.0; 48])));
    w.ent(Ent::V(4));
    w.n(5);
    w.opt_n(None);
    w.texto("qkv");
    // 9: avgpool v5 -> v6, ventana (24, 2) -> alto 1
    w.u8(5);
    w.n(5);
    w.n(6);
    for v in [24, 2, 24, 2] {
        w.n(v);
    }
    w.par(None);
    // 10: atención v6 -> v7 (1 cabeza de 16)
    w.u8(9);
    w.n(6);
    w.n(7);
    w.n(1);
    w.n(16);
    w.f32(0.25);
    // 11: layernorm v7 -> v8
    w.u8(8);
    w.n(7);
    w.n(8);
    w.f32s(&v16(1.0));
    w.f32s(&v16(0.0));
    w.f32(1e-5);
    w.n(16);
    // 12: conv v8 -> v9 (16->20 1x1)
    w.u8(0);
    let mut t = Escritor(Vec::new());
    capa(&mut t, 16, 20, 1, 1, 0, 16, 0);
    w.0.extend_from_slice(&t.0[..80]);
    w.u8(0);
    w.0.extend_from_slice(&t.0[80..]);
    w.par(None);
    w.ent(Ent::V(8));
    w.n(9);
    w.opt_n(None);
    w.texto("cabeza");
    // 13: salida
    w.u8(10);
    w.n(9);
    w.n(clases);
    w.0
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn suma_distingue_cambios_y_largos() {
        let a = vec![7u8; 1000];
        let mut b = a.clone();
        b[500] ^= 1;
        assert_ne!(suma(&a), suma(&b));
        assert_ne!(suma(&a), suma(&a[..999]));
        assert_eq!(suma(&a), suma(&a.clone()));
    }

    #[test]
    fn hmac_coincide_con_rfc4231() {
        // RFC 4231, caso 2 adaptado a clave de 32 bytes: se comprueba contra la definición con relleno a 64
        let clave = [0x0bu8; 32];
        let m = hmac(&clave, &[b"Hi ", b"There"]);
        let mut k = [0u8; 64];
        k[..32].copy_from_slice(&clave);
        let interno = Sha256::new().chain_update(k.map(|b| b ^ 0x36)).chain_update(b"Hi There").finalize();
        let esperado: [u8; 32] = Sha256::new().chain_update(k.map(|b| b ^ 0x5c)).chain_update(interno).finalize().into();
        assert_eq!(m, esperado);
        assert_ne!(hmac(&[0x0c; 32], &[b"Hi There"]), m);
    }

    #[test]
    fn lector_rechaza_basura_sin_panico() {
        for n in 0..64 {
            let b: Vec<u8> = (0..n).map(|i| (i * 37 + 11) as u8).collect();
            assert!(leer_plan(&b).is_err());
        }
        let mut gordo = vec![0xFFu8; 300];
        gordo[0] = 1;
        assert!(leer_plan(&gordo).is_err());
    }

    /// Corre `plan` en varios anchos; `Err` si algo entró en pánico.
    fn correr_anchos(plan: &Plan) -> Result<usize, String> {
        let mut ok = 0;
        for w in [8usize, 9, 33, 64] {
            let x: Vec<f32> = (0..3 * plan.alto * w).map(|i| ((i * 31 % 255) as f32 / 255.0 - 0.5) * 2.0).collect();
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut tr = crate::Trabajador::nuevo(plan);
                plan.correr(&mut tr, &x, w).map(|p| p.len()).is_ok()
            }));
            match r {
                Ok(true) => ok += 1,
                Ok(false) => {}
                Err(_) => return Err(format!("pánico al correr w={w}")),
            }
        }
        Ok(ok)
    }

    #[test]
    fn el_plan_sintetico_es_valido_y_corre() {
        let c = cuerpo_sintetico();
        let plan = leer_plan(&c).expect("el cuerpo sintético debe ser válido");
        assert_eq!(correr_anchos(&plan), Ok(4));
        // volcar lo que se leyó da los mismos bytes
        assert_eq!(volcar(&plan), c);
    }

    /// Ataque con la clave (o sin HMAC): cada posición del cuerpo recibe valores de borde como u64 y como byte. Nada
    /// puede entrar en pánico ni al leer ni al correr el plan aceptado.
    #[test]
    fn cuerpo_mutado_en_cada_posicion_no_panica() {
        let base = cuerpo_sintetico();
        let valores: [u64; 9] = [0, 1, 2, 15, 16, 17, 1 << 31, u32::MAX as u64, u64::MAX];
        let (mut aceptados, mut corridos, mut rechazados) = (0usize, 0usize, 0usize);
        let mut probar = |m: &[u8]| {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| leer_plan(m)));
            match r {
                Err(_) => panic!("pánico al leer un cuerpo mutado"),
                Ok(Err(_)) => rechazados += 1,
                Ok(Ok(plan)) => {
                    aceptados += 1;
                    corridos += correr_anchos(&plan).expect("pánico al correr un plan aceptado");
                }
            }
        };
        for pos in 0..base.len() {
            for v in valores {
                let mut m = base.clone();
                let fin = (pos + 8).min(m.len());
                m[pos..fin].copy_from_slice(&v.to_le_bytes()[..fin - pos]);
                probar(&m);
            }
            for b in [0x00u8, 0x7F, 0x80, 0xFF] {
                let mut m = base.clone();
                m[pos] = b;
                probar(&m);
            }
        }
        // cortes e inserciones
        for corte in (0..base.len()).step_by(7) {
            probar(&base[..corte]);
            let mut m = base.clone();
            m.insert(corte, 1);
            probar(&m);
        }
        eprintln!("mutaciones: {aceptados} aceptadas ({corridos} corridas sin error), {rechazados} rechazadas");
        assert!(rechazados > 1000 && aceptados > 1000, "{aceptados} / {rechazados}");
    }

    #[test]
    fn un_temporal_existente_no_se_pisa() {
        let d = std::env::temp_dir().join(format!("tesela_cache_tmp_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let r = d.join("x.bin");
        std::fs::write(&r, b"ajeno").unwrap();
        assert!(escribir_nuevo(&r, b"nuevo").is_err());
        assert_eq!(std::fs::read(&r).unwrap(), b"ajeno");
        // la clave: se crea una vez, se reutiliza, y una clave de largo inválido no se pisa
        let k1 = clave_en(&d).unwrap();
        assert_eq!(clave_en(&d).unwrap(), k1);
        let otra = d.join("otra");
        std::fs::create_dir_all(&otra).unwrap();
        std::fs::write(otra.join(ARCHIVO_CLAVE), b"corta").unwrap();
        assert!(clave_en(&otra).is_err());
        assert_eq!(std::fs::read(otra.join(ARCHIVO_CLAVE)).unwrap(), b"corta");
        // creación concurrente: todos ven la misma clave
        let tercera = d.join("tercera");
        let claves: Vec<Clave> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..8).map(|_| s.spawn(|| clave_en(&tercera).unwrap())).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(claves.iter().all(|k| *k == claves[0]));
        assert_ne!(claves[0], k1);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn guardar_solo_serializa_si_puede_escribir() {
        let d = std::env::temp_dir().join(format!("tesela_cache_guardar_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        // la carpeta del caché es un archivo: falla antes de serializar
        let estorbo = d.join("estorbo");
        std::fs::write(&estorbo, b"x").unwrap();
        let mut llamado = false;
        assert!(guardar(&estorbo.join("p.mpc"), || {
            llamado = true;
            Some(vec![1])
        })
        .is_err());
        assert!(!llamado);
        // sin contenido no queda ni temporal ni destino
        let r = d.join("p.mpc");
        guardar(&r, || None).unwrap();
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 1);
        // con contenido queda exactamente el destino
        guardar(&r, || Some(b"plan".to_vec())).unwrap();
        assert_eq!(std::fs::read(&r).unwrap(), b"plan");
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 2);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// mientras se serializa y firma (la ventana entre crear el temporal y escribirlo), otro usuario con escritura en
    /// la carpeta borra el temporal y pone en su lugar un enlace a un archivo de la víctima. La escritura no lo sigue.
    #[test]
    fn el_temporal_cambiado_por_un_enlace_no_se_sigue() {
        let d = std::env::temp_dir().join(format!("tesela_cache_toctou_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let victima = d.join("victima.txt");
        std::fs::write(&victima, b"INTACTA").unwrap();
        let r = d.join("p.mpc");
        let mut plantados = 0;
        let _ = guardar(&r, || {
            for e in std::fs::read_dir(&d).unwrap().flatten() {
                if e.file_name().to_string_lossy().starts_with("p.mpc.tmp-") {
                    // el atacante: quita el temporal y deja un enlace duro (en Windows no pide privilegios) a la víctima
                    std::fs::remove_file(e.path()).unwrap();
                    std::fs::hard_link(&victima, e.path()).unwrap();
                    plantados += 1;
                }
            }
            Some(b"CONTENIDO DEL CACHE".to_vec())
        });
        assert_eq!(plantados, 1, "el ataque no se pudo montar");
        assert_eq!(std::fs::read(&victima).unwrap(), b"INTACTA", "la escritura del caché siguió el enlace y pisó la víctima");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn el_motor_lleva_la_huella_de_las_fuentes() {
        assert!(MOTOR.len() > "rapido ".len() + 30, "{MOTOR}");
        assert!(MOTOR.split(' ').nth(2).is_some_and(|h| h.len() == 32 && h.chars().all(|c| c.is_ascii_hexdigit())));
    }
}
