//! Plan ejecutable: lista de pasos fundidos, asignación de búferes y ejecución con scratch por trabajador.

use std::time::Instant;

use nucleo::{ErrorMotor, Resultado};
use rutinas::{ConvDensa, Depthwise, tam_c16};

use crate::kernels;

pub type Vid = usize;

#[derive(Clone, Copy, Debug)]
pub enum Ent {
    Entrada,
    V(Vid),
}

pub enum Paso {
    Conv { c: ConvDensa, ent: Ent, sal: Vid, res: Option<Vid>, desc: String },
    Dw { c: Depthwise, ent: Vid, sal: Vid, desc: String },
    /// En sitio: `x*a + b` por canal.
    Afin { v: Vid, a: Vec<f32>, b: Vec<f32> },
    Swish { v: Vid },
    /// `post`: afín por canal (`a`, `b`) aplicado a la salida (absorbe el `Afin` que la sigue).
    Gap { ent: Vid, sal: Vid, post: Option<(Vec<f32>, Vec<f32>)> },
    AvgPool { ent: Vid, sal: Vid, k: (usize, usize), s: (usize, usize), post: Option<(Vec<f32>, Vec<f32>)> },
    /// En sitio: `x <- x*(a*s) + b*s` (compuerta del bloque SE y el afín perezoso que le precede).
    EscalaSe { x: Vid, s: Vid, a: Vec<f32>, b: Vec<f32> },
    Concat { a: Vid, b: Vid, sal: Vid },
    LayerNorm { ent: Vid, sal: Vid, gamma: Vec<f32>, beta: Vec<f32>, eps: f32, c: usize },
    Atencion { ent: Vid, sal: Vid, heads: usize, dim: usize, escala: f32 },
    Salida { ent: Vid, clases: usize },
}

impl Paso {
    fn lee(&self) -> Vec<Vid> {
        match self {
            Paso::Conv { ent, res, .. } => {
                let mut v = Vec::new();
                if let Ent::V(x) = ent {
                    v.push(*x);
                }
                v.extend(res.iter().copied());
                v
            }
            Paso::Dw { ent, .. } | Paso::Gap { ent, .. } | Paso::AvgPool { ent, .. } | Paso::LayerNorm { ent, .. } | Paso::Atencion { ent, .. } | Paso::Salida { ent, .. } => vec![*ent],
            Paso::Afin { v, .. } | Paso::Swish { v } => vec![*v],
            Paso::EscalaSe { x, s, .. } => vec![*x, *s],
            Paso::Concat { a, b, .. } => vec![*a, *b],
        }
    }

    fn define(&self) -> Option<Vid> {
        match self {
            Paso::Conv { sal, .. } | Paso::Dw { sal, .. } | Paso::Gap { sal, .. } | Paso::AvgPool { sal, .. } | Paso::Concat { sal, .. } | Paso::LayerNorm { sal, .. } | Paso::Atencion { sal, .. } => Some(*sal),
            _ => None,
        }
    }

    pub fn nombre(&self) -> String {
        match self {
            Paso::Conv { desc, .. } | Paso::Dw { desc, .. } => desc.clone(),
            Paso::Afin { .. } => "afin".into(),
            Paso::Swish { .. } => "swish".into(),
            Paso::Gap { .. } => "gap".into(),
            Paso::AvgPool { .. } => "avgpool".into(),
            Paso::EscalaSe { .. } => "se_escala".into(),
            Paso::Concat { .. } => "concat".into(),
            Paso::LayerNorm { .. } => "layernorm".into(),
            Paso::Atencion { .. } => "atencion".into(),
            Paso::Salida { .. } => "softmax".into(),
        }
    }
}

/// Etapa de un tramo en profundidad: `(entrada, salida, es_dw)` si el paso se puede correr por teselas de columnas: un
/// depthwise 5x5 o 7x7 de paso horizontal 1 (vertical 1 o 2) con relleno simétrico, o una 1x1 de paso 1 sin residual ni INT8.
fn etapa(p: &Paso) -> Option<(Vid, Vid, bool)> {
    match p {
        Paso::Dw { c, ent, sal, .. } => {
            let g = c.geom();
            let k = g.kw;
            let ok = matches!(k, 5 | 7) && g.kh == k && matches!(g.sh, 1 | 2) && g.sw == 1 && g.pl == (k - 1) / 2 && g.pr == g.pl && g.pt == g.pl && g.pb == g.pl && g.cin == g.cout;
            ok.then_some((*ent, *sal, true))
        }
        Paso::Conv { c, ent: Ent::V(e), sal, res: None, .. } => {
            let g = c.geom();
            let ok = g.kh == 1 && g.kw == 1 && g.sh == 1 && g.sw == 1 && g.pt + g.pl + g.pb + g.pr == 0 && c.dilatacion() == (1, 1) && !c.es_int8() && c.formato() == rutinas::Formato::Nchwc16;
            ok.then_some((*e, *sal, false))
        }
        _ => None,
    }
}

/// Canales de entrada y salida de una etapa (ya validada por `etapa`).
fn canales(p: &Paso) -> (usize, usize) {
    match p {
        Paso::Dw { c, .. } => (c.geom().cin, c.geom().cout),
        Paso::Conv { c, .. } => (c.geom().cin, c.geom().cout),
        _ => (0, 0),
    }
}

/// Busca tramos de pasos consecutivos (depthwise 5x5/7x7 y 1x1) con al menos un depthwise y dos pasos, cada valor intermedio leído
/// solo por el paso siguiente (así no hace falta materializarlo). Solo entran los pasos de `desde..hasta`. Un valor que lee más de
/// un paso (el de los bloques SE: gap, escala y la 1x1 siguiente) corta el tramo: se materializa entero.
fn detectar_profundos(pasos: &[Paso], n_vid: usize, desde: usize, hasta: usize) -> Vec<Profundo> {
    let mut lectores = vec![0usize; n_vid];
    for p in pasos {
        let mut vistos = Vec::new();
        for v in p.lee() {
            if !vistos.contains(&v) {
                vistos.push(v);
                lectores[v] += 1;
            }
        }
    }
    let hasta = hasta.min(pasos.len());
    let mut out = Vec::new();
    let mut i = desde;
    while i < hasta {
        let Some((ent, mut sal, mut hay_dw)) = etapa(&pasos[i]).map(|(e, s, d)| (e, s, d)) else {
            i += 1;
            continue;
        };
        let (cin0, mut cout) = canales(&pasos[i]);
        let mut nb_max = rutinas::bloques(cin0).max(rutinas::bloques(cout));
        let mut j = i + 1;
        while j < hasta && lectores[sal] == 1 {
            match etapa(&pasos[j]) {
                Some((e2, s2, d2)) if e2 == sal && canales(&pasos[j]).0 == cout => {
                    hay_dw |= d2;
                    cout = canales(&pasos[j]).1;
                    nb_max = nb_max.max(rutinas::bloques(cout));
                    sal = s2;
                    j += 1;
                }
                _ => break,
            }
        }
        if j - i >= 2 && hay_dw {
            out.push(Profundo { ini: i, fin: j, ent, sal, nb_max, escala: None });
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

/// Copia `n` columnas (todas las filas y bloques) de un tensor c16 `[nb][h][sw][16]` a otro `[nb][h][dw][16]`.
fn copiar_cols(dst: &mut [f32], dw: usize, d0: usize, src: &[f32], sw: usize, s0: usize, n: usize, nb: usize, h: usize) {
    for fila in 0..nb * h {
        let (d, s) = ((fila * dw + d0) * 16, (fila * sw + s0) * 16);
        dst[d..d + n * 16].copy_from_slice(&src[s..s + n * 16]);
    }
}

/// Plan compilado (inmutable): se comparte entre trabajadores.
pub struct Plan {
    pub(crate) pasos: Vec<Paso>,
    pub(crate) buf_de: Vec<usize>,
    pub(crate) n_bufs: usize,
    pub(crate) n_vid: usize,
    pub(crate) clases: usize,
    /// Alto fijo de la entrada (48 en el rec; 80 en el clasificador de orientación de línea).
    pub(crate) alto: usize,
    /// Tramos que pueden correr en profundidad y su configuración.
    profundos: Vec<Profundo>,
    /// Por paso: el tramo en profundidad al que pertenece, si alguno.
    prof_de: Vec<Option<usize>>,
    /// Por paso: el tramo que absorbe este `EscalaSe` (la escala se aplica al leer la entrada del tramo).
    escala_de: Vec<Option<usize>>,
    prof: ConfigProf,
}

/// Cuándo y con qué tesela corren los tramos en profundidad.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConfigProf {
    /// Ancho de línea (px de entrada) desde el cual corren en profundidad; `usize::MAX` = nunca.
    pub ancho_min: usize,
    /// Columnas por tesela.
    pub tesela: usize,
}

/// Ancho de línea (px) desde el cual el tramo corre en profundidad cuando hay trabajadores de sobra (A/B).
pub const PROF_ANCHO_MIN: usize = 1000;
/// Trabajadores simultáneos desde los cuales la profundidad gana con el ancho de `PROF_ANCHO_MIN`: con pocos, la memoria no
/// es el cuello y las copias del acarreo cuestan más de lo que ahorran.
pub const PROF_TRABAJADORES_MIN: usize = 6;
/// Con 4 o 5 trabajadores solo ganan las líneas muy anchas (empate hasta 1250 px, x1.27 a 2500).
pub const PROF_TRABAJADORES_POCOS: usize = 4;
pub const PROF_ANCHO_POCOS: usize = 2000;
/// Columnas por tesela en la etapa de 240 canales.
pub const PROF_TESELA: usize = 16;

impl ConfigProf {
    const NUNCA: usize = usize::MAX;

    /// Lo que pide el entorno: `TESELA_PROFUNDIDAD` = `off`/`0` (nunca) o el ancho mínimo en px; `TESELA_PROF_TC` = columnas
    /// por tesela (8 a 256). `None` en `ancho_min` si no se pidió nada.
    fn pedido() -> (Option<usize>, usize) {
        let num = |v: &str| v.trim().parse::<usize>().ok();
        let ancho = match entorno::var("PROFUNDIDAD") {
            Ok(v) if matches!(v.trim().to_ascii_lowercase().as_str(), "off" | "no" | "0") => Some(Self::NUNCA),
            Ok(v) => num(&v),
            Err(_) => None,
        };
        let tesela = entorno::var("PROF_TC").ok().and_then(|v| num(&v)).unwrap_or(PROF_TESELA).clamp(8, 256);
        (ancho, tesela)
    }

    /// Sin pedir nada, apagada (un plan suelto no sabe cuántos hilos lo comparten); el entorno la enciende.
    pub fn de_entorno() -> ConfigProf {
        let (ancho, tesela) = Self::pedido();
        ConfigProf { ancho_min: ancho.unwrap_or(Self::NUNCA), tesela }
    }

    /// Para un motor con `n` trabajadores simultáneos (el entorno manda si se pidió): 6 o más, desde `PROF_ANCHO_MIN`; 4 o 5,
    /// solo desde `PROF_ANCHO_POCOS`; menos, apagada.
    pub fn para_trabajadores(n: usize) -> ConfigProf {
        let (ancho, tesela) = Self::pedido();
        ConfigProf { ancho_min: ancho.unwrap_or(match n {
                n if n >= PROF_TRABAJADORES_MIN => PROF_ANCHO_MIN,
                n if n >= PROF_TRABAJADORES_POCOS => PROF_ANCHO_POCOS,
                _ => Self::NUNCA,
            }), tesela }
    }
}

/// Tramo de pasos consecutivos (depthwise 5x5/7x7 y 1x1) encadenables por teselas de columnas con acarreo (13-21, 26-27 y 32-36 del rec).
struct Profundo {
    ini: usize,
    fin: usize,
    ent: Vid,
    sal: Vid,
    /// Mayor número de bloques de 16 canales de cualquier tensor del tramo.
    nb_max: usize,
    /// Paso `EscalaSe` que precede al tramo y lo aplica este al leer su entrada (la 1x1 inicial): ahorra una pasada por el tensor.
    escala: Option<usize>,
}

pub(crate) const ALTO_REC: usize = 48;

/// Búfer de f32 alineado a 64 B, con `Default` (permite sacarlo del trabajador sin reservar).
#[derive(Default)]
struct Buf {
    raw: Vec<f32>,
    ini: usize,
    n: usize,
}

impl Buf {
    /// reserva falible (el ancho de la línea decide el tamaño; una que no cabe es un error de esa línea).
    fn ceros(n: usize) -> Resultado<Buf> {
        let raw = rutinas::memoria::ceros::<f32>(n.saturating_add(16)).map_err(sin_memoria)?;
        let ini = ((64 - (raw.as_ptr() as usize % 64)) % 64) / 4;
        Ok(Buf { raw, ini, n })
    }
    fn como_ref(&self) -> &[f32] {
        &self.raw[self.ini..self.ini + self.n]
    }
    fn como_mut(&mut self) -> &mut [f32] {
        &mut self.raw[self.ini..self.ini + self.n]
    }
}

/// Scratch de un trabajador: se reserva una vez y se reutiliza entre líneas.
pub struct Trabajador {
    bufs: Vec<Buf>,
    formas: Vec<[usize; 3]>,
    aux: Vec<f32>,
    /// Scratch de las teselas de los tramos en profundidad.
    prof: Buf,
    salida: Vec<f32>,
    t_salida: usize,
    /// Segundos por paso de la última corrida con perfil.
    pub perfil: Vec<f64>,
    /// FLOP por paso de la última corrida con perfil.
    pub flops: Vec<f64>,
}

impl Trabajador {
    /// Banco de aislamiento: lo que queda de la línea anterior no se puede leer.
    #[cfg(feature = "veneno")]
    fn envenenar(&mut self) {
        for b in self.bufs.iter_mut().chain([&mut self.prof]) {
            entorno::veneno::rociar_f32(&mut b.raw);
        }
        entorno::veneno::rociar_f32(&mut self.aux);
        entorno::veneno::rociar_f32(&mut self.salida);
    }

    /// Sabotaje 4 del banco: la salida depende del final de un búfer de activación, que esta línea pudo no escribir.
    #[cfg(feature = "veneno")]
    fn sabotear(&mut self) {
        if entorno::veneno::sabotaje() == 4
            && let (Some(&x), Some(s)) = (self.bufs.iter().rev().find_map(|b| b.raw.last()), self.salida.first_mut())
        {
            *s += x * 1e-3;
        }
    }

    pub fn nuevo(plan: &Plan) -> Trabajador {
        Trabajador {
            bufs: (0..plan.n_bufs).map(|_| Buf::default()).collect(),
            formas: vec![[0; 3]; plan.n_vid],
            aux: Vec::new(),
            prof: Buf::default(),
            salida: Vec::new(),
            t_salida: 0,
            perfil: Vec::new(),
            flops: Vec::new(),
        }
    }

    /// Bytes que retiene este trabajador (búferes de activación, auxiliar y salida).
    pub fn bytes(&self) -> usize {
        4 * (self.bufs.iter().map(|b| b.raw.len()).sum::<usize>() + self.prof.raw.len() + self.aux.len() + self.salida.len())
    }

    /// Probabilidades `[t][clases]` de la última línea corrida en este trabajador.
    pub fn salida_de(&self, clases: usize) -> &[f32] {
        &self.salida[..self.t_salida * clases]
    }

    /// Pasos de tiempo de la última salida.
    pub fn t(&self) -> usize {
        self.t_salida
    }
}

/// Tope de flotantes de un búfer de activación (1 GB): un plan incoherente o una línea absurda dan error, no agotan la RAM.
const MAX_ELEMENTOS: usize = 1 << 28;

fn asegurar(b: &mut Buf, n: usize) -> Resultado<()> {
    if n > MAX_ELEMENTOS {
        return Err(ErrorMotor::Entrada(format!("activación de {n} valores: pasa del tope")));
    }
    if b.como_ref().len() < n {
        *b = Buf::ceros(n + n / 4 + 64)?;
        #[cfg(feature = "veneno")]
        entorno::veneno::rociar_f32(&mut b.raw);
    }
    Ok(())
}

fn sin_memoria(e: rutinas::memoria::SinMemoria) -> ErrorMotor {
    ErrorMotor::Ejecucion(format!("rec: {e}"))
}

fn inconsistente() -> ErrorMotor {
    ErrorMotor::Ejecucion("plan inconsistente: un búfer no tiene la forma que el paso espera".into())
}

/// Los primeros `n` valores del búfer `i`; error (no pánico) si no los hay.
fn tramo(bufs: &[Buf], i: usize, n: usize) -> Resultado<&[f32]> {
    bufs.get(i).and_then(|b| b.como_ref().get(..n)).ok_or_else(inconsistente)
}

fn tramo_mut(b: &mut Buf, n: usize) -> Resultado<&mut [f32]> {
    b.como_mut().get_mut(..n).ok_or_else(inconsistente)
}

fn forma(formas: &[[usize; 3]], v: usize) -> Resultado<[usize; 3]> {
    formas.get(v).copied().ok_or_else(inconsistente)
}

/// Saca el búfer `i` del trabajador (para escribirlo mientras se leen otros); error si el índice no existe.
fn sacar(bufs: &mut [Buf], i: usize, n: usize) -> Resultado<Buf> {
    let b = bufs.get_mut(i).ok_or_else(inconsistente)?;
    asegurar(b, n)?;
    Ok(std::mem::take(b))
}

fn err(e: rutinas::ErrorRutinas) -> ErrorMotor {
    ErrorMotor::Ejecucion(e.to_string())
}

impl Plan {
    /// Tramos en profundidad dentro de `desde..hasta`, el tramo de cada paso y la asignación de búferes (el búfer de salida se
    /// toma antes de soltar las entradas; la salida de un tramo no puede compartir búfer con su entrada).
    fn armar(pasos: &[Paso], n_vid: usize, desde: usize, hasta: usize) -> (Vec<Profundo>, Vec<Option<usize>>, Vec<Option<usize>>, Vec<usize>, usize) {
        let mut ultimo = vec![0usize; n_vid];
        for (i, p) in pasos.iter().enumerate() {
            for v in p.lee() {
                ultimo[v] = i;
            }
        }
        let mut profundos = detectar_profundos(pasos, n_vid, desde, hasta);
        let mut escala_de = vec![None; pasos.len()];
        for (k, pr) in profundos.iter_mut().enumerate() {
            // El tramo empieza en una 1x1 que lee el valor que el `EscalaSe` anterior escala en sitio, y nadie más lo lee después.
            if pr.ini > 0 && desde < pr.ini && matches!(&pasos[pr.ini], Paso::Conv { .. }) && matches!(&pasos[pr.ini - 1], Paso::EscalaSe { x, .. } if *x == pr.ent) && ultimo[pr.ent] == pr.ini {
                pr.escala = Some(pr.ini - 1);
                escala_de[pr.ini - 1] = Some(k);
            }
        }
        let mut prof_de = vec![None; pasos.len()];
        for (k, pr) in profundos.iter().enumerate() {
            for slot in &mut prof_de[pr.ini..pr.fin] {
                *slot = Some(k);
            }
        }
        let mut buf_de = vec![usize::MAX; n_vid];
        let mut libres: Vec<usize> = Vec::new();
        let mut n_bufs = 0;
        for (i, p) in pasos.iter().enumerate() {
            if let Some(s) = p.define() {
                // La salida de un tramo en profundidad se escribe mientras se lee su entrada: no pueden compartir búfer.
                let prohibido = profundos.iter().find(|pr| pr.fin - 1 == i).map(|pr| buf_de[pr.ent]);
                let pos = libres.iter().rposition(|&b| Some(b) != prohibido);
                let b = match pos {
                    Some(q) => libres.remove(q),
                    None => {
                        n_bufs += 1;
                        n_bufs - 1
                    }
                };
                buf_de[s] = b;
            }
            let mut ya = Vec::new();
            for v in p.lee() {
                if ultimo[v] == i && !ya.contains(&v) {
                    ya.push(v);
                    libres.push(buf_de[v]);
                }
            }
        }
        (profundos, prof_de, escala_de, buf_de, n_bufs)
    }

    /// Diagnóstico y bancos: solo los pasos de `desde..hasta` pueden correr en profundidad (rehace los tramos y los búferes).
    pub fn con_tramos(mut self, desde: usize, hasta: usize) -> Plan {
        let (profundos, prof_de, escala_de, buf_de, n_bufs) = Self::armar(&self.pasos, self.n_vid, desde, hasta);
        self.profundos = profundos;
        self.escala_de = escala_de;
        self.prof_de = prof_de;
        self.buf_de = buf_de;
        self.n_bufs = n_bufs;
        self
    }

    pub(crate) fn nuevo(pasos: Vec<Paso>, n_vid: usize, clases: usize, alto: usize) -> Plan {
        let (profundos, prof_de, escala_de, buf_de, n_bufs) = Self::armar(&pasos, n_vid, 0, usize::MAX);
        Plan { pasos, buf_de, n_bufs, n_vid, clases, alto, profundos, prof_de, escala_de, prof: ConfigProf::de_entorno() }
    }

    /// Cambia cuándo corren los tramos en profundidad (pruebas y bancos).
    pub fn con_profundidad(mut self, cfg: ConfigProf) -> Plan {
        self.prof = ConfigProf { ancho_min: cfg.ancho_min, tesela: cfg.tesela.clamp(8, 256) };
        self
    }

    /// Configuración vigente de la ejecución en profundidad.
    pub fn config_profundidad(&self) -> ConfigProf {
        self.prof
    }

    /// Rango de pasos `(ini, fin)` de cada tramo en profundidad del plan (diagnóstico).
    pub fn tramos_profundos(&self) -> Vec<(usize, usize)> {
        self.profundos.iter().map(|p| (p.ini, p.fin)).collect()
    }

    pub fn n_pasos(&self) -> usize {
        self.pasos.len()
    }

    pub fn nombre_paso(&self, i: usize) -> String {
        self.pasos[i].nombre()
    }

    /// Cuenta de pasos por tipo (informe de fusión).
    pub fn conteo(&self) -> Vec<(String, usize)> {
        let mut m: std::collections::BTreeMap<String, usize> = Default::default();
        for p in &self.pasos {
            let k = match p {
                Paso::Conv { .. } => "conv_densa/1x1",
                Paso::Dw { .. } => "depthwise",
                Paso::Afin { .. } => "afin_suelto",
                Paso::Swish { .. } => "swish_suelto",
                Paso::Gap { .. } => "gap",
                Paso::AvgPool { .. } => "avgpool",
                Paso::EscalaSe { .. } => "se_escala",
                Paso::Concat { .. } => "concat",
                Paso::LayerNorm { .. } => "layernorm",
                Paso::Atencion { .. } => "atencion",
                Paso::Salida { .. } => "softmax",
            };
            *m.entry(k.to_string()).or_default() += 1;
        }
        m.into_iter().collect()
    }

    /// Pasos de tiempo de la salida para una línea de ancho `w` (stem 2, reducción 2, avgpool 2).
    pub fn pasos_de_tiempo(w: usize) -> usize {
        w.div_ceil(2).div_ceil(2) / 2
    }

    /// Corre una línea `1×3×48×w` (CHW plano) y devuelve las probabilidades `[t][clases]`.
    pub fn correr<'a>(&self, tr: &'a mut Trabajador, x: &[f32], w: usize) -> Resultado<&'a [f32]> {
        self.ejecutar(tr, x, w, false)?;
        tr.salida.get(..tr.t_salida * self.clases).ok_or_else(inconsistente)
    }

    /// Igual que `correr`, dejando en `tr.perfil` los segundos de cada paso y en `tr.flops` sus FLOP.
    pub fn correr_perfil<'a>(&self, tr: &'a mut Trabajador, x: &[f32], w: usize) -> Resultado<&'a [f32]> {
        self.ejecutar(tr, x, w, true)?;
        tr.salida.get(..tr.t_salida * self.clases).ok_or_else(inconsistente)
    }

    /// Bloque de líneas capa por capa: cada paso del plan se aplica a todas las líneas del bloque antes de pasar al
    /// siguiente, de modo que los pesos de la capa se queden en L2 entre línea y línea. `trs[j]` es el scratch de la línea `j`;
    /// el resultado de cada una queda en su trabajador (`Trabajador::salida_de`). Bit a bit igual a `correr` línea a línea.
    pub fn correr_bloque(&self, trs: &mut [Trabajador], xs: &[&[f32]], ws: &[usize]) -> Resultado<()> {
        if trs.len() != xs.len() || xs.len() != ws.len() {
            return Err(ErrorMotor::Entrada("el bloque necesita un trabajador, una entrada y un ancho por línea".into()));
        }
        for (x, &w) in xs.iter().zip(ws) {
            if x.len() != 3 * self.alto * w || w < 8 {
                return Err(ErrorMotor::Entrada(format!("línea de ancho {w} con {} valores", x.len())));
            }
        }
        #[cfg(feature = "veneno")]
        trs.iter_mut().for_each(Trabajador::envenenar);
        for (i, paso) in self.pasos.iter().enumerate() {
            for j in 0..trs.len() {
                match self.en_profundidad(i, ws[j]) {
                    Some((k, true)) => self.correr_profundo(&mut trs[j], &self.profundos[k], None)?,
                    Some((_, false)) => {}
                    None => self.paso(&mut trs[j], paso, xs[j], ws[j], i, false)?,
                }
            }
        }
        Ok(())
    }

    pub fn clases(&self) -> usize {
        self.clases
    }

    /// Diagnóstico: corre una línea y devuelve, por paso, el nombre, los valores leídos y el definido con su forma
    /// `[canales, alto, ancho]` (la entrada del plan no cuenta).
    pub fn trazar_formas(&self, tr: &mut Trabajador, x: &[f32], w: usize) -> Resultado<Vec<(String, Vec<[usize; 3]>, Option<[usize; 3]>)>> {
        let mut v = Vec::new();
        for (i, paso) in self.pasos.iter().enumerate() {
            let ent: Vec<[usize; 3]> = paso.lee().iter().map(|&e| tr.formas[e]).collect();
            self.paso(tr, paso, x, w, i, false)?;
            let sal = paso.define().map(|s| tr.formas[s]);
            v.push((paso.nombre(), ent, sal));
        }
        Ok(v)
    }

    /// ¿Corre el paso `i` en profundidad para una línea de ancho `w`? `Some((tramo, true))` = es el primer paso del tramo (lo
    /// ejecuta entero); `Some((tramo, false))` = está dentro del tramo (ya lo hizo el primero).
    fn en_profundidad(&self, i: usize, w: usize) -> Option<(usize, bool)> {
        let k = self.prof_de.get(i).copied().flatten().or_else(|| self.escala_de.get(i).copied().flatten())?;
        if w < self.prof.ancho_min || !rutinas::Depthwise::tesela_disponible() {
            return None;
        }
        Some((k, self.profundos[k].ini == i))
    }

    /// Ejecuta un tramo en profundidad: teselas de columnas con acarreo de `k-1` columnas por depthwise; el resultado es bit a bit
    /// el de correr los pasos uno por uno. El scratch vive en el trabajador.
    fn correr_profundo(&self, tr: &mut Trabajador, pr: &Profundo, perfil_idx: Option<usize>) -> Resultado<()> {
        let t0 = perfil_idx.map(|_| Instant::now());
        let bd = &self.buf_de;
        let b = |v: usize| bd.get(v).copied().filter(|&i| i != usize::MAX).ok_or_else(inconsistente);
        let [c0, h0, wc] = forma(&tr.formas, pr.ent)?;
        if h0 == 0 || wc == 0 {
            return Err(inconsistente());
        }
        // Por etapa: (alto de entrada, alto de salida, canales de entrada, canales de salida, columnas de acarreo, offset del acarreo).
        struct Et {
            h: usize,
            oh: usize,
            cin: usize,
            cout: usize,
            halo: usize,
            off: usize,
        }
        let mut ets: Vec<Et> = Vec::with_capacity(pr.fin - pr.ini);
        let tc = self.prof.tesela;
        let (mut c, mut h, mut lag) = (c0, h0, 0usize);
        // columnas de un tensor c16 de `ch` canales y `alto` filas, en f32
        let ancho_col = |ch: usize, alto: usize| rutinas::bloques(ch) * alto * 16;
        let (mut col_max, mut halo_max, mut carry_n) = (ancho_col(c0, h0), 0usize, 0usize);
        for q in pr.ini..pr.fin {
            match &self.pasos[q] {
                Paso::Dw { c: dw, .. } => {
                    let g = dw.geom();
                    let (oh, ow) = dw.forma_salida(h, wc).map_err(err)?;
                    if g.cin != c || ow != wc {
                        return Err(inconsistente());
                    }
                    let halo = g.kw - 1;
                    ets.push(Et { h, oh, cin: c, cout: c, halo, off: carry_n });
                    carry_n = carry_n.checked_add(halo * ancho_col(c, h)).ok_or_else(inconsistente)?;
                    halo_max = halo_max.max(halo);
                    lag += g.pl;
                    h = oh;
                }
                Paso::Conv { c: cv, .. } => {
                    let g = cv.geom();
                    if g.cin != c {
                        return Err(inconsistente());
                    }
                    ets.push(Et { h, oh: h, cin: c, cout: g.cout, halo: 0, off: 0 });
                    c = g.cout;
                }
                _ => return Err(inconsistente()),
            }
            col_max = col_max.max(ancho_col(c, h));
        }
        let (h_sal, c_sal) = (h, c);
        let (vent_n, tile_n) = (col_max.checked_mul(tc + halo_max).ok_or_else(inconsistente)?, col_max.checked_mul(tc).ok_or_else(inconsistente)?);
        let total = vent_n.checked_add(2 * tile_n).and_then(|v| v.checked_add(carry_n)).ok_or_else(inconsistente)?;
        if total > MAX_ELEMENTOS {
            return Err(ErrorMotor::Entrada("tramo en profundidad: scratch fuera de tope".into()));
        }
        // La escala SE absorbida: `x*(a*s) + b*s` por canal, la misma cuenta elemento a elemento que el paso `EscalaSe`.
        let esc: Option<(Vec<f32>, Vec<f32>)> = match pr.escala {
            Some(q) => {
                let Paso::EscalaSe { s, a, b: bb, .. } = &self.pasos[q] else { return Err(inconsistente()) };
                let nb = rutinas::bloques(c0);
                if forma(&tr.formas, *s)? != [c0, 1, 1] || a.len() < nb * 16 || bb.len() < nb * 16 {
                    return Err(inconsistente());
                }
                let sv = tramo(&tr.bufs, b(*s)?, nb * 16)?;
                Some((a.iter().zip(sv).map(|(a, s)| a * s).collect(), bb.iter().zip(sv).map(|(b, s)| b * s).collect()))
            }
            None => None,
        };
        let n_sal = tam_c16(c_sal, h_sal, wc);
        let bs = b(pr.sal)?;
        let mut so = sacar(&mut tr.bufs, bs, n_sal)?;
        let mut pf = std::mem::take(&mut tr.prof);
        let rr = (|| {
            asegurar(&mut pf, total)?;
            let e = tramo(&tr.bufs, b(pr.ent)?, tam_c16(c0, h0, wc))?;
            let salida = tramo_mut(&mut so, n_sal)?;
            let (ventana, resto) = tramo_mut(&mut pf, total)?.split_at_mut(vent_n);
            let (mut cur, resto) = resto.split_at_mut(tile_n);
            let (mut sig, acarreo) = resto.split_at_mut(tile_n);
            let ntiles = (wc + lag).div_ceil(tc);
            for j in 0..ntiles {
                let m0 = j * tc;
                let n = wc.saturating_sub(m0).min(tc);
                if n > 0 {
                    copiar_cols(cur, tc, 0, e, wc, m0, n, rutinas::bloques(c0), h0);
                    if let Some((aa, bb)) = &esc {
                        kernels::afin(&mut cur[..tam_c16(c0, h0, tc)], rutinas::bloques(c0), h0 * tc, aa, bb);
                    }
                }
                let mut lag_s = 0usize;
                for (s, et) in ets.iter().enumerate() {
                    let nb = rutinas::bloques(et.cin);
                    match &self.pasos[pr.ini + s] {
                        Paso::Dw { c: dw, .. } => {
                            let halo = et.halo;
                            let car = &mut acarreo[et.off..et.off + halo * ancho_col(et.cin, et.h)];
                            copiar_cols(ventana, tc + halo, 0, car, halo, 0, halo, nb, et.h);
                            copiar_cols(ventana, tc + halo, halo, cur, tc, 0, tc, nb, et.h);
                            copiar_cols(car, halo, 0, ventana, tc + halo, tc, halo, nb, et.h);
                            lag_s += dw.geom().pl;
                            let g0 = m0 as isize - lag_s as isize;
                            dw.ejecutar_tesela(et.h, tc, g0, wc, &ventana[..tam_c16(et.cin, et.h, tc + halo)], &mut sig[..tam_c16(et.cout, et.oh, tc)]).map_err(err)?;
                        }
                        Paso::Conv { c: cv, .. } => {
                            cv.ejecutar(et.h, tc, &cur[..tam_c16(et.cin, et.h, tc)], &mut sig[..tam_c16(et.cout, et.oh, tc)], None).map_err(err)?;
                        }
                        _ => return Err(inconsistente()),
                    }
                    std::mem::swap(&mut cur, &mut sig);
                }
                // `cur` empieza en la columna global m0 - lag; solo `0..wc` es dato.
                let k0 = lag.saturating_sub(m0).min(tc);
                let k1 = (wc + lag).saturating_sub(m0).min(tc);
                if k1 > k0 {
                    copiar_cols(salida, wc, m0 + k0 - lag, cur, tc, k0, k1 - k0, rutinas::bloques(c_sal), h_sal);
                }
            }
            Ok::<(), ErrorMotor>(())
        })();
        tr.prof = pf;
        tr.bufs[bs] = so;
        rr?;
        tr.formas[pr.sal] = [c_sal, h_sal, wc];
        if let (Some(i), Some(t0)) = (perfil_idx, t0) {
            tr.perfil[i] = t0.elapsed().as_secs_f64();
            for (s, et) in ets.iter().enumerate() {
                tr.flops[pr.ini + s] = match &self.pasos[pr.ini + s] {
                    Paso::Dw { c, .. } => 2.0 * (c.geom().cout * c.geom().kh * c.geom().kw * et.oh * wc) as f64,
                    Paso::Conv { c, .. } => 2.0 * (c.geom().cin * c.geom().cout * et.h * wc) as f64,
                    _ => 0.0,
                };
            }
        }
        Ok(())
    }

    fn ejecutar(&self, tr: &mut Trabajador, x: &[f32], w: usize, perfil: bool) -> Resultado<()> {
        let alto = self.alto;
        if x.len() != 3 * alto * w {
            return Err(ErrorMotor::Entrada(format!("la entrada debe tener 3x{alto}x{w} = {} valores y tiene {}", 3 * alto * w, x.len())));
        }
        if w < 8 {
            return Err(ErrorMotor::Entrada(format!("ancho {w} demasiado pequeño (mínimo 8)")));
        }
        if perfil {
            tr.perfil.clear();
            tr.perfil.resize(self.pasos.len(), 0.0);
            tr.flops.clear();
            tr.flops.resize(self.pasos.len(), 0.0);
        }
        #[cfg(feature = "veneno")]
        tr.envenenar();
        for (i, paso) in self.pasos.iter().enumerate() {
            match self.en_profundidad(i, w) {
                Some((k, true)) => self.correr_profundo(tr, &self.profundos[k], perfil.then_some(i))?,
                Some((_, false)) => {}
                None => {
                    let t0 = if perfil { Some(Instant::now()) } else { None };
                    self.paso(tr, paso, x, w, i, perfil)?;
                    if let Some(t0) = t0 {
                        tr.perfil[i] = t0.elapsed().as_secs_f64();
                    }
                }
            }
        }
        #[cfg(feature = "veneno")]
        tr.sabotear();
        Ok(())
    }

    fn paso(&self, tr: &mut Trabajador, paso: &Paso, x: &[f32], w: usize, idx: usize, perfil: bool) -> Resultado<()> {
        // Cada índice y cada tramo se comprueban (error, no pánico): un plan del compilador nunca falla aquí, pero uno
        // leído de disco solo trae validadas las formas estáticas (canales y alto), no el ancho de cada línea.
        let bd = &self.buf_de;
        let b = |v: usize| bd.get(v).copied().filter(|&i| i != usize::MAX).ok_or_else(inconsistente);
        match paso {
            Paso::Conv { c, ent, sal, res, .. } => {
                let g = c.geom();
                let [ce, h, wi] = match ent {
                    Ent::Entrada => [3, self.alto, w],
                    Ent::V(v) => forma(&tr.formas, *v)?,
                };
                if ce != g.cin {
                    return Err(inconsistente());
                }
                let (oh, ow) = c.forma_salida(h, wi).map_err(err)?;
                let n = c.tam_salida(h, wi).map_err(err)?;
                if let Some(rv) = res
                    && forma(&tr.formas, *rv)? != [g.cout, oh, ow]
                {
                    return Err(inconsistente());
                }
                let bs = b(*sal)?;
                let mut so = sacar(&mut tr.bufs, bs, n)?;
                let rr = (|| {
                    let e: &[f32] = match ent {
                        Ent::Entrada => x,
                        Ent::V(v) => tramo(&tr.bufs, b(*v)?, c.tam_entrada(h, wi))?,
                    };
                    let r = match res {
                        Some(v) => Some(tramo(&tr.bufs, b(*v)?, n)?),
                        None => None,
                    };
                    c.ejecutar(h, wi, e, tramo_mut(&mut so, n)?, r).map_err(err)
                })();
                tr.bufs[bs] = so;
                rr?;
                tr.formas[*sal] = [g.cout, oh, ow];
                if perfil {
                    tr.flops[idx] = 2.0 * (g.cin * g.cout * g.kh * g.kw * oh * ow) as f64;
                }
            }
            Paso::Dw { c, ent, sal, .. } => {
                let [ce, h, wi] = forma(&tr.formas, *ent)?;
                let g = c.geom();
                if ce != g.cin {
                    return Err(inconsistente());
                }
                let (oh, ow) = c.forma_salida(h, wi).map_err(err)?;
                let n = tam_c16(g.cout, oh, ow);
                let bs = b(*sal)?;
                let mut so = sacar(&mut tr.bufs, bs, n)?;
                let rr = (|| {
                    let e = tramo(&tr.bufs, b(*ent)?, tam_c16(g.cin, h, wi))?;
                    c.ejecutar(h, wi, e, tramo_mut(&mut so, n)?, None).map_err(err)
                })();
                tr.bufs[bs] = so;
                rr?;
                tr.formas[*sal] = [g.cout, oh, ow];
                if perfil {
                    tr.flops[idx] = 2.0 * (g.cout * g.kh * g.kw * oh * ow) as f64;
                }
            }
            Paso::Afin { v, a, b: bb } => {
                let [c, h, wi] = forma(&tr.formas, *v)?;
                let nb = c.div_ceil(16);
                if a.len() < nb * 16 || bb.len() < nb * 16 {
                    return Err(inconsistente());
                }
                let i = b(*v)?;
                kernels::afin(tramo_mut(tr.bufs.get_mut(i).ok_or_else(inconsistente)?, nb * h * wi * 16)?, nb, h * wi, a, bb);
            }
            Paso::Swish { v } => {
                let [c, h, wi] = forma(&tr.formas, *v)?;
                let n = c.div_ceil(16) * h * wi * 16;
                let i = b(*v)?;
                kernels::swish(tramo_mut(tr.bufs.get_mut(i).ok_or_else(inconsistente)?, n)?);
            }
            Paso::Gap { ent, sal, post } => {
                let [c, h, wi] = forma(&tr.formas, *ent)?;
                let nb = c.div_ceil(16);
                if h * wi == 0 || post.as_ref().is_some_and(|(a, bb)| a.len() < nb * 16 || bb.len() < nb * 16) {
                    return Err(inconsistente());
                }
                let bs = b(*sal)?;
                let mut so = sacar(&mut tr.bufs, bs, nb * 16)?;
                let rr = (|| {
                    let e = tramo(&tr.bufs, b(*ent)?, nb * h * wi * 16)?;
                    let s = tramo_mut(&mut so, nb * 16)?;
                    kernels::gap(e, nb, h * wi, s);
                    if let Some((a, bb)) = post {
                        kernels::afin(s, nb, 1, a, bb);
                    }
                    Ok::<(), ErrorMotor>(())
                })();
                tr.bufs[bs] = so;
                rr?;
                tr.formas[*sal] = [c, 1, 1];
            }
            Paso::AvgPool { ent, sal, k, s, post } => {
                let [c, h, wi] = forma(&tr.formas, *ent)?;
                if h < k.0 || wi < k.1 || k.0 == 0 || k.1 == 0 || s.0 == 0 || s.1 == 0 {
                    return Err(ErrorMotor::Entrada("entrada menor que la ventana del avgpool".into()));
                }
                let nb = c.div_ceil(16);
                let (oh, ow) = ((h - k.0) / s.0 + 1, (wi - k.1) / s.1 + 1);
                if post.as_ref().is_some_and(|(a, bb)| a.len() < nb * 16 || bb.len() < nb * 16) {
                    return Err(inconsistente());
                }
                let bs = b(*sal)?;
                let mut so = sacar(&mut tr.bufs, bs, nb * oh * ow * 16)?;
                let rr = (|| {
                    let e = tramo(&tr.bufs, b(*ent)?, nb * h * wi * 16)?;
                    let o = tramo_mut(&mut so, nb * oh * ow * 16)?;
                    kernels::avgpool(e, nb, h, wi, k.0, k.1, s.0, s.1, o);
                    if let Some((a, bb)) = post {
                        kernels::afin(o, nb, oh * ow, a, bb);
                    }
                    Ok::<(), ErrorMotor>(())
                })();
                tr.bufs[bs] = so;
                rr?;
                tr.formas[*sal] = [c, oh, ow];
            }
            Paso::EscalaSe { x: xv, s, a, b: bb } => {
                let [c, h, wi] = forma(&tr.formas, *xv)?;
                let nb = c.div_ceil(16);
                if forma(&tr.formas, *s)? != [c, 1, 1] || a.len() < nb * 16 || bb.len() < nb * 16 {
                    return Err(inconsistente());
                }
                let sv = tramo(&tr.bufs, b(*s)?, nb * 16)?;
                let aa: Vec<f32> = a.iter().zip(sv).map(|(a, s)| a * s).collect();
                let bb: Vec<f32> = bb.iter().zip(sv).map(|(b, s)| b * s).collect();
                let i = b(*xv)?;
                kernels::afin(tramo_mut(tr.bufs.get_mut(i).ok_or_else(inconsistente)?, nb * h * wi * 16)?, nb, h * wi, &aa, &bb);
            }
            Paso::Concat { a, b: bv, sal } => {
                let [ca, h, wi] = forma(&tr.formas, *a)?;
                let [cb, hb, wb] = forma(&tr.formas, *bv)?;
                if [hb, wb] != [h, wi] || ca % 16 != 0 {
                    return Err(inconsistente());
                }
                let (na, nbk) = (ca.div_ceil(16) * h * wi * 16, cb.div_ceil(16) * h * wi * 16);
                let bs = b(*sal)?;
                let mut so = sacar(&mut tr.bufs, bs, na + nbk)?;
                let rr = (|| {
                    let o = tramo_mut(&mut so, na + nbk)?;
                    o[..na].copy_from_slice(tramo(&tr.bufs, b(*a)?, na)?);
                    o[na..].copy_from_slice(tramo(&tr.bufs, b(*bv)?, nbk)?);
                    Ok::<(), ErrorMotor>(())
                })();
                tr.bufs[bs] = so;
                rr?;
                tr.formas[*sal] = [ca + cb, h, wi];
            }
            Paso::LayerNorm { ent, sal, gamma, beta, eps, c } => {
                let [ce, h, wi] = forma(&tr.formas, *ent)?;
                let nb = c.div_ceil(16);
                if ce != *c || nb == 0 || gamma.len() < nb * 16 || beta.len() < nb * 16 {
                    return Err(inconsistente());
                }
                let n = nb * h * wi * 16;
                let bs = b(*sal)?;
                let mut so = sacar(&mut tr.bufs, bs, n)?;
                let rr = (|| {
                    kernels::layernorm(tramo(&tr.bufs, b(*ent)?, n)?, tramo_mut(&mut so, n)?, nb, h * wi, *c, gamma, beta, *eps);
                    Ok::<(), ErrorMotor>(())
                })();
                tr.bufs[bs] = so;
                rr?;
                tr.formas[*sal] = [*c, h, wi];
            }
            Paso::Atencion { ent, sal, heads, dim, escala } => {
                let [ce, h, t] = forma(&tr.formas, *ent)?;
                if h != 1 {
                    return Err(ErrorMotor::Ejecucion("la atención espera alto 1".into()));
                }
                if ce.div_ceil(16) != 3 * heads || *dim > 16 || t == 0 {
                    return Err(inconsistente());
                }
                let need = kernels::aux_atencion(t);
                if tr.aux.len() < need {
                    rutinas::memoria::redimensionar(&mut tr.aux, need + need / 2, 0.0).map_err(sin_memoria)?;
                }
                let n = heads * t * 16;
                let bs = b(*sal)?;
                let mut so = sacar(&mut tr.bufs, bs, n)?;
                let rr = (|| {
                    kernels::atencion(tramo(&tr.bufs, b(*ent)?, 3 * n)?, tramo_mut(&mut so, n)?, t, *heads, *dim, *escala, &mut tr.aux);
                    Ok::<(), ErrorMotor>(())
                })();
                tr.bufs[bs] = so;
                rr?;
                tr.formas[*sal] = [heads * 16, 1, t];
            }
            Paso::Salida { ent, clases } => {
                let [ce, _, t] = forma(&tr.formas, *ent)?;
                let nb = clases.div_ceil(16);
                if ce != *clases || *clases != self.clases || nb == 0 {
                    return Err(inconsistente());
                }
                if tr.aux.len() < nb * 16 {
                    rutinas::memoria::redimensionar(&mut tr.aux, nb * 16, 0.0).map_err(sin_memoria)?;
                }
                if tr.salida.len() < t * clases {
                    rutinas::memoria::redimensionar(&mut tr.salida, t * clases, 0.0).map_err(sin_memoria)?;
                }
                kernels::softmax_salida(tramo(&tr.bufs, b(*ent)?, nb * t * 16)?, &mut tr.salida[..t * clases], nb, t, *clases, &mut tr.aux);
                tr.t_salida = t;
            }
        }
        Ok(())
    }
}
