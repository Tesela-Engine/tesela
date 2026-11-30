//! La cola del detector (todo lo posterior al depthwise de stride 8 del segundo SE), por bandas de filas SPMD:
//! cada hilo es dueÃ±o de una banda en todos los niveles; los depthwise intercambian filas fantasma y los SE sumas.
use crate::pesos_cabeza::PesosCabeza;
use crate::util::*;
use franjas::Pesos;
use nucleo::{ErrorMotor, Resultado};
use rutinas::{Pw16, bloques, Activacion, BLOQUE as B, Buf64, Conv3C16, ConvDensa, Formato, Geom, Params, mul_canal, t2_sigmoide, sumar_canal};
use std::collections::HashMap;

/// Filas de s4 por tira de la cabeza fundida.
pub const TIRA: usize = 4;

/// Filas por tira de los pares 1x1 (expansión -> proyección) fundidos: el oculto no sale de la caché.
pub const TIRA_PAR: usize = 2;

/// Filas de salida por tira del nivel s4 fundido (FPN + rama p2).
pub const S4: usize = 8;

/// Parámetro de desarrollo: `TESELA_DEV` es una lista `clave=valor,...` (solo para medir A/B dentro del mismo binario).
pub fn dev(clave: &str, defecto: usize) -> usize {
    static V: std::sync::OnceLock<Vec<(String, usize)>> = std::sync::OnceLock::new();
    let v = V.get_or_init(|| {
        entorno::var("DEV").unwrap_or_default().split(',').filter_map(|kv| kv.split_once('=').and_then(|(k, v)| v.parse().ok().map(|v| (k.to_string(), v)))).collect()
    });
    v.iter().find(|e| e.0 == clave).map_or(defecto, |e| e.1)
}

/// Niveles: 0 = s32, 1 = s16, 2 = s8, 3 = s4.
#[derive(Clone, Copy, Debug)]
pub struct Nivel {
    pub a: usize,
    pub b: usize,
    pub h: usize,
    pub w: usize,
}

pub struct Capas {
    m: HashMap<&'static str, Capa>,
}

impl Capas {
    pub fn get(&self, n: &str) -> &Capa {
        &self.m[n]
    }
}

#[derive(Clone, Copy)]
enum A {
    N,
    G,
    R,
}

/// Capas 1x1 de la cola que pasan a INT8 con `Precision::Int8` (las anchas: en las de 32->64 y 64->32 no gana).
const INT8_CAPAS: &[&str] = &[
    "Conv.19", "Conv.20", "Conv.22", "Conv.23", "Conv.25", "Conv.26", "Conv.30", "Conv.31", "Conv.33", "Conv.34", "Conv.38", "Conv.39", "Conv.41", "Conv.42",
    "Conv.44", "Conv.45", "Conv.49", "Conv.50", "Conv.52", "Conv.53",
];

const ESPEC: &[(&str, bool, usize, usize, A)] = &[
    ("Conv.19", false, 1, 1, A::G),
    ("Conv.20", false, 1, 1, A::N),
    ("Conv.21", true, 3, 1, A::N),
    ("Conv.22", false, 1, 1, A::G),
    ("Conv.23", false, 1, 1, A::N),
    ("Conv.24", true, 3, 2, A::N),
    ("Conv.25", false, 1, 1, A::G),
    ("Conv.26", false, 1, 1, A::N),
    ("Conv.27", true, 3, 1, A::N),
    ("Conv.30", false, 1, 1, A::G),
    ("Conv.31", false, 1, 1, A::N),
    ("Conv.32", true, 3, 1, A::N),
    ("Conv.33", false, 1, 1, A::G),
    ("Conv.34", false, 1, 1, A::N),
    ("Conv.35", true, 3, 1, A::N),
    ("Conv.38", false, 1, 1, A::G),
    ("Conv.39", false, 1, 1, A::N),
    ("Conv.40", true, 3, 1, A::N),
    ("Conv.41", false, 1, 1, A::G),
    ("Conv.42", false, 1, 1, A::N),
    ("Conv.43", true, 3, 2, A::N),
    ("Conv.44", false, 1, 1, A::G),
    ("Conv.45", false, 1, 1, A::N),
    ("Conv.46", true, 3, 1, A::N),
    ("Conv.49", false, 1, 1, A::G),
    ("Conv.50", false, 1, 1, A::N),
    ("Conv.51", true, 3, 1, A::N),
    ("Conv.52", false, 1, 1, A::G),
    ("Conv.53", false, 1, 1, A::N),
    ("Conv.54", false, 1, 1, A::N),
    ("Conv.57", false, 1, 1, A::N),
    ("Conv.60", false, 1, 1, A::N),
    ("Conv.63", false, 1, 1, A::N),
    ("Conv.66", true, 5, 1, A::N),
    ("Conv.67", false, 1, 1, A::N),
    ("Conv.70", true, 5, 1, A::N),
    ("Conv.71", false, 1, 1, A::N),
    ("Conv.74", true, 5, 1, A::N),
    ("Conv.75", false, 1, 1, A::N),
    ("Conv.78", true, 5, 1, A::N),
    ("Conv.79", false, 1, 1, A::N),
    ("Conv.82", false, 3, 1, A::R),
];

impl Capas {
    pub fn nuevas(p: &Pesos, lat: Option<&rapido::lateral::Lateral>) -> Resultado<Capas> {
        let mut m = HashMap::new();
        for (id, &(nom, dw, k, s, act)) in ESPEC.iter().enumerate() {
            let w = p.conv(nom)?;
            if w.forma.len() != 4 {
                return Err(ErrorMotor::Grafo(format!("{nom}: pesos de rango {} (se esperaba 4)", w.forma.len())));
            }
            let (cout, cin) = (w.forma[0], if dw { w.forma[0] } else { w.forma[1] });
            let pad = k / 2;
            let g = Geom { cin, cout, kh: k, kw: k, sh: s, sw: s, pt: 0, pl: pad, pb: 0, pr: pad };
            let activacion = match act {
                A::N => Activacion::Ninguna,
                A::G => Activacion::Gelu,
                A::R => Activacion::Relu,
            };
            let params = Params { pesos: w.pesos.clone(), sesgo: Some(w.sesgo.clone()), escala: None, desplazamiento: None, activacion, residual_antes: false };
            let q8 = match lat.and_then(|l| l.capas.get(nom)) {
                Some(c8) if INT8_CAPAS.contains(&nom) && !dw && k == 1 => {
                    if c8.cout != cout || c8.cin != cin {
                        return Err(ErrorMotor::Grafo(format!("{nom}: el archivo lateral INT8 trae {}x{} y la capa es {cout}x{cin}", c8.cout, c8.cin)));
                    }
                    Some((c8.q.clone(), c8.esc.clone()))
                }
                _ => None,
            };
            m.insert(nom, Capa { id, dw, k, s, pad, g, params, q8 });
        }
        Ok(Capas { m })
    }
}

/// ParÃ¡metros globales de la cola (compartidos por los hilos).
pub struct Fijos {
    pub capas: Capas,
    pub se: HashMap<&'static str, Se>,
    pub pw: HashMap<&'static str, franjas::pesos::PesosConv>,
    pub cab: PesosCabeza,
}

const SE_DEFS: &[(&str, &str, &str, &str, usize, usize)] = &[
    ("s3", "Conv.17", "Conv.18", "HardSigmoid.1", 48, 12),
    ("s6", "Conv.28", "Conv.29", "HardSigmoid.2", 64, 16),
    ("s8", "Conv.36", "Conv.37", "HardSigmoid.3", 64, 16),
    ("s11", "Conv.47", "Conv.48", "HardSigmoid.4", 160, 40),
    ("f32", "Conv.55", "Conv.56", "HardSigmoid.5", 64, 16),
    ("f16", "Conv.58", "Conv.59", "HardSigmoid.6", 64, 16),
    ("f8", "Conv.61", "Conv.62", "HardSigmoid.7", 64, 16),
    ("f4", "Conv.64", "Conv.65", "HardSigmoid.8", 64, 16),
    ("p5", "Conv.68", "Conv.69", "HardSigmoid.9", 16, 4),
    ("p4", "Conv.72", "Conv.73", "HardSigmoid.10", 16, 4),
    ("p3", "Conv.76", "Conv.77", "HardSigmoid.11", 16, 4),
    ("p2", "Conv.80", "Conv.81", "HardSigmoid.12", 16, 4),
];

impl Fijos {
    pub fn nuevos(p: &Pesos, cab: PesosCabeza, lat: Option<&rapido::lateral::Lateral>) -> Resultado<Fijos> {
        let mut se = HashMap::new();
        for &(k, a, b, h, c, r) in SE_DEFS {
            se.insert(k, Se::nuevo(p, a, b, h, c, r)?);
        }
        let mut pw = HashMap::new();
        for n in ["Conv.54", "Conv.57", "Conv.60", "Conv.63", "Conv.67", "Conv.71", "Conv.75", "Conv.79"] {
            pw.insert(n, p.conv(n)?.clone());
        }
        Ok(Fijos { capas: Capas::nuevas(p, lat)?, se, pw, cab })
    }
}

pub struct Bufs {
    m12: Banda,
    g8a: Banda,
    a55: Banda,
    dw4: Banda,
    g8b: Banda,
    a65: Banda,
    d5: Banda,
    g16a: Banda,
    c20: Banda,
    dw6: Banda,
    m23: Banda,
    g16b: Banda,
    a87: Banda,
    dw7: Banda,
    a97: Banda,
    dw8: Banda,
    m31: Banda,
    a111: Banda,
    dw9: Banda,
    a121: Banda,
    dw10: Banda,
    g32a: Banda,
    c34: Banda,
    dw11: Banda,
    m42: Banda,
    g32b: Banda,
    a143: Banda,
    dw12: Banda,
    a153: Banda,
    a159: Banda,
    a179: Banda,
    a181: Banda,
    a183: Banda,
    up16: Banda,
    up8: Banda,
    up4: Banda,
    dwt: Banda,
    dwp: [Banda; 3],
    p: [Banda; 4],
    /// Memoria compartida por vida útil: cada ranura la usa un inquilino a la vez.
    ranuras: [Buf64; NRAN],
}

// Ranuras: SA/SB nivel s8; P/Q nivel s16; Y/X nivel s32.
const SA: usize = 0;
const SB: usize = 1;
const RP: usize = 2;
const RQ: usize = 3;
const RY: usize = 4;
const RX: usize = 5;
const NRAN: usize = 6;

impl Bufs {
    /// Devuelve a cada ranura la memoria que quedó en su último inquilino (también tras un error a medias).
    fn restaurar(&mut self) {
        let Bufs { m12, a55, dw4, a65, d5, c20, dw6, m23, a87, dw7, a97, dw8, m31, a111, dw9, a121, dw10, c34, dw11, m42, a143, dw12, a153, up16, up8, dwp, ranuras, .. } = self;
        for b in [&mut *m12, dw4, up8, &mut dwp[2]] {
            devolver(&mut ranuras[SA], b);
        }
        for b in [&mut *a55, a65] {
            devolver(&mut ranuras[SB], b);
        }
        for b in [&mut *d5, dw6, a87, a97, m31, dw9, up16, &mut dwp[1]] {
            devolver(&mut ranuras[RP], b);
        }
        for b in [&mut *c20, m23, dw7, dw8, a111, a121] {
            devolver(&mut ranuras[RQ], b);
        }
        for b in [&mut *dw10, dw11, a143, a153] {
            devolver(&mut ranuras[RY], b);
        }
        for b in [&mut *c34, m42, dw12, &mut dwp[0]] {
            devolver(&mut ranuras[RX], b);
        }
    }

    fn nuevos(lv: &[Nivel; 4]) -> Bufs {
        let mk = |c: usize, l: usize, gt: usize, gb: usize| Banda::nueva(c, lv[l].w, lv[l].h, lv[l].a, lv[l].b, gt, gb);
        // oculto de un par 1x1 fundido: solo `TIRA_PAR` filas, con `lo` móvil
        let mkw = |c: usize, l: usize, cap: usize| {
            let nb = bloques(c);
            Banda { nb, w: lv[l].w, h: lv[l].h, a: lv[l].a, b: lv[l].b, lo: lv[l].a, cap, gt: 0, gb: 0, datos: Buf64::ceros(nb * cap * lv[l].w * B) }
        };
        let mkt = |c: usize, l: usize| {
            let cap = dev("tira", TIRA_PAR).min((lv[l].b - lv[l].a).max(1));
            let nb = bloques(c);
            Banda { nb, w: lv[l].w, h: lv[l].h, a: lv[l].a, b: lv[l].b, lo: lv[l].a, cap, gt: 0, gb: 0, datos: Buf64::ceros(nb * cap * lv[l].w * B) }
        };
        let ten = |mx: &mut [usize; NRAN], r: usize, c: usize, l: usize, gt: usize, gb: usize| {
            let b = Banda::vacia(c, lv[l].w, lv[l].h, lv[l].a, lv[l].b, gt, gb);
            mx[r] = mx[r].max(b.necesita());
            b
        };
        let mut mx = [0usize; NRAN];
        Bufs {
            m12: ten(&mut mx, SA, 48, 2, 0, 0),
            g8a: mkt(96, 2),
            a55: ten(&mut mx, SB, 48, 2, 1, 1),
            dw4: ten(&mut mx, SA, 48, 2, 0, 0),
            g8b: mkt(96, 2),
            a65: ten(&mut mx, SB, 48, 2, 1, 0),
            d5: ten(&mut mx, RP, 48, 1, 0, 0),
            g16a: mkt(96, 1),
            c20: ten(&mut mx, RQ, 64, 1, 1, 1),
            dw6: ten(&mut mx, RP, 64, 1, 0, 0),
            m23: ten(&mut mx, RQ, 64, 1, 0, 0),
            g16b: mkt(128, 1),
            a87: ten(&mut mx, RP, 64, 1, 1, 1),
            dw7: ten(&mut mx, RQ, 64, 1, 0, 0),
            a97: ten(&mut mx, RP, 64, 1, 1, 1),
            dw8: ten(&mut mx, RQ, 64, 1, 0, 0),
            m31: ten(&mut mx, RP, 64, 1, 0, 0),
            a111: ten(&mut mx, RQ, 64, 1, 1, 1),
            dw9: ten(&mut mx, RP, 64, 1, 0, 0),
            a121: ten(&mut mx, RQ, 64, 1, 1, 0),
            dw10: ten(&mut mx, RY, 64, 0, 0, 0),
            g32a: mkt(128, 0),
            c34: ten(&mut mx, RX, 160, 0, 1, 1),
            dw11: ten(&mut mx, RY, 160, 0, 0, 0),
            m42: ten(&mut mx, RX, 160, 0, 0, 0),
            g32b: mkt(320, 0),
            a143: ten(&mut mx, RY, 160, 0, 1, 1),
            dw12: ten(&mut mx, RX, 160, 0, 0, 0),
            a153: ten(&mut mx, RY, 160, 0, 0, 0),
            a159: mk(64, 0, 2, 2),
            a179: mk(64, 1, 2, 2),
            a181: mk(64, 2, 2, 2),
            a183: mkw(64, 3, 3 * dev("s4", S4) + 4),
            up16: ten(&mut mx, RP, 64, 1, 0, 0),
            up8: ten(&mut mx, SA, 64, 2, 0, 0),
            up4: mkw(64, 3, 3 * dev("s4", S4) + 4),
            dwt: mkw(64, 3, dev("s4", S4)),
            dwp: [ten(&mut mx, RX, 64, 0, 0, 0), ten(&mut mx, RP, 64, 1, 0, 0), ten(&mut mx, SA, 64, 2, 0, 0)],
            p: [mk(16, 0, 1, 1), mk(16, 1, 1, 1), mk(16, 2, 1, 1), mkw(16, 3, dev("s4", S4) + TIRA + 2)],
            ranuras: std::array::from_fn(|i| Buf64::sin_iniciar(mx[i])),
        }
    }
}

fn ent_rep(b: &Banda) -> rutinas::EntRep<'_> {
    rutinas::EntRep { datos: b.datos.como_ref(), lo: b.lo }
}

/// Instancias y bÃºferes de la cabeza fundida.
struct Cabeza {
    cat: Banda,
    y82: Banda,
    c82: Conv3C16,
    /// Camino por réplica: la rama p3 (sin réplica) con el sesgo y las otras tres fundidas por celda.
    c82_p3: Conv3C16,
    rep: rutinas::ConvReplica3,
    con_rep: bool,
    t1: Buf64,
    i1: ConvDensa,
    w2: Vec<f32>,
    b2: f32,
}

impl Cabeza {
    fn nueva(f: &Fijos, w4: usize, h4: usize) -> Resultado<Cabeza> {
        let sr2 = TIRA + 2;
        let t = &f.cab.t1;
        // las cuatro tomas (i, j) del ConvTranspose 2x2 como UNA 1x1 de 16 -> 64 canales: cada escalar difundido sirve a 4 bloques
        let mut pesos = vec![0.0f32; 64 * 16];
        for ij in 0..4 {
            let (i, j) = (ij / 2, ij % 2);
            for co in 0..16 {
                for ci in 0..16 {
                    pesos[(ij * 16 + co) * 16 + ci] = t.pesos[((ci * 16 + co) * 2 + i) * 2 + j];
                }
            }
        }
        let sesgo: Vec<f32> = (0..4).flat_map(|_| t.sesgo.iter().copied()).collect();
        let g = Geom { cin: 16, cout: 64, kh: 1, kw: 1, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 };
        let p = Params { pesos, sesgo: Some(sesgo), escala: None, desplazamiento: None, activacion: Activacion::Relu, residual_antes: false };
        let i1 = ConvDensa::nueva(g, Formato::Nchwc16, p).map_err(ej)?;
        let t = &f.cab.t2;
        let mut w2 = vec![0.0f32; 4 * 16];
        for ci in 0..16 {
            for ab in 0..4 {
                w2[ab * 16 + ci] = t.pesos[ci * 4 + ab];
            }
        }
        let scr = |nb: usize, cap: usize| Banda { nb, w: w4, h: h4, a: 0, b: 0, lo: 0, cap, gt: 0, gb: 0, datos: Buf64::sin_iniciar(nb * cap * w4 * B) };
        let c82 = f.capas.get("Conv.82");
        let c82p = c82.params.clone();
        let (cout, cin) = (c82.g.cout, c82.g.cin);
        // la 3x3 de 64 canales se parte en la rama p3 (canales 48..64, con el sesgo y sin activación) y las tres replicadas (0..48)
        let (mut w_p3, mut w_rep) = (vec![0.0f32; cout * 16 * 9], vec![0.0f32; cout * 48 * 9]);
        for co in 0..cout {
            w_rep[co * 48 * 9..(co + 1) * 48 * 9].copy_from_slice(&c82p.pesos[co * cin * 9..co * cin * 9 + 48 * 9]);
            w_p3[co * 16 * 9..(co + 1) * 16 * 9].copy_from_slice(&c82p.pesos[co * cin * 9 + 48 * 9..(co + 1) * cin * 9]);
        }
        let c82_p3 = Conv3C16::nueva(16, cout, Params { pesos: w_p3, activacion: Activacion::Ninguna, ..c82p.clone() }).map_err(ej)?;
        let rep = rutinas::ConvReplica3::nueva(&w_rep, c82p.activacion == Activacion::Relu).map_err(ej)?;
        let con_rep = dev("rep", 1) != 0 && cin == 64 && cout == 16 && c82p.activacion == Activacion::Relu && h4 % 8 == 0 && w4 % 8 == 0;
        let c82 = Conv3C16::nueva(cin, cout, c82p).map_err(ej)?;
        Ok(Cabeza { c82_p3, rep, con_rep, cat: scr(4, if con_rep { 0 } else { sr2 }), c82, y82: scr(1, TIRA), t1: Buf64::sin_iniciar(4 * TIRA * w4 * B), i1, w2, b2: t.sesgo[0] })
    }
}

pub struct Ob {
    pub t: usize,
    pub lv: [Nivel; 4],
    cache: Cache,
    s: Bufs,
    cab: Cabeza,
    gi: usize,
    si: usize,
    /// Segundos acumulados por etapa desde la última lectura.
    pub perfil: Vec<(&'static str, f64)>,
}

/// Datos de entrada de la cola.
pub struct Entradas<'a> {
    pub dw3: &'a [f32],
    pub add33: &'a [f32],
    pub gate3: &'a [f32],
    /// Corte de la llamada: se mira en cada marca del perfil, decenas de veces por página.
    pub corte: Option<&'a rutinas::Corte<'a>>,
}

fn sumas(e: &Ent, r0: usize, r1: usize) -> Resultado<Vec<f64>> {
    let mut acc = vec![0.0f64; e.nb * B];
    if r1 > r0 {
        sumar_canal(e.nb, r1 - r0, e.w, e.desde(r0), e.cbs, &mut acc).map_err(ej)?;
    }
    Ok(acc)
}

fn ampliar2(src: &Banda, dst: &mut Banda, r0: usize, r1: usize) -> Resultado<()> {
    if r0 < dst.lo || r1 > dst.lo + dst.cap || r0 / 2 < src.lo || (r1 + 1) / 2 > src.lo + src.cap || dst.w != 2 * src.w || dst.nb != src.nb {
        return Err(ej("ampliar2: filas fuera de rango"));
    }
    let (ws, wd) = (src.w * B, dst.w * B);
    let (sc, dc) = (src.cbs(), dst.cbs());
    let (so, dof) = (src.off(0 + src.lo), dst.off(dst.lo));
    let _ = (so, dof);
    for blk in 0..src.nb {
        for r in r0..r1 {
            let s = &src.datos.como_ref()[blk * sc + (r / 2 - src.lo) * ws..][..ws];
            let d = &mut dst.datos.como_mut()[blk * dc + (r - dst.lo) * wd..][..wd];
            for x in 0..src.w {
                let v = &s[x * B..(x + 1) * B];
                d[2 * x * B..(2 * x + 1) * B].copy_from_slice(v);
                d[(2 * x + 1) * B..(2 * x + 2) * B].copy_from_slice(v);
            }
        }
    }
    Ok(())
}

fn rellenar(g: &[f32], nb: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; nb * B];
    v[..g.len()].copy_from_slice(g);
    v
}

impl Ob {
    /// Precisión de las convoluciones densas de la cola (la cabeza y los depthwise siguen en f32).
    pub fn con_precision(mut self, prec: rutinas::Precision) -> Ob {
        self.cache = Cache::con_precision(prec);
        self
    }

    pub fn nuevo(f: &Fijos, t: usize, lv: [Nivel; 4]) -> Resultado<Ob> {
        let cab = Cabeza::nueva(f, lv[3].w, lv[3].h)?;
        Ok(Ob { t, lv, cache: Cache::default(), s: Bufs::nuevos(&lv), cab, gi: 0, si: 0, perfil: vec![] })
    }

    /// Bytes de activaciones que posee esta banda, por tensor (informe de memoria; las ranuras cuentan una vez).
    pub fn inventario(&self) -> Vec<(String, usize)> {
        let b = &self.s;
        let mut v: Vec<(String, usize)> = Vec::new();
        macro_rules! t {
            ($($n:ident),*) => {$( v.push((stringify!($n).to_string(), b.$n.datos.como_ref().len() * 4)); )*};
        }
        t!(m12, g8a, a55, dw4, g8b, a65, d5, g16a, c20, dw6, m23, g16b, a87, dw7, a97, dw8, m31, a111, dw9, a121, dw10, g32a, c34, dw11, m42, g32b, a143, dw12, a153, a159, a179, a181, a183, up16, up8, up4, dwt);
        for (i, d) in b.dwp.iter().enumerate() {
            v.push((format!("dwp{i}"), d.datos.como_ref().len() * 4));
        }
        for (i, d) in b.p.iter().enumerate() {
            v.push((format!("p{i}"), d.datos.como_ref().len() * 4));
        }
        for (i, d) in b.ranuras.iter().enumerate() {
            v.push((format!("ranura{i}"), d.como_ref().len() * 4));
        }
        v.push(("cabeza.cat".into(), self.cab.cat.datos.como_ref().len() * 4));
        v.push(("cabeza.y82".into(), self.cab.y82.datos.como_ref().len() * 4));
        v.push(("cabeza.t1".into(), self.cab.t1.como_ref().len() * 4));
        v
    }

    /// Instancias compiladas (no dependen del tamaño): se heredan al rehacer la banda con otro tamaño.
    pub fn tomar_cache(&mut self) -> Cache {
        std::mem::take(&mut self.cache)
    }

    /// Perfil por capa (nombre, segundos, FLOP) de este hilo; se pone a cero al leerlo.
    pub fn perfil_capas(&mut self, f: &Fijos) -> Vec<(&'static str, f64, f64)> {
        let v = std::mem::take(&mut self.cache.perfil);
        let mut r: Vec<(&'static str, f64, f64)> = f.capas.m.iter().filter_map(|(n, c)| v.get(c.id).filter(|e| e.0 > 0.0).map(|e| (*n, e.0, e.1))).collect();
        r.sort_by_key(|e| e.0.trim_start_matches("Conv.").parse::<usize>().unwrap_or(0));
        r
    }

    pub fn poner_cache(&mut self, c: Cache) {
        self.cache = c;
    }

    /// Corre la cola de esta banda y escribe las filas `[4Â·a4, 4Â·b4)` del mapa en `mapa` (empieza en esa fila).
    pub fn correr(&mut self, f: &Fijos, com: &Com, e: &Entradas, mapa: &mut [f32]) -> Resultado<()> {
        // un pánico (pesos de un modelo manipulado con formas que la cola no espera) también aborta la barrera:
        // si no, los demás hilos esperarían para siempre en ella y el `scope` de `Det::ejecutar` no volvería nunca.
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.programa(f, com, e, mapa))).unwrap_or_else(|p| {
            let m = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_default();
            Err(ej(format!("pánico en la cola del det: {m}")))
        });
        self.s.restaurar();
        if r.is_err() {
            com.bar.abortar();
        }
        r
    }

    #[allow(clippy::too_many_lines)]
    fn programa(&mut self, f: &Fijos, com: &Com, e: &Entradas, mapa: &mut [f32]) -> Resultado<()> {
        self.gi = 0;
        self.si = 0;
        let Ob { t, lv, cache, s, cab, gi, si, perfil } = self;
        let mut reloj = std::time::Instant::now();
        macro_rules! marca {
            ($n:expr) => {{
                let ahora = std::time::Instant::now();
                let d = (ahora - reloj).as_secs_f64();
                reloj = ahora;
                match perfil.iter_mut().find(|e| e.0 == $n) {
                    Some(e) => e.1 += d,
                    None => perfil.push(($n, d)),
                }
                // el hilo que se corta sale con error y `correr` aborta la barrera, así los demás no la esperan
                if e.corte.is_some_and(|c| c.vencido()) {
                    return Err(ej(franjas::ejec::CORTADO));
                }
            }};
        }
        let t = *t;
        let k = |n: &str| f.capas.get(n);
        let npix = |l: usize| (lv[l].h * lv[l].w) as f64;
        let r = |l: usize| (lv[l].a, lv[l].b);
        let Bufs { m12, g8a, a55, dw4, g8b, a65, d5, g16a, c20, dw6, m23, g16b, a87, dw7, a97, dw8, m31, a111, dw9, a121, dw10, g32a, c34, dw11, m42, g32b, a143, dw12, a153, a159, a179, a181, a183, up16, up8, up4, dwt, dwp, p, ranuras } = s;
        macro_rules! xch {
            ($b:expr) => {{
                let id = *gi;
                *gi += 1;
                com.intercambiar(id, t, $b)?;
            }};
        }
        macro_rules! media {
            ($ent:expr, $l:expr, $c:expr) => {{
                let (a, b) = r($l);
                let loc = sumas(&$ent, a, b)?;
                let id = *si;
                *si += 1;
                let tot = com.reducir(id, t, loc)?;
                let n = npix($l);
                tot[..$c].iter().map(|v| v / n).collect::<Vec<f64>>()
            }};
        }
        macro_rules! mulc {
            ($ent:expr, $sal:expr, $l:expr, $g:expr) => {{
                let (a, b) = r($l);
                let ee = $ent;
                let nb = ee.nb;
                let (so, sc) = $sal.sal(a);
                mul_canal(nb, b - a, ee.w, ee.desde(a), ee.cbs, so, sc, &rellenar($g, nb)).map_err(ej)?;
            }};
        }
        macro_rules! par {
            ($ke:expr, $kp:expr, $ent:expr, $hid:expr, $sal:expr, $res:expr, $l:expr) => {{
                let (a, b) = r($l);
                let mut r0 = a;
                while r0 < b {
                    let r1 = (r0 + dev("tira", TIRA_PAR)).min(b);
                    $hid.lo = r0;
                    cache.conv(k($ke), &$ent, $hid, r0, r1, None)?;
                    cache.conv(k($kp), &$hid.ent(), $sal, r0, r1, $res)?;
                    r0 = r1;
                }
            }};
        }
        let dw3 = Ent::completo(e.dw3, 3, lv[2].h, lv[2].w);
        let add33 = Ent::completo(e.add33, 2, lv[3].h, lv[3].w);

        // ---- s8 ----
        let (a, b) = r(2);
        tomar(&mut ranuras[SA], m12)?;
        tomar(&mut ranuras[SB], a55)?;
        tomar(&mut ranuras[RP], d5)?;
        tomar(&mut ranuras[RQ], c20)?;
        tomar(&mut ranuras[RY], dw10)?;
        tomar(&mut ranuras[RX], c34)?;
        mulc!(dw3, m12, 2, e.gate3);
        marca!("s8.mulc");
        par!("Conv.19", "Conv.20", m12.ent(), g8a, a55, Some(&m12.ent()), 2);
        marca!("s8.p1920");
        xch!(a55);
        pasar(m12, dw4)?;
        cache.conv(k("Conv.21"), &a55.ent(), dw4, a, b, None)?;
        pasar(a55, a65)?;
        marca!("s8.c21");
        par!("Conv.22", "Conv.23", dw4.ent(), g8b, a65, Some(&dw4.ent()), 2);
        marca!("s8.p2223");
        xch!(a65);
        marca!("s8");
        // ---- s16 ----
        let (a, b) = r(1);
        cache.conv(k("Conv.24"), &a65.ent(), d5, a, b, None)?;
        par!("Conv.25", "Conv.26", d5.ent(), g16a, c20, None, 1);
        pasar(d5, dw6)?;
        xch!(c20);
        cache.conv(k("Conv.27"), &c20.ent(), dw6, a, b, None)?;
        let m = media!(dw6.ent(), 1, 64);
        let g = f.se["s6"].compuerta(&m);
        pasar(c20, m23)?;
        mulc!(dw6.ent(), m23, 1, &g);
        pasar(dw6, a87)?;
        par!("Conv.30", "Conv.31", m23.ent(), g16b, a87, Some(&m23.ent()), 1);
        xch!(a87);
        pasar(m23, dw7)?;
        cache.conv(k("Conv.32"), &a87.ent(), dw7, a, b, None)?;
        pasar(a87, a97)?;
        par!("Conv.33", "Conv.34", dw7.ent(), g16b, a97, Some(&dw7.ent()), 1);
        xch!(a97);
        pasar(dw7, dw8)?;
        cache.conv(k("Conv.35"), &a97.ent(), dw8, a, b, None)?;
        let m = media!(dw8.ent(), 1, 64);
        let g = f.se["s8"].compuerta(&m);
        pasar(a97, m31)?;
        mulc!(dw8.ent(), m31, 1, &g);
        pasar(dw8, a111)?;
        par!("Conv.38", "Conv.39", m31.ent(), g16b, a111, Some(&m31.ent()), 1);
        xch!(a111);
        pasar(m31, dw9)?;
        cache.conv(k("Conv.40"), &a111.ent(), dw9, a, b, None)?;
        pasar(a111, a121)?;
        par!("Conv.41", "Conv.42", dw9.ent(), g16b, a121, Some(&dw9.ent()), 1);
        xch!(a121);
        marca!("s16");
        // ---- s32 ----
        let (a, b) = r(0);
        cache.conv(k("Conv.43"), &a121.ent(), dw10, a, b, None)?;
        par!("Conv.44", "Conv.45", dw10.ent(), g32a, c34, None, 0);
        xch!(c34);
        pasar(dw10, dw11)?;
        cache.conv(k("Conv.46"), &c34.ent(), dw11, a, b, None)?;
        let m = media!(dw11.ent(), 0, 160);
        let g = f.se["s11"].compuerta(&m);
        pasar(c34, m42)?;
        mulc!(dw11.ent(), m42, 0, &g);
        pasar(dw11, a143)?;
        par!("Conv.49", "Conv.50", m42.ent(), g32b, a143, Some(&m42.ent()), 0);
        xch!(a143);
        pasar(m42, dw12)?;
        cache.conv(k("Conv.51"), &a143.ent(), dw12, a, b, None)?;
        pasar(a143, a153)?;
        par!("Conv.52", "Conv.53", dw12.ent(), g32b, a153, Some(&dw12.ent()), 0);

        marca!("s32");
        // ---- FPN: x + xÂ·g = xÂ·(1+g); la media de una 1x1 sale de la media de su entrada ----
        let m = media!(a153.ent(), 0, 160);
        let g = f.se["f32"].compuerta(&media_conv(&f.pw["Conv.54"], &m));
        cache.conv_escala(k("Conv.54"), uno_mas(&g), &a153.ent(), a159, a, b, None)?;
        xch!(a159);

        let (a, b) = r(1);
        let m = media!(a121.ent(), 1, 64);
        let g = f.se["f16"].compuerta(&media_conv(&f.pw["Conv.57"], &m));
        pasar(dw9, up16)?;
        ampliar2(a159, up16, a, b)?;
        cache.conv_escala(k("Conv.57"), uno_mas(&g), &a121.ent(), a179, a, b, Some(&up16.ent()))?;
        xch!(a179);

        let (a, b) = r(2);
        let m = media!(a65.ent(), 2, 48);
        let g = f.se["f8"].compuerta(&media_conv(&f.pw["Conv.60"], &m));
        marca!("fpn.media8");
        pasar(dw4, up8)?;
        ampliar2(a179, up8, a, b)?;
        marca!("fpn.up8");
        cache.conv_escala(k("Conv.60"), uno_mas(&g), &a65.ent(), a181, a, b, Some(&up8.ent()))?;
        marca!("fpn.c60");
        xch!(a181);

        marca!("fpn");
        // ---- ramas p5..p3 ----
        let srcs = [&*a159, &*a179, &*a181];
        let dwk = ["Conv.66", "Conv.70", "Conv.74"];
        let pwk = ["Conv.67", "Conv.71", "Conv.75"];
        let sek = ["p5", "p4", "p3"];
        for l in 0..3 {
            let (a, b) = r(l);
            match l {
                0 => pasar(dw12, &mut dwp[0])?,
                1 => pasar(up16, &mut dwp[1])?,
                _ => pasar(up8, &mut dwp[2])?,
            }
            cache.conv(k(dwk[l]), &srcs[l].ent(), &mut dwp[l], a, b, None)?;
            marca!(["p.dw5", "p.dw4", "p.dw3"][l]);
            let m = media!(dwp[l].ent(), l, 64);
            marca!(["p.med5", "p.med4", "p.med3"][l]);
            let g = f.se[sek[l]].compuerta(&media_conv(&f.pw[pwk[l]], &m));
            {
                let wl = &f.pw[pwk[l]];
                let pw = Pw16::nueva(wl.forma[1], &wl.pesos, Some(&wl.sesgo), Some(&uno_mas(&g)), false).map_err(ej)?;
                let de = dwp[l].ent();
                let (so, _) = p[l].sal(a);
                pw.ejecutar_ventana((b - a) * lv[l].w, de.desde(a), de.cbs, so).map_err(ej)?;
            }
            marca!(["p.pw5", "p.pw4", "p.pw3"][l]);
            xch!(&mut p[l]);
        }
        marca!("ramas_p");
        // ---- nivel s4 fundido: Conv.63 + ampliación, y la rama p2 (dw 5x5 + 1x1 con SE), por tiras ----
        // La media del dw sale de las sumas de su entrada sobre rectángulos (Σ_t w_t·S_t): no hace falta recorrer su salida,
        // y ni a183 ni la salida del dw se materializan.
        let (a4, b4) = r(3);
        let (a8, b8) = r(2);
        let (h4, h8, w4) = (lv[3].h, lv[2].h, lv[3].w);
        let grupo5 = |y: usize| match y {
            0 => 0,
            1 => 1,
            y if y == h4 - 2 => 2,
            y if y == h4 - 1 => 3,
            _ => 4,
        };
        let grupo3 = |y: usize| if y == 0 { 0 } else if y == h8 - 1 { 2 } else { 1 };
        let mut ag_add = Agg::nuevo(5, 32);
        ag_add.acumular(&add33, a4, b4, &grupo5)?;
        let mut ag_up = Agg::nuevo(3, 64);
        ag_up.acumular(&a181.ent(), a8, b8, &grupo3)?;
        let mut paquete = ag_add.v.clone();
        paquete.extend_from_slice(&ag_up.v);
        let id = *si;
        *si += 1;
        let tot = com.reducir(id, t, paquete)?;
        let n_add = ag_add.v.len();
        ag_add.v.copy_from_slice(&tot[..n_add]);
        ag_up.v.copy_from_slice(&tot[n_add..]);
        let n4 = npix(3);
        let m: Vec<f64> = (0..32).map(|j| (0..5).map(|g| ag_add.en(g, 0)[j]).sum::<f64>() / n4).collect();
        let w63 = &f.pw["Conv.63"];
        let g4 = f.se["f4"].compuerta(&media_conv(w63, &m));
        let s_add = ag_add.sumas_rect();
        let s_up = ag_up.subir().sumas_rect();
        let dwc = k("Conv.78");
        let sdw = dwc.params.sesgo.as_ref().ok_or_else(|| ej("Conv.78 sin sesgo"))?;
        let mut dwm = vec![0.0f64; 64];
        for (c, dm) in dwm.iter_mut().enumerate() {
            let mut acc = sdw[c] as f64 * n4;
            for ky in 0..5usize {
                for kx in 0..5usize {
                    let tt = ky * 5 + kx;
                    let n_t = ((h4 as isize - (ky as isize - 2).abs()) * (lv[3].w as isize - (kx as isize - 2).abs())) as f64;
                    let sa: f64 = (0..32).map(|j| w63.pesos[c * 32 + j] as f64 * s_add[tt * 32 + j]).sum();
                    let sa183 = (1.0 + g4[c] as f64) * (sa + w63.sesgo[c] as f64 * n_t) + s_up[tt * 64 + c];
                    acc += dwc.params.pesos[c * 25 + tt] as f64 * sa183;
                }
            }
            *dm = acc / n4;
        }
        let gp = f.se["p2"].compuerta(&media_conv(&f.pw["Conv.79"], &dwm));
        marca!("s4.sumas");
        let inst63 = inst_escala(k("Conv.63"), uno_mas(&g4), 0, 0)?;
        let w79 = &f.pw["Conv.79"];
        let pw79 = Pw16::nueva(64, &w79.pesos, Some(&w79.sesgo), Some(&uno_mas(&gp)), false).map_err(ej)?;
        let s4 = dev("s4", S4);
        // Una tira de la cabeza (concat, Conv.82, T1, T2 + sigmoide) para las filas de s4 `[r0, r1)`; necesita p0..p3 en `[r0-1, r1+1)`.
        let wmap = w4 * 4;
        macro_rules! cabeza_tira {
            ($r0:expr, $r1:expr) => {{
                let (r0, r1): (usize, usize) = ($r0, $r1);
                let (wl, wh) = (r0.saturating_sub(1), (r1 + 1).min(h4));
                cab.y82.lo = r0;
                if cab.con_rep {
                    // sin copiar el concat: p3 con su 3x3 (más el sesgo) y p0..p2 por celdas
                    let (so, _) = cab.y82.sal(r0);
                    let p3 = &p[3];
                    cab.c82_p3.ejecutar_filas(h4, w4, r0, r1, p3.datos.como_ref(), p3.lo, p3.cbs(), so, r0).map_err(ej)?;
                    marca!("h_c82p3");
                    cab.rep.sumar_filas(h4, w4, r0, r1, [ent_rep(&p[0]), ent_rep(&p[1]), ent_rep(&p[2])], so, r0).map_err(ej)?;
                } else {
                    cab.cat.lo = wl;
                    // concat: bloque k = p_k ampliado 2^(3-k)
                    for (blk, sh) in [3usize, 2, 1, 0].into_iter().enumerate() {
                        let src = &p[blk];
                        let cc = cab.cat.cbs();
                        for row in wl..wh {
                            let sr = row >> sh;
                            let s = &src.datos.como_ref()[(sr - src.lo) * src.w * B..][..src.w * B];
                            let d = &mut cab.cat.datos.como_mut()[blk * cc + (row - wl) * w4 * B..][..w4 * B];
                            if sh == 0 {
                                d.copy_from_slice(s);
                            } else {
                                for x in 0..w4 {
                                    d[x * B..(x + 1) * B].copy_from_slice(&s[(x >> sh) * B..((x >> sh) + 1) * B]);
                                }
                            }
                        }
                    }
                    marca!("h_concat");
                    let ce = cab.cat.ent();
                    let (so, _) = cab.y82.sal(r0);
                    cab.c82.ejecutar_filas(h4, w4, r0, r1, ce.s, ce.lo, ce.cbs, so, r0).map_err(ej)?;
                }
                marca!("h_conv82");
                let nf = r1 - r0;
                let cbs1 = TIRA * w4 * B;
                let ye = cab.y82.ent();
                cab.i1.ejecutar_ventana(nf, w4, ye.desde(r0), ye.cbs, cab.t1.como_mut(), cbs1, None).map_err(ej)?;
                marca!("h_t1");
                t2_sigmoide(cab.t1.como_ref(), cbs1, &cab.w2, cab.b2, nf, w4, &mut mapa[4 * (r0 - a4) * wmap..]).map_err(ej)?;
                marca!("h_t2_sigm");
            }};
        }
        let (ra, rb) = (a4.saturating_sub(1), (b4 + 1).min(h4));
        let mut hi = ra.saturating_sub(2);
        a183.lo = hi;
        let mut o0 = ra;
        p[3].lo = ra;
        let mut hr0 = a4;
        while o0 < rb {
            let o1 = (o0 + s4).min(rb);
            let (nlo, nhi) = (o0.saturating_sub(2), (o1 + 2).min(h4));
            if nhi > a183.lo + a183.cap {
                let (cbs, w16) = (a183.cbs(), a183.w * B);
                let (d0, d1) = ((nlo - a183.lo) * w16, (hi - a183.lo) * w16);
                let nbk = a183.nb;
                for blk in 0..nbk {
                    a183.datos.como_mut().copy_within(blk * cbs + d0..blk * cbs + d1, blk * cbs);
                }
                a183.lo = nlo;
            }
            marca!("s4.compacta");
            if nhi > hi {
                up4.lo = hi;
                ampliar2(a181, up4, hi, nhi)?;
                marca!("s4.up");
                correr(&inst63, k("Conv.63"), &add33, a183, hi, nhi, Some(&up4.ent()), hi, nhi)?;
                marca!("s4.c63");
                hi = nhi;
            }
            // ventana de p3: se conservan las filas que la cabeza aún necesita
            if o1 > p[3].lo + p[3].cap {
                let keep = hr0.saturating_sub(1).min(o0);
                let w16 = p[3].w * B;
                let (d0, d1) = ((keep - p[3].lo) * w16, (o0 - p[3].lo) * w16);
                p[3].datos.como_mut().copy_within(d0..d1, 0);
                p[3].lo = keep;
            }
            dwt.lo = o0;
            cache.conv(dwc, &a183.ent(), dwt, o0, o1, None)?;
            marca!("s4.dw");
            {
                let de = dwt.ent();
                let (so, _) = p[3].sal(o0);
                pw79.ejecutar_ventana((o1 - o0) * w4, de.desde(o0), de.cbs, so).map_err(ej)?;
            }
            marca!("s4.pw");
            while hr0 < b4 {
                let r1 = (hr0 + TIRA).min(b4);
                if (r1 + 1).min(h4) > o1 {
                    break;
                }
                cabeza_tira!(hr0, r1);
                hr0 = r1;
            }
            o0 = o1;
        }
        marca!("s4");

        com.bar.esperar()?;
        marca!("fin");
        Ok(())
    }
}
