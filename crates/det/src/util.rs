//! Piezas comunes de la cola del detector: tensores por banda con filas fantasma, intercambio de fantasmas entre
//! hilos, sumas globales y compuertas SE.
use franjas::pesos::PesosConv;
use nucleo::{ErrorMotor, Resultado};
use rutinas::{BLOQUE as B, Buf64, ConvDensa, Depthwise, Geom, Params, Precision, bloques, sumar_canal};
use std::collections::HashMap;
use std::sync::{Condvar, Mutex};

pub fn ej(e: impl std::fmt::Display) -> ErrorMotor {
    ErrorMotor::Ejecucion(e.to_string())
}

/// Tensor NCHWc16 de un hilo: filas absolutas `[lo, lo+cap)` (las propias `[a, b)` más filas fantasma).
pub struct Banda {
    pub nb: usize,
    pub w: usize,
    pub h: usize,
    pub a: usize,
    pub b: usize,
    pub lo: usize,
    pub cap: usize,
    pub gt: usize,
    pub gb: usize,
    pub datos: Buf64,
}

impl Banda {
    pub fn nueva(c: usize, w: usize, h: usize, a: usize, b: usize, gt: usize, gb: usize) -> Banda {
        let lo = a.saturating_sub(gt);
        let hi = (b + gb).min(h);
        let nb = bloques(c);
        Banda { nb, w, h, a, b, lo, cap: hi - lo, gt, gb, datos: Buf64::sin_iniciar(nb * (hi - lo) * w * B) }
    }
    /// Misma geometría que `nueva` pero SIN memoria: la presta una ranura (alias por vida útil).
    pub fn vacia(c: usize, w: usize, h: usize, a: usize, b: usize, gt: usize, gb: usize) -> Banda {
        let lo = a.saturating_sub(gt);
        let hi = (b + gb).min(h);
        Banda { nb: bloques(c), w, h, a, b, lo, cap: hi - lo, gt, gb, datos: Buf64::ceros(0) }
    }
    /// Floats que necesita el tensor.
    pub fn necesita(&self) -> usize {
        self.nb * self.cap * self.w * B
    }
    pub fn cbs(&self) -> usize {
        self.cap * self.w * B
    }
    pub fn off(&self, f: usize) -> usize {
        (f - self.lo) * self.w * B
    }
    pub fn ent(&self) -> Ent<'_> {
        Ent { s: self.datos.como_ref(), cbs: self.cbs(), w: self.w, lo: self.lo, hi: self.lo + self.cap, h: self.h, nb: self.nb }
    }
    pub fn sal(&mut self, f: usize) -> (&mut [f32], usize) {
        let (o, c) = (self.off(f), self.cbs());
        (&mut self.datos.como_mut()[o..], c)
    }
}

/// Vista de solo lectura de un tensor (de una banda o completo).
#[derive(Clone, Copy)]
pub struct Ent<'a> {
    pub s: &'a [f32],
    pub cbs: usize,
    pub w: usize,
    pub lo: usize,
    pub hi: usize,
    pub h: usize,
    pub nb: usize,
}

impl<'a> Ent<'a> {
    pub fn completo(s: &'a [f32], nb: usize, h: usize, w: usize) -> Ent<'a> {
        Ent { s, cbs: h * w * B, w, lo: 0, hi: h, h, nb }
    }
    pub fn desde(&self, f: usize) -> &'a [f32] {
        &self.s[(f - self.lo) * self.w * B..]
    }
}

/// Especificación de una capa de la cola.
pub struct Capa {
    pub id: usize,
    pub dw: bool,
    pub k: usize,
    pub s: usize,
    pub pad: usize,
    pub g: Geom,
    pub params: Params,
    /// Pesos s8 `[cout][cin]` y escala por canal de salida, si la capa admite INT8 (1x1 densa de la cola).
    pub q8: Option<(Vec<i8>, Vec<f32>)>,
}

pub enum Inst {
    D(ConvDensa),
    W(Depthwise),
}

#[derive(Default)]
pub struct Cache {
    mapa: HashMap<(usize, usize, usize), Inst>,
    prec: Precision,
    /// Por id de capa: (segundos, FLOP) acumulados; para el perfil por capa.
    pub perfil: Vec<(f64, f64)>,
}

pub(crate) fn ventana(capa: &Capa, o0: usize, o1: usize, h_ent: usize) -> (usize, usize, usize, usize) {
    let ilo = (o0 * capa.s) as isize - capa.pad as isize;
    let ihi = ((o1 - 1) * capa.s + capa.k) as isize - capa.pad as isize;
    let lo = ilo.max(0) as usize;
    let hi = (ihi.min(h_ent as isize)).max(0) as usize;
    (lo, hi, (lo as isize - ilo) as usize, (ihi - hi as isize).max(0) as usize)
}

pub(crate) fn nueva_inst(capa: &Capa, pt: usize, pb: usize, params: Params, prec: Precision) -> Resultado<Inst> {
    let mut g = capa.g;
    g.pt = pt;
    g.pb = pb;
    if capa.dw {
        return Depthwise::nueva(g, params).map(Inst::W).map_err(ej);
    }
    let d = ConvDensa::nueva(g, rutinas::Formato::Nchwc16, params).map_err(ej)?;
    if prec == Precision::Int8 {
        if let Some((q, esc)) = &capa.q8 {
            return Ok(Inst::D(d.con_int8(q, esc).map_err(ej)?));
        }
    }
    Ok(Inst::D(if prec == Precision::Bf16 { d.con_bf16().map_err(ej)? } else { d }))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn correr(inst: &Inst, capa: &Capa, e: &Ent, sal: &mut Banda, o0: usize, o1: usize, res: Option<&Ent>, lo: usize, hi: usize) -> Resultado<()> {
    if lo < e.lo || hi > e.hi {
        return Err(ej(format!("capa {}: filas de entrada {lo}..{hi} fuera de lo disponible {}..{}", capa.id, e.lo, e.hi)));
    }
    if o0 < sal.lo || o1 > sal.lo + sal.cap {
        return Err(ej(format!("capa {}: filas de salida {o0}..{o1} fuera de {}..{}", capa.id, sal.lo, sal.lo + sal.cap)));
    }
    let r = match res {
        Some(r) => {
            if o0 < r.lo || o1 > r.hi {
                return Err(ej("residual fuera de rango"));
            }
            Some((r.desde(o0), r.cbs))
        }
        None => None,
    };
    let (s, sc) = sal.sal(o0);
    match inst {
        Inst::D(c) => c.ejecutar_ventana(hi - lo, e.w, e.desde(lo), e.cbs, s, sc, r),
        Inst::W(c) => c.ejecutar_ventana(hi - lo, e.w, e.desde(lo), e.cbs, s, sc, r),
    }
    .map_err(ej)
}

impl Cache {
    pub fn con_precision(prec: Precision) -> Cache {
        Cache { mapa: HashMap::new(), prec, perfil: Vec::new() }
    }

    /// Ejecuta la capa para las filas de salida `[o0, o1)`.
    pub fn conv(&mut self, capa: &Capa, e: &Ent, sal: &mut Banda, o0: usize, o1: usize, res: Option<&Ent>) -> Resultado<()> {
        if o1 <= o0 {
            return Ok(());
        }
        let (lo, hi, pt, pb) = ventana(capa, o0, o1, e.h);
        let clave = (capa.id, pt, pb);
        if !self.mapa.contains_key(&clave) {
            // el modo ahorro rehace estas instancias en plena llamada (hasta unos 200 KiB por capa)
            let i = nueva_inst(capa, pt, pb, capa.params.probar_clonar().map_err(ej)?, self.prec)?;
            self.mapa.try_reserve(1).map_err(|_| ej(rutinas::memoria::SinMemoria { bytes: (self.mapa.len() + 1) * std::mem::size_of::<Inst>() }))?;
            self.mapa.insert(clave, i);
        }
        let t0 = std::time::Instant::now();
        let r = correr(&self.mapa[&clave], capa, e, sal, o0, o1, res, lo, hi);
        self.anotar(capa, sal.w, o1 - o0, t0.elapsed().as_secs_f64());
        r
    }

    fn anotar(&mut self, capa: &Capa, w: usize, filas: usize, secs: f64) {
        if self.perfil.len() <= capa.id {
            self.perfil.resize(capa.id + 1, (0.0, 0.0));
        }
        let g = &capa.g;
        let por_pix = if capa.dw { g.cout * g.kh * g.kw } else { g.cout * g.cin * g.kh * g.kw };
        let e = &mut self.perfil[capa.id];
        e.0 += secs;
        e.1 += 2.0 * (filas * w) as f64 * por_pix as f64;
    }

    /// Igual, con una escala por canal calculada en esta corrida (sin caché).
    pub fn conv_escala(&mut self, capa: &Capa, escala: Vec<f32>, e: &Ent, sal: &mut Banda, o0: usize, o1: usize, res: Option<&Ent>) -> Resultado<()> {
        if o1 <= o0 {
            return Ok(());
        }
        let (lo, hi, pt, pb) = ventana(capa, o0, o1, e.h);
        let mut p = capa.params.probar_clonar().map_err(ej)?;
        p.escala = Some(escala);
        // Esta capa se re-empaqueta en cada corrida (la escala SE cambia): re-empaquetar también los pesos bf16 costaba más
        // de lo que ahorra, así que se queda en f32.
        let t0 = std::time::Instant::now();
        let inst = nueva_inst(capa, pt, pb, p, Precision::F32)?;
        let r = correr(&inst, capa, e, sal, o0, o1, res, lo, hi);
        self.anotar(capa, sal.w, o1 - o0, t0.elapsed().as_secs_f64());
        r
    }
}

/// Lo que recibe un hilo cuando OTRO abortó la barrera: la causa está en el error de ese otro hilo.
pub(crate) const ABORTADA: &str = "corrida abortada por otro hilo";

/// el error que manda entre los de dos hilos de una misma corrida. «Abortada por otro hilo» solo dice que otro falló:
/// si venía primero, tapaba el «sin memoria» de ese otro y el error llegaba a Python como `RuntimeError`.
pub(crate) fn error_que_manda(a: Resultado<()>, b: Resultado<()>) -> Resultado<()> {
    match (&a, &b) {
        (Ok(()), _) => b,
        (Err(ErrorMotor::Ejecucion(m)), Err(_)) if m.as_str() == ABORTADA => b,
        _ => a,
    }
}

/// Barrera con aborto: si un hilo falla, los demás salen con error en vez de quedar colgados.
pub struct Barrera {
    n: usize,
    est: Mutex<(usize, usize, bool)>,
    cv: Condvar,
}

impl Barrera {
    pub fn nueva(n: usize) -> Barrera {
        Barrera { n, est: Mutex::new((0, 0, false)), cv: Condvar::new() }
    }
    pub fn esperar(&self) -> Resultado<()> {
        let mut g = self.est.lock().map_err(|_| ej("barrera envenenada"))?;
        if g.2 {
            return Err(ej(ABORTADA));
        }
        let gen_ = g.1;
        g.0 += 1;
        if g.0 == self.n {
            g.0 = 0;
            g.1 += 1;
            self.cv.notify_all();
            return Ok(());
        }
        loop {
            g = self.cv.wait(g).map_err(|_| ej("barrera envenenada"))?;
            if g.2 {
                return Err(ej(ABORTADA));
            }
            if g.1 != gen_ {
                return Ok(());
            }
        }
    }
    pub fn abortar(&self) {
        if let Ok(mut g) = self.est.lock() {
            g.2 = true;
        }
        self.cv.notify_all();
    }
    pub fn rearmar(&self) {
        if let Ok(mut g) = self.est.lock() {
            *g = (0, 0, false);
        }
    }
}

pub const MAX_ID: usize = 96;

/// Comunicación entre hilos: fantasmas y sumas, con identificador único por punto del programa.
pub struct Com {
    pub nb: usize,
    pub bar: Barrera,
    fant: Vec<Vec<Mutex<(Vec<f32>, Vec<f32>)>>>,
    sumas: Vec<Vec<Mutex<Vec<f64>>>>,
}

impl Com {
    pub fn nuevo(nb: usize) -> Com {
        Com {
            nb,
            bar: Barrera::nueva(nb),
            fant: (0..MAX_ID).map(|_| (0..nb).map(|_| Mutex::new((vec![], vec![]))).collect()).collect(),
            sumas: (0..MAX_ID).map(|_| (0..nb).map(|_| Mutex::new(vec![])).collect()).collect(),
        }
    }

    /// Publica las filas propias que los vecinos necesitan, espera y copia los fantasmas de `b`.
    pub fn intercambiar(&self, id: usize, t: usize, b: &mut Banda) -> Resultado<()> {
        if self.nb == 1 || (b.gt == 0 && b.gb == 0) {
            return Ok(());
        }
        // Sabotaje 2 del banco: la banda no recibe sus filas fantasma y lee las que quedaron de la llamada anterior.
        #[cfg(feature = "veneno")]
        if entorno::veneno::sabotaje() == 2 {
            return Ok(());
        }
        if id >= MAX_ID {
            return Err(ej("demasiados intercambios"));
        }
        let (w, cbs) = (b.w * B, b.cbs());
        if b.b - b.a < b.gt.max(b.gb) {
            return Err(ej("banda con menos filas que el fantasma"));
        }
        {
            let mut s = self.fant[id][t].lock().map_err(|_| ej("cerrojo"))?;
            s.0.clear();
            s.1.clear();
            // crece con el ancho (hasta unos 200 KiB por capa) y se reserva una vez por corrida del plan. El error sale
            // antes de la barrera: quien llama la aborta y los demás hilos no se quedan esperando
            let (nf, nc) = (b.nb * b.gb * w, b.nb * b.gt * w);
            let falta = |n: usize| ej(rutinas::memoria::SinMemoria { bytes: n.saturating_mul(std::mem::size_of::<f32>()) });
            s.0.try_reserve(nf).map_err(|_| falta(nf))?;
            s.1.try_reserve(nc).map_err(|_| falta(nc))?;
            let d = b.datos.como_ref();
            for blk in 0..b.nb {
                let o = blk * cbs + (b.a - b.lo) * w;
                s.0.extend_from_slice(&d[o..o + b.gb * w]);
                let o = blk * cbs + (b.b - b.gt - b.lo) * w;
                s.1.extend_from_slice(&d[o..o + b.gt * w]);
            }
        }
        self.bar.esperar()?;
        if t > 0 && b.gt > 0 {
            let s = self.fant[id][t - 1].lock().map_err(|_| ej("cerrojo"))?;
            let d = b.datos.como_mut();
            for blk in 0..b.nb {
                let o = blk * cbs + (b.a - b.gt - b.lo) * w;
                d[o..o + b.gt * w].copy_from_slice(&s.1[blk * b.gt * w..(blk + 1) * b.gt * w]);
            }
        }
        if t + 1 < self.nb && b.gb > 0 {
            let s = self.fant[id][t + 1].lock().map_err(|_| ej("cerrojo"))?;
            let d = b.datos.como_mut();
            for blk in 0..b.nb {
                let o = blk * cbs + (b.b - b.lo) * w;
                d[o..o + b.gb * w].copy_from_slice(&s.0[blk * b.gb * w..(blk + 1) * b.gb * w]);
            }
        }
        Ok(())
    }

    /// Suma global (en orden fijo de bandas) de vectores parciales.
    pub fn reducir(&self, id: usize, t: usize, local: Vec<f64>) -> Resultado<Vec<f64>> {
        if self.nb == 1 {
            return Ok(local);
        }
        if id >= MAX_ID {
            return Err(ej("demasiadas sumas"));
        }
        *self.sumas[id][t].lock().map_err(|_| ej("cerrojo"))? = local;
        self.bar.esperar()?;
        let mut tot: Vec<f64> = vec![];
        for k in 0..self.nb {
            let s = self.sumas[id][k].lock().map_err(|_| ej("cerrojo"))?;
            if tot.is_empty() {
                tot = vec![0.0; s.len()];
            }
            for (a, v) in tot.iter_mut().zip(s.iter()) {
                *a += v;
            }
        }
        Ok(tot)
    }
}

/// Compuerta Squeeze-Excite: `Conv(1x1)+ReLU`, `Conv(1x1)`, HardSigmoid.
pub struct Se {
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub alfa: f32,
    pub beta: f32,
}

impl Se {
    pub fn nuevo(p: &franjas::Pesos, fc1: &str, fc2: &str, hs: &str, c: usize, r: usize) -> Resultado<Se> {
        let (a, b) = (p.conv_forma(fc1, [r, c, 1, 1])?, p.conv_forma(fc2, [c, r, 1, 1])?);
        let (alfa, beta) = p.hard_sigmoid(hs)?;
        Ok(Se { w1: a.pesos.clone(), b1: a.sesgo.clone(), w2: b.pesos.clone(), b2: b.sesgo.clone(), alfa, beta })
    }

    /// `media` de `c` valores → compuerta de `c` valores.
    pub fn compuerta(&self, media: &[f64]) -> Vec<f32> {
        let (r, c) = (self.b1.len(), media.len());
        let z: Vec<f64> = (0..r).map(|j| ((0..c).map(|k| self.w1[j * c + k] as f64 * media[k]).sum::<f64>() + self.b1[j] as f64).max(0.0)).collect();
        (0..c)
            .map(|k| {
                let y = (0..r).map(|j| self.w2[k * r + j] as f64 * z[j]).sum::<f64>() + self.b2[k] as f64;
                (self.alfa as f64 * y + self.beta as f64).clamp(0.0, 1.0) as f32
            })
            .collect()
    }
}

/// Media de la salida de una 1x1 a partir de la media de su entrada (la convolución 1x1 es lineal): `W·m + b`.
pub fn media_conv(w: &PesosConv, m: &[f64]) -> Vec<f64> {
    let (o, i) = (w.forma[0], w.forma[1]);
    (0..o).map(|k| (0..i).map(|j| w.pesos[k * i + j] as f64 * m[j]).sum::<f64>() + w.sesgo[k] as f64).collect()
}

/// `1 + g` por canal (para el escalado `x + x·g`).
pub fn uno_mas(g: &[f32]) -> Vec<f32> {
    g.iter().map(|v| 1.0 + v).collect()
}

/// Instancia de una 1x1 (sin ventana vertical) con una escala por canal calculada en esta corrida.
pub fn inst_escala(capa: &Capa, escala: Vec<f32>, pt: usize, pb: usize) -> Resultado<Inst> {
    let mut p = capa.params.probar_clonar().map_err(ej)?;
    p.escala = Some(escala);
    nueva_inst(capa, pt, pb, p, Precision::F32)
}

/// Agregados por grupos de filas para sumar un tensor sobre rectángulos sin recorrerlo otra vez (la media de un
/// depthwise sale de las sumas de su entrada: `Σ_t w_t · S_t`). Por grupo: la suma de canales de sus filas (`k = 0`) y
/// la de los píxeles de las columnas 0, 1, W-2 y W-1 (`k = 1..=4`). Con 5 grupos: las filas 0, 1, H-2, H-1 y el resto.
pub struct Agg {
    pub l: usize,
    pub ng: usize,
    pub v: Vec<f64>,
}

impl Agg {
    pub fn nuevo(ng: usize, l: usize) -> Agg {
        Agg { l, ng, v: vec![0.0; ng * 5 * l] }
    }

    pub fn en(&self, g: usize, k: usize) -> &[f64] {
        &self.v[(g * 5 + k) * self.l..][..self.l]
    }

    /// Suma las filas `[r0, r1)` de `e`; `grupo` dice a qué grupo va la fila `y`.
    pub fn acumular(&mut self, e: &Ent, r0: usize, r1: usize, grupo: &dyn Fn(usize) -> usize) -> Resultado<()> {
        let (w, l) = (e.w, self.l);
        if e.nb * B != l || w < 4 {
            return Err(ej("Agg: forma inesperada"));
        }
        let mut y = r0;
        while y < r1 {
            let g = grupo(y);
            let mut y2 = y + 1;
            while y2 < r1 && grupo(y2) == g {
                y2 += 1;
            }
            let mut acc = vec![0.0f64; l];
            sumar_canal(e.nb, y2 - y, w, e.desde(y), e.cbs, &mut acc).map_err(ej)?;
            for (d, a) in self.v[(g * 5) * l..][..l].iter_mut().zip(&acc) {
                *d += a;
            }
            for yy in y..y2 {
                for (k, x) in [0, 1, w - 2, w - 1].into_iter().enumerate() {
                    for blk in 0..e.nb {
                        let o = blk * e.cbs + (yy - e.lo) * w * B + x * B;
                        let d = &mut self.v[(g * 5 + 1 + k) * l + blk * B..][..B];
                        for (dj, sj) in d.iter_mut().zip(&e.s[o..o + B]) {
                            *dj += *sj as f64;
                        }
                    }
                }
            }
            y = y2;
        }
        Ok(())
    }

    /// De 3 grupos (fila 0, filas 1..H8-2, fila H8-1) de un tensor a media resolución, a los 5 grupos de su ampliación
    /// x2 (vecino más cercano).
    pub fn subir(&self) -> Agg {
        let mut r = Agg::nuevo(5, self.l);
        for (g5, g3, f) in [(0, 0, 1.0), (1, 0, 1.0), (2, 2, 1.0), (3, 2, 1.0), (4, 1, 2.0)] {
            for c in 0..self.l {
                r.v[(g5 * 5) * self.l + c] = 2.0 * f * self.v[(g3 * 5) * self.l + c];
                let (c0, c3) = (f * self.v[(g3 * 5 + 1) * self.l + c], f * self.v[(g3 * 5 + 4) * self.l + c]);
                r.v[(g5 * 5 + 1) * self.l + c] = c0;
                r.v[(g5 * 5 + 2) * self.l + c] = c0;
                r.v[(g5 * 5 + 3) * self.l + c] = c3;
                r.v[(g5 * 5 + 4) * self.l + c] = c3;
            }
        }
        r
    }

    /// Con 5 grupos: `S_t` para las 25 tomas `t = ky·5 + kx` de un depthwise 5x5 con relleno 2 (suma de las entradas que
    /// alcanzan alguna salida por esa toma), `25 × l`.
    pub fn sumas_rect(&self) -> Vec<f64> {
        let l = self.l;
        let mut r = vec![0.0f64; 25 * l];
        for ky in 0..5usize {
            let oy = ky as isize - 2;
            for kx in 0..5usize {
                let ox = kx as isize - 2;
                let dst = &mut r[(ky * 5 + kx) * l..][..l];
                for g in 0..5 {
                    let incl = match g {
                        0 => oy <= 0,
                        1 => oy <= 1,
                        2 => oy >= -1,
                        3 => oy >= 0,
                        _ => true,
                    };
                    if !incl {
                        continue;
                    }
                    for (c, d) in dst.iter_mut().enumerate() {
                        let mut v = self.v[(g * 5) * l + c];
                        if ox >= 1 {
                            v -= self.v[(g * 5 + 1) * l + c];
                        }
                        if ox >= 2 {
                            v -= self.v[(g * 5 + 2) * l + c];
                        }
                        if ox <= -1 {
                            v -= self.v[(g * 5 + 4) * l + c];
                        }
                        if ox <= -2 {
                            v -= self.v[(g * 5 + 3) * l + c];
                        }
                        *d += v;
                    }
                }
            }
        }
        r
    }
}

/// Pasa la memoria de `de` (tensor muerto) a `a` (tensor que nace, sin memoria). Intercambia los `Buf64`: no copia.
pub fn pasar(de: &mut Banda, a: &mut Banda) -> Resultado<()> {
    if a.datos.como_ref().len() != 0 || de.datos.como_ref().len() < a.necesita() {
        return Err(ej("pasar: ranura ocupada o chica"));
    }
    std::mem::swap(&mut de.datos, &mut a.datos);
    Ok(())
}

/// Saca la memoria de la ranura `r` y se la da a `a` (primer inquilino).
pub fn tomar(r: &mut Buf64, a: &mut Banda) -> Resultado<()> {
    if a.datos.como_ref().len() != 0 || r.como_ref().len() < a.necesita() {
        return Err(ej("tomar: ranura ocupada o chica"));
    }
    std::mem::swap(r, &mut a.datos);
    Ok(())
}

/// Devuelve a la ranura `r` la memoria que tenga `a` (si tiene).
pub fn devolver(r: &mut Buf64, a: &mut Banda) {
    if a.datos.como_ref().len() != 0 {
        std::mem::swap(r, &mut a.datos);
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    /// el hilo que recibió «abortada» no tapa el error del que abortó, venga en el orden que venga.
    #[test]
    fn el_error_de_verdad_manda_sobre_abortada() {
        let (ab, sm) = (|| Err(ej(ABORTADA)), || Err(ej("sin memoria para reservar 5 bytes")));
        let es_sm = |r: Resultado<()>| matches!(r, Err(ErrorMotor::Ejecucion(m)) if m.starts_with("sin memoria"));
        let es_ab = |r: Resultado<()>| matches!(r, Err(ErrorMotor::Ejecucion(m)) if m == ABORTADA);
        assert!(es_sm(error_que_manda(ab(), sm())));
        assert!(es_sm(error_que_manda(sm(), ab())));
        assert!(es_sm(error_que_manda(Ok(()), sm())));
        assert!(es_ab(error_que_manda(ab(), Ok(()))));
        assert!(es_ab(error_que_manda(ab(), ab())));
        assert!(error_que_manda(Ok(()), Ok(())).is_ok());
    }
}
