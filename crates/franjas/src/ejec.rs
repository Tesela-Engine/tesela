//! Ejecución de una banda de filas: franjas sucesivas por todas las capas de la fase, con el halo guardado en los
//! búferes de cada tensor (se recalcula solo el calentamiento del inicio de la banda).
use crate::plan::{Estado, Nodo, Tipo, Topologia};
use nucleo::{ErrorMotor, Resultado};
use rutinas::{BLOQUE, Buf64, ConvDensa, Depthwise, EstadoFrente, Precision, maxpool2x2, mul_canal, sumar_canal};
use std::collections::HashMap;

fn ej(e: impl std::fmt::Display) -> ErrorMotor {
    ErrorMotor::Ejecucion(e.to_string())
}

pub enum Inst {
    D(ConvDensa),
    W(Depthwise),
}

/// Datos externos de una fase.
pub struct Ctx<'a> {
    /// Imagen NCHW plana (3·H·W).
    pub x: &'a [f32],
    /// Si no está vacía, la imagen cruda BGR u8 HWC (el frente la normaliza al leerla; `x` queda vacía) con media y desv.
    pub img8: &'a [u8],
    pub norm: [[f32; 3]; 2],
    /// Tensor externo completo NCHWc16 (dw0 en la fase B).
    pub ext: &'a [f32],
    /// Compuerta SE por canal (bloques·16).
    pub compuerta: &'a [f32],
    /// Plazo y bandera de la llamada: se miran antes de cada franja (`None` = sin corte, la ruta de siempre).
    pub corte: Option<&'a rutinas::Corte<'a>>,
}

/// Mensaje del error de un det cortado a mitad.
pub const CORTADO: &str = "det cortado: plazo vencido o llamada cancelada";

/// Rebanadas de salida de una banda para un final: filas `[lo, hi)` de cada plano de bloque, y la tabla de sumas.
pub struct SalidaBanda<'a> {
    pub lo: usize,
    pub hi: usize,
    pub dst: Vec<&'a mut [f32]>,
    pub sumas: Option<&'a mut [f64]>,
}

/// Búferes y cachés de instancias de UN hilo; se reutilizan entre ejecuciones (memoria caliente, plan fijo).
pub struct Hilo {
    bufs: Vec<Buf64>,
    cbs: Vec<usize>,
    cache: Vec<HashMap<(usize, usize), Inst>>,
    frente: Option<EstadoFrente>,
    prec: Precision,
    /// Segundos acumulados por nodo (índice de ) desde el último .
    pub t_nodos: Vec<f64>,
}

impl Hilo {
    /// Segundos del frente por etapa (imagen, Conv.0, Conv.1+Conv.2+maxpool, Conv.3) desde la última lectura; se ponen a cero.
    pub fn t_frente(&mut self) -> Option<[f64; 4]> {
        self.frente.as_mut().map(|f| std::mem::take(&mut f.t))
    }

    /// los búferes crecen con la entrada; uno que no cabe es un error del det, no un aborto.
    pub fn nuevo(topo: &Topologia, caps: &[usize]) -> Resultado<Hilo> {
        let mut bufs = Vec::new();
        let mut cbs = Vec::new();
        for (t, d) in topo.tens.iter().enumerate() {
            let c = caps[t] * d.w * BLOQUE;
            cbs.push(c);
            bufs.push(Buf64::probar_sin_iniciar(c * d.cb()).map_err(sin_memoria)?);
        }
        let cache = (0..topo.capas.len()).map(|_| HashMap::new()).collect();
        let frente = topo.frente.as_ref().map(|f| f.probar_estado()).transpose().map_err(sin_memoria)?;
        Ok(Hilo { bufs, cbs, cache, frente, prec: Precision::F32, t_nodos: vec![0.0; topo.nodos.len()] })
    }

    /// Precisión de las convoluciones densas que este hilo instancie a partir de ahora (con cin >= 16).
    pub fn con_precision(mut self, prec: Precision) -> Hilo {
        self.prec = prec;
        self
    }

    /// Saca las instancias compiladas (no dependen del tamaño de entrada) para heredarlas a otro `Hilo`.
    pub fn tomar_cache(&mut self) -> Vec<HashMap<(usize, usize), Inst>> {
        std::mem::take(&mut self.cache)
    }

    /// Recibe instancias de otro `Hilo` de la misma fase; si la fase no tiene las mismas capas, las descarta.
    pub fn poner_cache(&mut self, c: Vec<HashMap<(usize, usize), Inst>>) {
        if c.len() == self.cache.len() {
            self.cache = c;
        }
    }

    /// Bytes de búfer de este hilo.
    pub fn bytes(&self) -> usize {
        self.bufs.iter().map(|b| b.como_ref().len() * 4).sum()
    }

    /// Procesa la banda del final primario `salidas[0].lo..hi` en franjas de `franja` filas (0 = de una vez).
    pub fn banda(&mut self, topo: &Topologia, ctx: &Ctx, salidas: &mut [SalidaBanda], franja: usize) -> Resultado<()> {
        let lo: Vec<usize> = topo.finales.iter().zip(salidas.iter()).map(|(f, s)| s.lo.min(topo.tens[f.ten].h)).collect();
        if let Some(f) = self.frente.as_mut() {
            f.reiniciar();
        }
        let ini = topo.inicio(&lo);
        let mut st = Estado { base: ini.clone(), hi: ini.clone(), need: ini };
        let mut emitido: Vec<usize> = salidas.iter().map(|s| s.lo).collect();
        let (plo, phi) = (salidas[0].lo, salidas[0].hi);
        let mut tope = plo;
        while tope < phi {
            if ctx.corte.is_some_and(|c| c.vencido()) {
                return Err(ej(CORTADO));
            }
            tope = if franja == 0 { phi } else { (tope + franja).min(phi) };
            let obj: Vec<(usize, usize)> = topo.finales.iter().map(|f| (f.ten, tope * f.mult)).collect();
            topo.demanda(&mut st, &obj);
            for (k, n) in topo.nodos.iter().enumerate() {
                if st.need[n.sal] > st.hi[n.sal] {
                    let t0 = std::time::Instant::now();
                    self.nodo(topo, n, &st, ctx)?;
                    self.t_nodos[k] += t0.elapsed().as_secs_f64();
                }
            }
            st.hi.clone_from(&st.need);
            for (k, f) in topo.finales.iter().enumerate() {
                let hasta = st.hi[f.ten].min(salidas[k].hi);
                if hasta > emitido[k] {
                    self.emitir(topo, &st, f.ten, emitido[k], hasta, &mut salidas[k])?;
                    emitido[k] = hasta;
                }
            }
            let keep = topo.retencion(&st);
            self.desplazar(topo, &mut st, &keep);
        }
        Ok(())
    }

    fn emitir(&mut self, topo: &Topologia, st: &Estado, t: usize, desde: usize, hasta: usize, s: &mut SalidaBanda) -> Resultado<()> {
        let d = &topo.tens[t];
        if desde < st.base[t] {
            return Err(ej(format!("{}: la fila {desde} ya no está en el búfer (base {})", d.nombre, st.base[t])));
        }
        let (w, cb) = (d.w * BLOQUE, d.cb());
        let n = (hasta - desde) * w;
        let buf = self.bufs[t].como_ref();
        for b in 0..cb {
            let src = b * self.cbs[t] + (desde - st.base[t]) * w;
            let dst = (desde - s.lo) * w;
            s.dst[b][dst..dst + n].copy_from_slice(&buf[src..src + n]);
        }
        if let Some(sumas) = s.sumas.as_deref_mut() {
            let c = cb * BLOQUE;
            for r in desde..hasta {
                let off = (r - st.base[t]) * w;
                sumar_canal(cb, 1, d.w, &buf[off..], self.cbs[t], &mut sumas[(r - s.lo) * c..(r - s.lo + 1) * c]).map_err(ej)?;
            }
        }
        Ok(())
    }

    fn desplazar(&mut self, topo: &Topologia, st: &mut Estado, keep: &[usize]) {
        for (t, d) in topo.tens.iter().enumerate() {
            if keep[t] > st.base[t] {
                let w = d.w * BLOQUE;
                let desp = keep[t] - st.base[t];
                let filas = st.hi[t].saturating_sub(keep[t]);
                if filas > 0 {
                    let buf = self.bufs[t].como_mut();
                    for b in 0..d.cb() {
                        let o = b * self.cbs[t];
                        buf.copy_within(o + desp * w..o + (desp + filas) * w, o);
                    }
                }
                st.base[t] = keep[t];
            }
        }
    }

    fn nodo(&mut self, topo: &Topologia, n: &Nodo, st: &Estado, ctx: &Ctx) -> Resultado<()> {
        let o = n.sal;
        let (o0, o1) = (st.hi[o], st.need[o]);
        let ilo = (o0 * n.sh) as isize - n.pt as isize;
        let ihi = ((o1 - 1) * n.sh + n.kh) as isize - n.pt as isize;
        let lo = ilo.max(0) as usize;
        let hi = (ihi.min(n.h_ent as isize)).max(0) as usize;
        let pt_ef = (lo as isize - ilo) as usize;
        let pb_ef = (ihi - hi as isize).max(0) as usize;
        let h_win = hi - lo;
        let wo = topo.tens[o].w;
        let cbs_o = self.cbs[o];
        let off_o = n.blk * cbs_o + (o0 - st.base[o]) * wo * BLOQUE;
        let mut ob = std::mem::take(&mut self.bufs[o]);
        let r = self.nodo_en(topo, n, st, ctx, &mut ob, lo, h_win, pt_ef, pb_ef, o0, o1, off_o);
        self.bufs[o] = ob;
        r.map_err(|e| ej(format!("{} filas {o0}..{o1}: {e}", n.nombre)))
    }

    #[allow(clippy::too_many_arguments)]
    fn nodo_en(&mut self, topo: &Topologia, n: &Nodo, st: &Estado, ctx: &Ctx, ob: &mut Buf64, lo: usize, h_win: usize, pt_ef: usize, pb_ef: usize, o0: usize, o1: usize, off_o: usize) -> Resultado<()> {
        let o = n.sal;
        let cbs_o = self.cbs[o];
        let sal = &mut ob.como_mut()[off_o..];
        let ent_t = |i: usize| -> Resultado<(&[f32], usize)> {
            if lo < st.base[i] || lo + h_win > st.need[i] {
                return Err(ej(format!("entrada {}: filas {lo}..{} fuera de lo disponible {}..{}", topo.tens[i].nombre, lo + h_win, st.base[i], st.need[i])));
            }
            Ok((&self.bufs[i].como_ref()[(lo - st.base[i]) * topo.tens[i].w * BLOQUE..], self.cbs[i]))
        };
        match n.tipo {
            Tipo::Mul => {
                let w = n.w_ent;
                let plano = n.h_ent * w * BLOQUE;
                let nb = topo.tens[o].cb();
                mul_canal(nb, o1 - o0, w, &ctx.ext[o0 * w * BLOQUE..], plano, sal, cbs_o, ctx.compuerta).map_err(ej)
            }
            Tipo::Frente => {
                let f = topo.frente.as_ref().ok_or_else(|| ej("nodo Frente sin frente"))?;
                let est = self.frente.as_mut().ok_or_else(|| ej("hilo sin estado de frente"))?;
                let n_el = (o1 - o0) * topo.tens[o].w * BLOQUE;
                let fuente = if ctx.img8.is_empty() {
                    rutinas::Fuente::F32(ctx.x)
                } else if f.es_gris(ctx.img8.len()) {
                    rutinas::Fuente::Gris { img: ctx.img8, media: ctx.norm[0], desv: ctx.norm[1] }
                } else {
                    rutinas::Fuente::U8 { img: ctx.img8, media: ctx.norm[0], desv: ctx.norm[1] }
                };
                f.filas_fuente(est, fuente, o0, o1, &mut sal[..n_el]).map_err(ej)
            }
            Tipo::MaxPool => {
                let i = n.ent.ok_or_else(|| ej("maxpool sin entrada"))?;
                let (e, ec) = ent_t(i)?;
                maxpool2x2(topo.tens[i].cb(), h_win, topo.tens[i].w, e, ec, sal, cbs_o, pb_ef > 0).map_err(ej)
            }
            Tipo::Tallo | Tipo::Densa | Tipo::Depthwise => {
                let capa = &topo.capas[n.capa];
                let cache = &mut self.cache[n.capa];
                if !cache.contains_key(&(pt_ef, pb_ef)) {
                    let mut g = capa.geom;
                    g.pt = pt_ef;
                    g.pb = pb_ef;
                    let inst = if capa.dw {
                        Inst::W(Depthwise::nueva(g, capa.params.probar_clonar().map_err(ej)?).map_err(ej)?)
                    } else {
                        let d = ConvDensa::nueva(g, capa.fmt, capa.params.probar_clonar().map_err(ej)?).map_err(ej)?;
                        Inst::D(if self.prec == Precision::Bf16 { d.con_bf16().map_err(ej)? } else { d })
                    };
                    cache.insert((pt_ef, pb_ef), inst);
                }
                let inst = &cache[&(pt_ef, pb_ef)];
                let (e, ec): (&[f32], usize) = if n.tipo == Tipo::Tallo {
                    if lo + h_win > n.h_ent || ctx.x.len() < 3 * n.h_ent * n.w_ent {
                        return Err(ej("imagen más chica que la pedida"));
                    }
                    (&ctx.x[lo * n.w_ent..], n.h_ent * n.w_ent)
                } else {
                    ent_t(n.ent.ok_or_else(|| ej("capa sin entrada"))?)?
                };
                let res = match n.res {
                    Some(r) => {
                        if o0 < st.base[r] || o1 > st.need[r] {
                            return Err(ej(format!("residual {}: filas {o0}..{o1} fuera de {}..{}", topo.tens[r].nombre, st.base[r], st.need[r])));
                        }
                        Some((&self.bufs[r].como_ref()[(o0 - st.base[r]) * topo.tens[r].w * BLOQUE..], self.cbs[r]))
                    }
                    None => None,
                };
                let w_in = n.w_ent;
                match inst {
                    Inst::D(c) => c.ejecutar_ventana(h_win, w_in, e, ec, sal, cbs_o, res),
                    Inst::W(c) => c.ejecutar_ventana(h_win, w_in, e, ec, sal, cbs_o, res),
                }
                .map_err(ej)
            }
        }
    }
}

/// La reserva de un búfer del det no cupo.
pub(crate) fn sin_memoria(e: rutinas::memoria::SinMemoria) -> nucleo::ErrorMotor {
    nucleo::ErrorMotor::Ejecucion(format!("det: {e}"))
}
