//! Depthwise k×k en NCHWc16 (entrada y salida), con k = 3, 5 y 7 especializados (otros k van por la referencia).
//! Un mosaico de hasta 12 píxeles de salida por fila; los bordes van de uno en uno con dos acumuladores.
#![allow(unsafe_op_in_unsafe_fn)]
use crate::densa::{chequea_ventana, compacta, plegar_afin, valida_params};
use crate::epilogo::Activacion;
use crate::{BLOQUE, Buf64, ErrorRutinas, Geom, Params, bloques, c16_a_nchw, chequea, hay_avx2, hay_avx512, nchw_a_c16, referencia, tam_c16};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
#[cfg(target_arch = "x86_64")]
mod avx2;

/// Tope del ancho de una ventana de `ejecutar_tesela` (las teselas reales miden decenas de columnas).
pub(crate) const TOPE_TESELA: usize = 1 << 20;

/// Multiplicaciones-acumulaciones mínimas de una capa depthwise para repartirla en hilos (~50 us en un hilo).
const MACS_MIN_PAR: usize = 400_000;

/// Región de una llamada: bloques de canales `[cb0, cb1)` y filas de salida `[y0, y1)`.
#[derive(Clone, Copy)]
pub(crate) struct Banda {
    pub cb0: usize,
    pub cb1: usize,
    pub y0: usize,
    pub y1: usize,
    /// `Some` = tesela de columnas de una capa más ancha; `None` = la capa entera.
    pub cols: Option<Cols>,
}

/// Cómo se clasifican las columnas de una tesela: el interior `[lo, hi)` va con el mosaico sin comprobaciones y el resto con
/// el camino de borde, igual que en la capa entera (así el resultado es bit a bit el mismo). `pl` es el relleno izquierdo
/// en coordenadas de la ventana y `[i0, i1)` las columnas de la ventana que son datos de verdad (el borde omite las demás).
#[derive(Clone, Copy)]
pub(crate) struct Cols {
    pub lo: usize,
    pub hi: usize,
    pub pl: usize,
    pub i0: isize,
    pub i1: isize,
}

impl Banda {
    pub(crate) fn completa(bloques: usize, oh: usize) -> Banda {
        Banda { cb0: 0, cb1: bloques, y0: 0, y1: oh, cols: None }
    }
}

/// Punteros que cruzan hilos en `ejecutar_par`.
struct PtrsDw {
    e: *const f32,
    s: *mut f32,
    r: *const f32,
}
// SAFETY: los hilos solo leen `e` y `r`, y escriben regiones disjuntas de `s` (ver `ejecutar_par`).
unsafe impl Sync for PtrsDw {}

/// Capa depthwise (`cin == cout`), pesos empaquetados `[cb][ky][kx][16]`.
pub struct Depthwise {
    g: Geom,
    p: Params,
    pk: Buf64,
    a16: Buf64,
    b16: Buf64,
    /// Ruta de dos filas (`dw3`) activa; el arnés de búsqueda la apaga para medir la ruta general.
    rapida: bool,
}

impl Depthwise {
    pub fn nueva(g: Geom, p: Params) -> Result<Self, ErrorRutinas> {
        if g.cin != g.cout {
            return Err(ErrorRutinas::Forma("depthwise exige cin == cout".into()));
        }
        g.salida(g.kh.max(1), g.kw.max(1))?;
        valida_params(&g, 1, &p)?;
        crate::empaquetado::tomar(crate::prod(&[bloques(g.cin), g.kh, g.kw, BLOQUE]))?;
        // como `ConvDensa::nueva_desde_pesos`, nada de reservas que aborten al rehacer el plan del det
        let mut pk = Buf64::probar_ceros(bloques(g.cin) * g.kh * g.kw * BLOQUE).map_err(ErrorRutinas::SinMemoria)?;
        let d = pk.como_mut();
        for c in 0..g.cin {
            let (cb, j) = (c / BLOQUE, c % BLOQUE);
            for ky in 0..g.kh {
                for kx in 0..g.kw {
                    d[(((cb * g.kh + ky) * g.kw) + kx) * BLOQUE + j] = p.pesos[(c * g.kh + ky) * g.kw + kx];
                }
            }
        }
        let (a, b) = plegar_afin(g.cout, &p);
        let (a16, b16) = (Buf64::probar_desde(&a).map_err(ErrorRutinas::SinMemoria)?, Buf64::probar_desde(&b).map_err(ErrorRutinas::SinMemoria)?);
        Ok(Depthwise { g, p, pk, a16, b16, rapida: true })
    }

    /// Desactiva la ruta de dos filas (solo para comparar contra la ruta general).
    #[doc(hidden)]
    pub fn sin_ruta_dw3(mut self) -> Self {
        self.rapida = false;
        self
    }

    pub fn geom(&self) -> &Geom {
        &self.g
    }

    /// Parámetros con los que se construyó (para volcar la capa a un caché en disco).
    pub fn params(&self) -> &Params {
        &self.p
    }

    pub fn forma_salida(&self, h: usize, w: usize) -> Result<(usize, usize), ErrorRutinas> {
        self.g.salida(h, w)
    }

    fn valida(&self, h: usize, w: usize, ent: usize, sal: usize, res: Option<usize>) -> Result<(usize, usize), ErrorRutinas> {
        let (oh, ow) = self.g.salida(h, w)?;
        chequea("entrada", tam_c16(self.g.cin, h, w), ent)?;
        chequea("salida", tam_c16(self.g.cout, oh, ow), sal)?;
        if let Some(r) = res {
            chequea("residual", tam_c16(self.g.cout, oh, ow), r)?;
        }
        Ok((oh, ow))
    }

    pub fn ejecutar(&self, h: usize, w: usize, entrada: &[f32], salida: &mut [f32], residual: Option<&[f32]>) -> Result<(), ErrorRutinas> {
        let (oh, ow) = self.valida(h, w, entrada.len(), salida.len(), residual.map(|r| r.len()))?;
        #[cfg(target_arch = "x86_64")]
        if hay_avx512() && matches!(self.g.kw, 3 | 5 | 7) {
            // SAFETY: AVX-512F confirmado; `valida` comprobó los tamaños exactos de entrada, salida y residual.
            unsafe {
                let (ci, co) = (h * w * BLOQUE, oh * ow * BLOQUE);
                let r = residual.map_or(std::ptr::null(), |r| r.as_ptr());
                match self.g.kw {
                    3 => self.ejecutar_avx::<3>(h, w, oh, ow, entrada.as_ptr(), ci, salida.as_mut_ptr(), co, r, co, &Banda::completa(bloques(self.g.cin), oh)),
                    5 => self.ejecutar_avx::<5>(h, w, oh, ow, entrada.as_ptr(), ci, salida.as_mut_ptr(), co, r, co, &Banda::completa(bloques(self.g.cin), oh)),
                    _ => self.ejecutar_avx::<7>(h, w, oh, ow, entrada.as_ptr(), ci, salida.as_mut_ptr(), co, r, co, &Banda::completa(bloques(self.g.cin), oh)),
                }
            }
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        if hay_avx2() && matches!(self.g.kw, 3 | 5 | 7) {
            // SAFETY: AVX2+FMA confirmados; `valida` comprobó los tamaños exactos.
            unsafe {
                let (ci, co) = (h * w * BLOQUE, oh * ow * BLOQUE);
                let r = residual.map_or(std::ptr::null(), |r| r.as_ptr());
                match self.g.kw {
                    3 => self.ejecutar_avx2::<3>(h, w, oh, ow, entrada.as_ptr(), ci, salida.as_mut_ptr(), co, r, co, &Banda::completa(bloques(self.g.cin), oh)),
                    5 => self.ejecutar_avx2::<5>(h, w, oh, ow, entrada.as_ptr(), ci, salida.as_mut_ptr(), co, r, co, &Banda::completa(bloques(self.g.cin), oh)),
                    _ => self.ejecutar_avx2::<7>(h, w, oh, ow, entrada.as_ptr(), ci, salida.as_mut_ptr(), co, r, co, &Banda::completa(bloques(self.g.cin), oh)),
                }
            }
            return Ok(());
        }
        self.ejecutar_escalar(h, w, entrada, salida, residual)
    }

    /// Como `ejecutar`, repartida en `hilos` hilos por bloques de canales y bandas de filas de salida con reparto dinámico.
    /// Cada píxel de salida se calcula con el mismo orden de suma sin importar quién lo calcule: el resultado es bit a bit
    /// el de `ejecutar`. Con poco trabajo (menos de `MACS_MIN_PAR`) corre en el hilo que llama.
    pub fn ejecutar_par(&self, h: usize, w: usize, entrada: &[f32], salida: &mut [f32], residual: Option<&[f32]>, hilos: usize) -> Result<(), ErrorRutinas> {
        self.ejecutar_par_con(h, w, entrada, salida, residual, hilos, None)
    }

    /// `ejecutar_par` con un punto de control por tarea (la depthwise no se cortaba
    /// dentro de un lote). Con corte las bandas son de a lo sumo unos 2^30 MAC (dos filas de salida como mínimo; la
    /// depthwise va por memoria, a unos 80 GMAC/s por hilo medidos, así que una banda dura unos 13 ms) y se
    /// reparten también con un solo hilo (en el que llama); si se corta, `ErrorRutinas::Cortado` y la salida queda
    /// incompleta. Sin corte, la ruta de siempre.
    #[allow(clippy::too_many_arguments)]
    pub fn ejecutar_par_con(
        &self,
        h: usize,
        w: usize,
        entrada: &[f32],
        salida: &mut [f32],
        residual: Option<&[f32]>,
        hilos: usize,
        corte: Option<&crate::Corte<'_>>,
    ) -> Result<(), ErrorRutinas> {
        #[cfg(target_arch = "x86_64")]
        if (hilos > 1 || corte.is_some()) && matches!(self.g.kw, 3 | 5 | 7) && (hay_avx512() || hay_avx2()) {
            let (oh, ow) = self.valida(h, w, entrada.len(), salida.len(), residual.map(|r| r.len()))?;
            let nb = bloques(self.g.cin);
            let macs = nb * oh * ow * BLOQUE * self.g.kh * self.g.kw;
            if macs >= MACS_MIN_PAR && oh >= 2 {
                let bandas = (hilos.max(1) * 3).div_ceil(nb).clamp(1, oh / 2);
                let mut alto = oh.div_ceil(bandas).next_multiple_of(2);
                if corte.is_some() {
                    let por_fila = (ow * BLOQUE * self.g.kh * self.g.kw).max(1) as u64;
                    alto = alto.min((((1u64 << 30) / por_fila) as usize).max(2).next_multiple_of(2));
                }
                let mut trabajos: Vec<Banda> = Vec::new();
                for cb in 0..nb {
                    let mut y = 0;
                    while y < oh {
                        trabajos.push(Banda { cb0: cb, cb1: cb + 1, y0: y, y1: (y + alto).min(oh), cols: None });
                        y += alto;
                    }
                }
                if trabajos.len() > 1 {
                    let (ci, co) = (h * w * BLOQUE, oh * ow * BLOQUE);
                    let ptrs = PtrsDw { e: entrada.as_ptr(), s: salida.as_mut_ptr(), r: residual.map_or(std::ptr::null(), |r| r.as_ptr()) };
                    let sig = crate::reparto::Reparto::nuevo(trabajos.len(), hilos.min(trabajos.len()));
                    let cortado = std::sync::atomic::AtomicBool::new(false);
                    let avx512 = hay_avx512();
                    let obra = || {
                        let ptrs = &ptrs;
                        let mut part = sig.participante();
                        loop {
                            if let Some(c) = corte
                                && c.vencido()
                            {
                                cortado.store(true, std::sync::atomic::Ordering::Relaxed);
                                break;
                            }
                            let Some(i) = part.siguiente() else { break };
                            let Some(bd) = trabajos.get(i) else { break };
                            // SAFETY: AVX-512F/AVX2 confirmados arriba; `valida` comprobó los tamaños de entrada, salida y
                            // residual. Dos trabajos distintos escriben filas de salida o bloques de canales disjuntos y
                            // solo leen la entrada y el residual, que no cambian durante la llamada.
                            unsafe {
                                match (avx512, self.g.kw) {
                                    (true, 3) => self.ejecutar_avx::<3>(h, w, oh, ow, ptrs.e, ci, ptrs.s, co, ptrs.r, co, bd),
                                    (true, 5) => self.ejecutar_avx::<5>(h, w, oh, ow, ptrs.e, ci, ptrs.s, co, ptrs.r, co, bd),
                                    (true, _) => self.ejecutar_avx::<7>(h, w, oh, ow, ptrs.e, ci, ptrs.s, co, ptrs.r, co, bd),
                                    (false, 3) => self.ejecutar_avx2::<3>(h, w, oh, ow, ptrs.e, ci, ptrs.s, co, ptrs.r, co, bd),
                                    (false, 5) => self.ejecutar_avx2::<5>(h, w, oh, ow, ptrs.e, ci, ptrs.s, co, ptrs.r, co, bd),
                                    (false, _) => self.ejecutar_avx2::<7>(h, w, oh, ow, ptrs.e, ci, ptrs.s, co, ptrs.r, co, bd),
                                }
                            }
                        }
                    };
                    crate::pool::en_paralelo(hilos.min(trabajos.len()), &obra);
                    if cortado.load(std::sync::atomic::Ordering::Relaxed) {
                        return Err(ErrorRutinas::Cortado);
                    }
                    return Ok(());
                }
            }
        }
        self.ejecutar(h, w, entrada, salida, residual)
    }

    /// Una tesela de `tc` columnas de salida de esta capa (ejecución en profundidad), bit a bit igual a las mismas
    /// columnas de `ejecutar` sobre la capa entera de ancho `w_total`. Solo núcleos 5x5 o 7x7 de paso horizontal 1 (vertical 1 o 2) con relleno igual a
    /// cada lado (`(k-1)/2`) y ancho conservado. `g0` es la columna global de la primera salida de la tesela (puede ser
    /// negativa o pasarse de `w_total`: esas columnas se calculan pero no son datos). La entrada es la ventana de
    /// `tc + k - 1` columnas que empieza en la columna global `g0 - pl`; lo que cae fuera de `0..w_total` no se lee.
    pub fn ejecutar_tesela(&self, h: usize, tc: usize, g0: isize, w_total: usize, entrada: &[f32], salida: &mut [f32]) -> Result<(), ErrorRutinas> {
        let g = &self.g;
        let k = g.kw;
        if !matches!(k, 5 | 7) || g.kh != k || !matches!(g.sh, 1 | 2) || g.sw != 1 || g.pl != (k - 1) / 2 || g.pr != g.pl || tc == 0 || w_total == 0 {
            return Err(ErrorRutinas::Forma("ejecutar_tesela exige un depthwise 5x5 o 7x7 de paso horizontal 1 (vertical 1 o 2) con relleno simétrico".into()));
        }
        let (oh, ow_total) = self.g.salida(h, w_total)?;
        if ow_total != w_total || (g.sh == 1 && oh != h) {
            return Err(ErrorRutinas::Forma("ejecutar_tesela exige que el ancho se conserve (y el alto con paso 1)".into()));
        }
        let ventana = tc.checked_add(k - 1).filter(|&v| v < TOPE_TESELA).ok_or_else(|| ErrorRutinas::Forma("tesela demasiado ancha".into()))?;
        if g0.unsigned_abs() >= 1 << 40 || w_total >= 1 << 40 {
            return Err(ErrorRutinas::Forma("columna global fuera de rango".into()));
        }
        let wt = w_total as isize;
        chequea("entrada", tam_c16(g.cin, h, ventana), entrada.len())?;
        chequea("salida", tam_c16(g.cout, oh, tc), salida.len())?;
        let pl = g.pl as isize;
        // Interior de la capa entera (ancho w_total) en columnas globales, como en `ejecutar_avx`.
        let lo_g = g.pl.min(w_total);
        let hi_g = if w_total + g.pl >= k { (w_total + g.pl - k + 1).min(w_total) } else { 0 };
        let (lo_g, hi_g) = if lo_g < hi_g { (lo_g, hi_g) } else { (w_total, w_total) };
        let local = |c: usize| (c as isize - g0).clamp(0, tc as isize) as usize;
        let cols = Cols { lo: local(lo_g), hi: local(hi_g), pl: 0, i0: (pl - g0).max(0), i1: (wt + pl - g0).min(ventana as isize) };
        let bd = Banda { cb0: 0, cb1: bloques(g.cin), y0: 0, y1: oh, cols: Some(cols) };
        #[cfg(target_arch = "x86_64")]
        {
            let (ci, co) = (h * ventana * BLOQUE, oh * tc * BLOQUE);
            if hay_avx512() {
                // SAFETY: AVX-512F confirmado; los tamaños de entrada y salida se comprobaron arriba. `cols.lo..cols.hi` está
                // dentro de `0..tc` y es interior de la capa entera (toda toma de sus píxeles cae en la ventana), y el borde
                // solo lee las columnas `[i0, i1)` recortadas a la ventana.
                unsafe {
                    match k {
                        5 => self.ejecutar_avx::<5>(h, ventana, oh, tc, entrada.as_ptr(), ci, salida.as_mut_ptr(), co, std::ptr::null(), co, &bd),
                        _ => self.ejecutar_avx::<7>(h, ventana, oh, tc, entrada.as_ptr(), ci, salida.as_mut_ptr(), co, std::ptr::null(), co, &bd),
                    }
                }
                return Ok(());
            }
            if hay_avx2() {
                // SAFETY: AVX2+FMA confirmados; mismas condiciones que arriba.
                unsafe {
                    match k {
                        5 => self.ejecutar_avx2::<5>(h, ventana, oh, tc, entrada.as_ptr(), ci, salida.as_mut_ptr(), co, std::ptr::null(), co, &bd),
                        _ => self.ejecutar_avx2::<7>(h, ventana, oh, tc, entrada.as_ptr(), ci, salida.as_mut_ptr(), co, std::ptr::null(), co, &bd),
                    }
                }
                return Ok(());
            }
        }
        Err(ErrorRutinas::Forma("ejecutar_tesela necesita AVX2 o AVX-512".into()))
    }

    /// Si `ejecutar_tesela` puede correr en esta CPU y con esta `TESELA_ISA`.
    pub fn tesela_disponible() -> bool {
        cfg!(target_arch = "x86_64") && (hay_avx512() || hay_avx2())
    }

    /// Variante con ventana de filas (ver `ConvDensa::ejecutar_ventana`).
    pub fn ejecutar_ventana(
        &self,
        h: usize,
        w: usize,
        entrada: &[f32],
        ent_cbs: usize,
        salida: &mut [f32],
        sal_cbs: usize,
        residual: Option<(&[f32], usize)>,
    ) -> Result<(), ErrorRutinas> {
        let (oh, ow) = self.g.salida(h, w)?;
        let nb = bloques(self.g.cin);
        chequea_ventana("entrada", nb, ent_cbs, crate::prod(&[h, w, BLOQUE]), entrada.len())?;
        chequea_ventana("salida", nb, sal_cbs, crate::prod(&[oh, ow, BLOQUE]), salida.len())?;
        if let Some((r, rc)) = residual {
            chequea_ventana("residual", nb, rc, crate::prod(&[oh, ow, BLOQUE]), r.len())?;
        }
        #[cfg(target_arch = "x86_64")]
        if hay_avx512() && matches!(self.g.kw, 3 | 5 | 7) {
            let (rp, rc) = residual.map_or((std::ptr::null(), 0), |r| (r.0.as_ptr(), r.1));
            // SAFETY: AVX-512F confirmado; `chequea_ventana` comprobó que cada bloque cabe con el paso dado.
            unsafe {
                match self.g.kw {
                    3 => self.ejecutar_avx::<3>(h, w, oh, ow, entrada.as_ptr(), ent_cbs, salida.as_mut_ptr(), sal_cbs, rp, rc, &Banda::completa(bloques(self.g.cin), oh)),
                    5 => self.ejecutar_avx::<5>(h, w, oh, ow, entrada.as_ptr(), ent_cbs, salida.as_mut_ptr(), sal_cbs, rp, rc, &Banda::completa(bloques(self.g.cin), oh)),
                    _ => self.ejecutar_avx::<7>(h, w, oh, ow, entrada.as_ptr(), ent_cbs, salida.as_mut_ptr(), sal_cbs, rp, rc, &Banda::completa(bloques(self.g.cin), oh)),
                }
            }
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        if hay_avx2() && matches!(self.g.kw, 3 | 5 | 7) {
            let (rp, rc) = residual.map_or((std::ptr::null(), 0), |r| (r.0.as_ptr(), r.1));
            // SAFETY: AVX2+FMA confirmados; `chequea_ventana` comprobó los pasos entre bloques.
            unsafe {
                match self.g.kw {
                    3 => self.ejecutar_avx2::<3>(h, w, oh, ow, entrada.as_ptr(), ent_cbs, salida.as_mut_ptr(), sal_cbs, rp, rc, &Banda::completa(bloques(self.g.cin), oh)),
                    5 => self.ejecutar_avx2::<5>(h, w, oh, ow, entrada.as_ptr(), ent_cbs, salida.as_mut_ptr(), sal_cbs, rp, rc, &Banda::completa(bloques(self.g.cin), oh)),
                    _ => self.ejecutar_avx2::<7>(h, w, oh, ow, entrada.as_ptr(), ent_cbs, salida.as_mut_ptr(), sal_cbs, rp, rc, &Banda::completa(bloques(self.g.cin), oh)),
                }
            }
            return Ok(());
        }
        let mut e = vec![0.0f32; tam_c16(self.g.cin, h, w)];
        compacta(entrada, ent_cbs, nb, h * w * BLOQUE, &mut e);
        let r = residual.map(|(r, rc)| {
            let mut v = vec![0.0f32; tam_c16(self.g.cout, oh, ow)];
            compacta(r, rc, nb, oh * ow * BLOQUE, &mut v);
            v
        });
        let mut s = vec![0.0f32; tam_c16(self.g.cout, oh, ow)];
        self.ejecutar_escalar(h, w, &e, &mut s, r.as_deref())?;
        for b in 0..nb {
            salida[b * sal_cbs..b * sal_cbs + oh * ow * BLOQUE].copy_from_slice(&s[b * oh * ow * BLOQUE..(b + 1) * oh * ow * BLOQUE]);
        }
        Ok(())
    }

    pub fn ejecutar_escalar(&self, h: usize, w: usize, entrada: &[f32], salida: &mut [f32], residual: Option<&[f32]>) -> Result<(), ErrorRutinas> {
        let (oh, ow) = self.valida(h, w, entrada.len(), salida.len(), residual.map(|r| r.len()))?;
        let g = &self.g;
        let mut x = vec![0.0; g.cin * h * w];
        c16_a_nchw(entrada, g.cin, h, w, &mut x)?;
        let r = match residual {
            Some(r) => {
                let mut v = vec![0.0; g.cout * oh * ow];
                c16_a_nchw(r, g.cout, oh, ow, &mut v)?;
                Some(v)
            }
            None => None,
        };
        let y = referencia::conv_nchw(g, g.cin, &self.p, h, w, &x, r.as_deref())?;
        nchw_a_c16(&y, g.cout, oh, ow, salida)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn ejecutar_avx<const KW: usize>(&self, h: usize, w: usize, oh: usize, ow: usize, inp: *const f32, cbs_in: usize, out: *mut f32, cbs_out: usize, res: *const f32, cbs_res: usize, bd: &Banda) {
        let g = &self.g;
        let (act, antes) = (self.p.activacion, self.p.residual_antes);
        if KW == 3 && bd.cols.is_none() && self.rapida && w <= crate::dw3::ANCHO_MAX && !crate::sin_o6h() && crate::dw3::elegible(g, act, !res.is_null()) {
            let f = crate::dw3::Forma { h, w, oh, ow, sw: g.sw, pt: g.pt, bloques: bloques(g.cin), cbs_in, cbs_out, cb0: bd.cb0, cb1: bd.cb1, y0: bd.y0, y1: bd.y1 };
            // SAFETY: AVX-512F confirmado por el llamador; los tamaños de entrada/salida los comprobó `valida`/`chequea_ventana`;
            // `pk`, `a16` y `b16` se construyeron con `bloques(cin)` bloques en `nueva`.
            crate::dw3::ejecutar(&f, act, inp, out, self.pk.como_ref().as_ptr(), self.a16.como_ref().as_ptr(), self.b16.como_ref().as_ptr());
            return;
        }
        let (lo, hi, pl, i0, i1) = match bd.cols {
            Some(c) => (c.lo, c.hi, c.pl, c.i0, c.i1),
            None => {
                let lo = g.pl.div_ceil(g.sw).min(ow);
                let hi = if w + g.pl >= KW { ((w + g.pl - KW) / g.sw + 1).min(ow) } else { 0 };
                let (lo, hi) = if lo < hi { (lo, hi) } else { (ow, ow) };
                (lo, hi, g.pl, 0, w as isize)
            }
        };
        let mut filas: Vec<(isize, usize)> = Vec::with_capacity(g.kh);
        for cb in bd.cb0..bd.cb1 {
            let ib = inp.add(cb * cbs_in);
            let ob = out.add(cb * cbs_out);
            let rb = if res.is_null() { std::ptr::null() } else { res.add(cb * cbs_res) };
            let wp = self.pk.como_ref().as_ptr().add(cb * g.kh * KW * BLOQUE);
            let (av, bv) = (_mm512_loadu_ps(self.a16.como_ref().as_ptr().add(cb * BLOQUE)), _mm512_loadu_ps(self.b16.como_ref().as_ptr().add(cb * BLOQUE)));
            for oy in bd.y0..bd.y1 {
                filas.clear();
                for ky in 0..g.kh {
                    let iy = (oy * g.sh + ky) as isize - g.pt as isize;
                    if iy >= 0 && iy < h as isize {
                        filas.push((iy * w as isize, ky));
                    }
                }
                let orow = ob.add(oy * ow * BLOQUE);
                let rrow = if rb.is_null() { std::ptr::null() } else { rb.add(oy * ow * BLOQUE) };
                let mut x = lo;
                while x < hi {
                    let m = if KW >= 5 && g.sw == 1 { [8, 4, 2, 1].into_iter().find(|&m| m <= hi - x).unwrap_or(1) } else { [12, 8, 4, 2, 1].into_iter().find(|&m| m <= hi - x).unwrap_or(1) };
                    let (o, r) = (orow.add(x * BLOQUE), if rrow.is_null() { rrow } else { rrow.add(x * BLOQUE) });
                    let args = (ib, &filas[..], wp, g.sw, pl, x, av, bv, act, antes, o, r);
                    match (if KW == 3 && g.sw == 1 { 1 } else if KW >= 5 && g.sw == 1 { 2 } else { 0 }, m) {
                        (2, 8) => tile_r::<KW, 8>(args),
                        (2, 4) => tile_r::<KW, 4>(args),
                        (2, 2) => tile_r::<KW, 2>(args),
                        (2, _) => tile_r::<KW, 1>(args),
                        (1, 12) => tile_s::<KW, 12, 1>(args),
                        (1, 8) => tile_s::<KW, 8, 1>(args),
                        (1, 4) => tile_s::<KW, 4, 1>(args),
                        (1, 2) => tile_s::<KW, 2, 1>(args),
                        (1, _) => tile_s::<KW, 1, 1>(args),
                        (_, 12) => tile::<KW, 12>(args),
                        (_, 8) => tile::<KW, 8>(args),
                        (_, 4) => tile::<KW, 4>(args),
                        (_, 2) => tile::<KW, 2>(args),
                        _ => tile::<KW, 1>(args),
                    }
                    x += m;
                }
                for (ini, fin) in [(0, lo), (hi, ow)] {
                    let mut x = ini;
                    while x < fin {
                        let m = (fin - x).min(4);
                        let (o, r) = (orow.add(x * BLOQUE), if rrow.is_null() { rrow } else { rrow.add(x * BLOQUE) });
                        let args = (ib, &filas[..], wp, g.sw, pl, x, (i0, i1), av, bv, act, antes, o, r);
                        match m {
                            4 => borde::<KW, 4>(args),
                            3 => borde::<KW, 3>(args),
                            2 => borde::<KW, 2>(args),
                            _ => borde::<KW, 1>(args),
                        }
                        x += m;
                    }
                }
            }
        }
    }
}

/// Mosaico interior de MR píxeles consecutivos desde `x`, sin comprobar bordes.
/// SAFETY: el llamador garantiza que todas las tomas (fila válida, columna x*sw+kx-pl) caen dentro de la imagen y que
/// `o`/`r` admiten MR vectores de 16 f32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn tile<const KW: usize, const MR: usize>(a: (*const f32, &[(isize, usize)], *const f32, usize, usize, usize, __m512, __m512, Activacion, bool, *mut f32, *const f32)) {
    let (ib, filas, wp, sw, pl, x, av, bv, act, antes, o, r) = a;
    let mut acc = [_mm512_setzero_ps(); MR];
    for &(roff, ky) in filas {
        let rp = ib.offset((roff + (x * sw) as isize - pl as isize) * BLOQUE as isize);
        for kx in 0..KW {
            let wv = _mm512_loadu_ps(wp.add((ky * KW + kx) * BLOQUE));
            for m in 0..MR {
                acc[m] = _mm512_fmadd_ps(_mm512_loadu_ps(rp.offset(((m * sw + kx) * BLOQUE) as isize)), wv, acc[m]);
            }
        }
    }
    cerrar_n!(MR, acc, av, bv, act, r, antes, o);
}

/// Hasta MR píxeles de borde contiguos desde `x`, con solo las columnas válidas y dos juegos de acumuladores
/// (según la paridad de la toma) para cortar la cadena de latencia.
/// SAFETY: las filas de `filas` son válidas; las columnas se filtran aquí contra `w`; `o`/`r` admiten MR vectores.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn borde<const KW: usize, const MR: usize>(a: (*const f32, &[(isize, usize)], *const f32, usize, usize, usize, (isize, isize), __m512, __m512, Activacion, bool, *mut f32, *const f32)) {
    let (ib, filas, wp, sw, pl, x, (i0, i1), av, bv, act, antes, o, r) = a;
    let mut acc = [_mm512_setzero_ps(); MR];
    let mut acc2 = [_mm512_setzero_ps(); MR];
    for &(roff, ky) in filas {
        for kx in 0..KW {
            let wv = _mm512_loadu_ps(wp.add((ky * KW + kx) * BLOQUE));
            for m in 0..MR {
                let ix = ((x + m) * sw + kx) as isize - pl as isize;
                if ix >= i0 && ix < i1 {
                    let v = _mm512_loadu_ps(ib.offset((roff + ix) * BLOQUE as isize));
                    if kx & 1 == 0 {
                        acc[m] = _mm512_fmadd_ps(v, wv, acc[m]);
                    } else {
                        acc2[m] = _mm512_fmadd_ps(v, wv, acc2[m]);
                    }
                }
            }
        }
    }
    for m in 0..MR {
        acc[m] = _mm512_add_ps(acc[m], acc2[m]);
    }
    cerrar_n!(MR, acc, av, bv, act, r, antes, o);
}

/// Mosaico interior con reutilización de registros: por fila se cargan los KW pesos una vez y cada vector de entrada
/// se carga una vez y alimenta todas las salidas que lo usan (paso horizontal SW constante).
/// SAFETY: igual que `tile`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn tile_s<const KW: usize, const MR: usize, const SW: usize>(a: (*const f32, &[(isize, usize)], *const f32, usize, usize, usize, __m512, __m512, Activacion, bool, *mut f32, *const f32)) {
    let (ib, filas, wp, _sw, pl, x, av, bv, act, antes, o, r) = a;
    let mut acc = [_mm512_setzero_ps(); MR];
    for &(roff, ky) in filas {
        let rp = ib.offset((roff + (x * SW) as isize - pl as isize) * BLOQUE as isize);
        let mut wv = [_mm512_setzero_ps(); KW];
        for kx in 0..KW {
            wv[kx] = _mm512_loadu_ps(wp.add((ky * KW + kx) * BLOQUE));
        }
        for i in 0..(SW * (MR - 1) + KW) {
            let v = _mm512_loadu_ps(rp.add(i * BLOQUE));
            for kx in 0..KW {
                if i >= kx && (i - kx) % SW == 0 && (i - kx) / SW < MR {
                    let m = (i - kx) / SW;
                    acc[m] = _mm512_fmadd_ps(v, wv[kx], acc[m]);
                }
            }
        }
    }
    cerrar_n!(MR, acc, av, bv, act, r, antes, o);
}

/// Mosaico interior de paso horizontal 1 con los MR+KW-1 vectores de entrada de la fila en registros y las FMA en orden
/// kx-mayor (las MR cadenas de acumulación quedan separadas por MR FMAs): una carga de entrada alimenta hasta KW salidas.
/// SAFETY: igual que `tile` con SW = 1.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn tile_r<const KW: usize, const MR: usize>(a: (*const f32, &[(isize, usize)], *const f32, usize, usize, usize, __m512, __m512, Activacion, bool, *mut f32, *const f32)) {
    let (ib, filas, wp, _sw, pl, x, av, bv, act, antes, o, r) = a;
    let mut acc = [_mm512_setzero_ps(); MR];
    for &(roff, ky) in filas {
        let rp = ib.offset((roff + x as isize - pl as isize) * BLOQUE as isize);
        let mut v = [_mm512_setzero_ps(); 16];
        for i in 0..(MR - 1 + KW) {
            v[i] = _mm512_loadu_ps(rp.add(i * BLOQUE));
        }
        for kx in 0..KW {
            let wv = _mm512_loadu_ps(wp.add((ky * KW + kx) * BLOQUE));
            for m in 0..MR {
                acc[m] = _mm512_fmadd_ps(v[m + kx], wv, acc[m]);
            }
        }
    }
    cerrar_n!(MR, acc, av, bv, act, r, antes, o);
}
