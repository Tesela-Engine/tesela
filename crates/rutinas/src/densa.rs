//! Convolución densa (incluye 1x1 como GEMM y el tallo con Cin = 3), NCHWc16 de salida.
//!
//! Microkernel de registros tipo BLIS: un bloque de 16 canales de salida (o dos) × un mosaico de píxeles; cada paso
//! carga un vector de pesos por bloque y difunde un escalar de entrada por píxel. 1x1 sin paso ni pad se trata como
//! GEMM sobre H*W píxeles aplanados.
#![allow(unsafe_op_in_unsafe_fn)]
use crate::epilogo::Activacion;
use crate::{BLOQUE, Buf64, ErrorRutinas, Formato, Geom, Params, bloques, c16_a_nchw, chequea, hay_avx2, hay_avx512, nchw_a_c16, referencia, tam_c16};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
#[cfg(target_arch = "x86_64")]
mod avx2;

/// Si una convolución genera menos de `OC_TAREAS_POR_HILO` tareas por hilo (mapas de 7x7 a 15x15), además de filas se
/// reparten los canales de salida, siempre que sus pesos pasen de `OC_PESO_MIN` bytes: así cada hilo lee solo su tramo.
const OC_TAREAS_POR_HILO: usize = 2;
const OC_PESO_MIN: usize = 262_144;
/// Tope del alto/ancho con relleno y del núcleo dilatado: con él, `(alto·ancho + extensión)·16` cabe holgado en `isize`
/// (los desplazamientos de los núcleos) y ninguna suma de `usize` de los núcleos da la vuelta.
const TOPE_EXTENSION: usize = isize::MAX as usize / 64;

/// Punteros que cruzan hilos en `ejecutar_par` (ver la condición de seguridad allí).
struct PtrsPar {
    e: *const f32,
    s: *mut f32,
    r: *const f32,
}
// SAFETY: los hilos solo leen `e` y `r`, y escriben regiones disjuntas de `s` (ver `ejecutar_par`).
unsafe impl Sync for PtrsPar {}

/// Capa densa con pesos empaquetados `[ocb][ky][kx][ci][16]` y epílogo afín `acc*A + B` ya plegado.
pub struct ConvDensa {
    pub(crate) g: Geom,
    pub(crate) fmt: Formato,
    pub(crate) p: Params,
    pub(crate) cieff: usize,
    pk: Buf64,
    /// Pesos en bf16 en pares de K (`[tomas][K/2][16][2]`, ver `bf16.rs`); `Some` = modo bf16.
    pub(crate) pkb: Option<Buf64>,
    /// Modo INT8 (VNNI, ver `int8.rs`): pesos s8 empaquetados, sumas de columnas y escalas por canal.
    pub(crate) q8: Option<Box<crate::int8::Datos8>>,
    pub(crate) a16: Buf64,
    pub(crate) b16: Buf64,
    /// Afín posterior (`y = a2*y + b2`, por canal), sin relleno: para el respaldo escalar.
    posafin: Option<(Vec<f32>, Vec<f32>)>,
    /// Dilatación (alto, ancho); (1, 1) salvo `con_dilatacion`.
    pub(crate) dil: (usize, usize),
}

/// Sub-rango de la salida que recorre una llamada: filas `oy0..oy1` y píxeles `x0..x1` de cada fila.
#[derive(Clone, Copy)]
pub(crate) struct Rango {
    pub(crate) oy0: usize,
    pub(crate) oy1: usize,
    pub(crate) x0: usize,
    pub(crate) x1: usize,
    /// Grupos de bloques de canales de salida que empiezan en `[ob0, ob1)`.
    pub(crate) ob0: usize,
    pub(crate) ob1: usize,
    /// bf16: la entrada ya se convirtió (el llamador la dejó en bf16 compacto con paso `h*w*16`).
    pub(crate) bf_listo: bool,
}

impl Rango {
    pub(crate) const TODO: Rango = Rango { oy0: 0, oy1: usize::MAX, x0: 0, x1: usize::MAX, ob0: 0, ob1: usize::MAX, bf_listo: false };
}

#[derive(Clone, Copy)]
pub(crate) struct Tap {
    pub(crate) in_off: isize,
    pub(crate) w_off: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct K {
    pub(crate) act: Activacion,
    pub(crate) antes: bool,
    pub(crate) ncb: usize,
    pub(crate) nj: usize,
    pub(crate) cbs: usize,
    pub(crate) cls: usize,
    pub(crate) ps: usize,
    /// Desplazamiento (en floats) de `a2`/`b2` respecto de `a`/`b`; 0 = sin afín posterior.
    pub(crate) post: usize,
    /// Modo bf16: `inp` apunta a bf16 (`u16`) y `wp` a pesos bf16 en pares de K.
    pub(crate) bf: bool,
}

pub(crate) fn plegar_afin(cout: usize, p: &Params) -> (Vec<f32>, Vec<f32>) {
    let n = bloques(cout) * BLOQUE;
    let mut a = vec![1.0f32; n];
    let mut b = vec![0.0f32; n];
    for c in 0..cout {
        let e = p.escala.as_ref().map_or(1.0, |v| v[c] as f64);
        let s = p.sesgo.as_ref().map_or(0.0, |v| v[c] as f64);
        let d = p.desplazamiento.as_ref().map_or(0.0, |v| v[c] as f64);
        a[c] = e as f32;
        b[c] = (s * e + d) as f32;
    }
    (a, b)
}

pub(crate) fn valida_params(g: &Geom, cpg: usize, p: &Params) -> Result<(), ErrorRutinas> {
    // Producto con desbordamiento comprobado: una geometría hostil no puede igualar `pesos.len()` dando la vuelta.
    chequea("pesos", crate::prod(&[g.cout, cpg, g.kh, g.kw]), p.pesos.len())?;
    valida_vectores(g, p)
}

/// Sesgo, escala y desplazamiento: un valor por canal de salida.
pub(crate) fn valida_vectores(g: &Geom, p: &Params) -> Result<(), ErrorRutinas> {
    for (que, v) in [("sesgo", &p.sesgo), ("escala", &p.escala), ("desplazamiento", &p.desplazamiento)] {
        if let Some(v) = v {
            chequea(que, g.cout, v.len())?;
        }
    }
    Ok(())
}

impl ConvDensa {
    pub fn nueva(g: Geom, fmt: Formato, mut p: Params) -> Result<Self, ErrorRutinas> {
        let pesos = std::mem::take(&mut p.pesos);
        let mut c = Self::nueva_desde_pesos(g, fmt, &pesos, p)?;
        c.p.pesos = pesos;
        Ok(c)
    }

    /// Como `nueva`, pero los pesos OIHW se leen de `pesos` (sin copiarlos) y `resto.pesos` va vacío: la capa guarda solo el
    /// empaquetado. El respaldo escalar los reconstruye si hace falta.
    pub fn nueva_desde_pesos(g: Geom, fmt: Formato, pesos: &[f32], resto: Params) -> Result<Self, ErrorRutinas> {
        g.salida(g.kh.max(1), g.kw.max(1))?;
        chequea("pesos", crate::prod(&[g.cout, g.cin, g.kh, g.kw]), pesos.len())?;
        valida_vectores(&g, &resto)?;
        let cieff = if fmt == Formato::Nchwc16 { bloques(g.cin) * BLOQUE } else { g.cin };
        let ncob = bloques(g.cout);
        let npk = crate::prod(&[ncob, g.kh, g.kw, cieff, BLOQUE]);
        if npk == usize::MAX {
            return Err(ErrorRutinas::Forma(format!("pesos empaquetados demasiado grandes: {ncob}x{}x{}x{cieff}", g.kh, g.kw)));
        }
        crate::empaquetado::tomar(npk)?;
        // construir una capa es parte de rehacer el plan del det en plena llamada: nada de reservas que aborten
        let mut pk = Buf64::probar_ceros(npk).map_err(ErrorRutinas::SinMemoria)?;
        let d = pk.como_mut();
        for oc in 0..g.cout {
            let (ocb, j) = (oc / BLOQUE, oc % BLOQUE);
            for ci in 0..g.cin {
                for ky in 0..g.kh {
                    for kx in 0..g.kw {
                        let dst = (((ocb * g.kh + ky) * g.kw + kx) * cieff + ci) * BLOQUE + j;
                        d[dst] = pesos[((oc * g.cin + ci) * g.kh + ky) * g.kw + kx];
                    }
                }
            }
        }
        let (a, b) = plegar_afin(g.cout, &resto);
        let (a16, b16) = (Buf64::probar_desde(&a).map_err(ErrorRutinas::SinMemoria)?, Buf64::probar_desde(&b).map_err(ErrorRutinas::SinMemoria)?);
        Ok(ConvDensa { g, fmt, p: resto, cieff, pk, a16, b16, posafin: None, pkb: None, q8: None, dil: (1, 1) })
    }

    /// Suelta la copia de los pesos OIHW (`Params::pesos`): el empaquetado `pk` ya los lleva. El respaldo escalar, `con_bf16`
    /// y `con_int8` los reconstruyen solos. Se llama cuando la capa se queda en f32; `params()` devuelve entonces los pesos vacíos.
    pub fn sin_copia_de_pesos(mut self) -> Self {
        if self.pkb.is_none() && self.q8.is_none() {
            self.p.pesos = Vec::new();
        }
        self
    }

    /// Reconstruye `Params::pesos` desde el empaquetado si se soltaron.
    pub(crate) fn restaurar_pesos(&mut self) -> Result<(), ErrorRutinas> {
        if self.p.pesos.is_empty() {
            self.p.pesos = self.pesos_oihw()?;
        }
        Ok(())
    }

    /// Pesos OIHW leídos del empaquetado f32.
    fn pesos_oihw(&self) -> Result<Vec<f32>, ErrorRutinas> {
        let g = &self.g;
        let pk = self.pk.como_ref();
        let mut v = crate::memoria::ceros::<f32>(g.cout * g.cin * g.kh * g.kw).map_err(ErrorRutinas::SinMemoria)?;
        for oc in 0..g.cout {
            let (ocb, j) = (oc / BLOQUE, oc % BLOQUE);
            for ci in 0..g.cin {
                for ky in 0..g.kh {
                    for kx in 0..g.kw {
                        v[((oc * g.cin + ci) * g.kh + ky) * g.kw + kx] = pk[(((ocb * g.kh + ky) * g.kw + kx) * self.cieff + ci) * BLOQUE + j];
                    }
                }
            }
        }
        Ok(v)
    }

    /// Dilatación del núcleo (f32 y bf16; INT8 la rechaza). Hay que llamarla antes de `con_bf16`/`con_int8`.
    pub fn con_dilatacion(mut self, dh: usize, dw: usize) -> Result<Self, ErrorRutinas> {
        if dh == 0 || dw == 0 {
            return Err(ErrorRutinas::Forma("dilatación en cero".into()));
        }
        if self.pkb.is_some() || self.q8.is_some() {
            return Err(ErrorRutinas::Forma("la dilatación se fija antes de bf16/INT8".into()));
        }
        // `k·d` con desbordamiento comprobado: antes envolvía y una dilatación absurda pasaba este chequeo.
        let ext = |k: usize, d: usize| k.max(1).checked_mul(d).filter(|&v| v <= TOPE_EXTENSION);
        let (Some(eh), Some(ew)) = (ext(self.g.kh, dh), ext(self.g.kw, dw)) else {
            return Err(ErrorRutinas::Forma(format!("dilatación ({dh}, {dw}) demasiado grande para el núcleo")));
        };
        self.dil = (dh, dw);
        self.g.salida_dil(eh, ew, self.dil)?;
        Ok(self)
    }

    pub fn dilatacion(&self) -> (usize, usize) {
        self.dil
    }

    /// Forma de la salida. Además de `Geom::salida_dil` (que satura), exige que la imagen con relleno y el núcleo
    /// dilatado midan a lo sumo `TOPE_EXTENSION`: los núcleos `unsafe` repiten esas cuentas sin comprobar (`d·(k-1)+1`,
    /// `w + pl`, desplazamientos en `isize`) y con valores saturados daban la vuelta (con `kw = 2`, `dw = pr =
    /// usize::MAX` el núcleo leía el píxel -1, antes de la entrada).
    fn salida_d(&self, h: usize, w: usize) -> Result<(usize, usize), ErrorRutinas> {
        let g = &self.g;
        let cabe = |n: usize, a: usize, b: usize| n.checked_add(a).and_then(|v| v.checked_add(b)).is_some_and(|v| v <= TOPE_EXTENSION);
        let nucleo = |d: usize, k: usize| d.checked_mul(k.saturating_sub(1)).and_then(|v| v.checked_add(1)).is_some_and(|v| v <= TOPE_EXTENSION);
        if !cabe(h, g.pt, g.pb) || !cabe(w, g.pl, g.pr) || !nucleo(self.dil.0, g.kh) || !nucleo(self.dil.1, g.kw) {
            return Err(ErrorRutinas::Forma(format!("geometría fuera de rango: {h}x{w} con relleno {:?} y dilatación {:?}", (g.pt, g.pl, g.pb, g.pr), self.dil)));
        }
        self.g.salida_dil(h, w, self.dil)
    }

    /// Añade al epílogo un afín posterior a la activación y al residual: `y = a2*y + b2` por canal de salida.
    pub fn con_posafin(mut self, a2: &[f32], b2: &[f32]) -> Result<Self, ErrorRutinas> {
        chequea("posafin a", self.g.cout, a2.len())?;
        chequea("posafin b", self.g.cout, b2.len())?;
        let n = bloques(self.g.cout) * BLOQUE;
        let mut a = self.a16.como_ref()[..n].to_vec();
        let mut b = self.b16.como_ref()[..n].to_vec();
        for c in 0..n {
            a.push(a2.get(c).copied().unwrap_or(1.0));
            b.push(b2.get(c).copied().unwrap_or(0.0));
        }
        self.a16 = Buf64::desde(&a);
        self.b16 = Buf64::desde(&b);
        self.posafin = Some((a2.to_vec(), b2.to_vec()));
        Ok(self)
    }

    /// Activación del epílogo.
    pub fn activacion(&self) -> Activacion {
        self.p.activacion
    }

    /// Cambia la activación del epílogo (antes del afín posterior, si lo hay).
    pub fn con_activacion(mut self, act: Activacion) -> Self {
        self.p.activacion = act;
        self
    }

    /// Si ya lleva afín posterior.
    pub fn tiene_posafin(&self) -> bool {
        self.posafin.is_some()
    }

    /// Parámetros con los que se construyó (pesos OIHW, sesgo, escala, desplazamiento, activación): permiten volcar la
    /// capa a un caché en disco y reconstruirla con `nueva` + `con_posafin`.
    pub fn params(&self) -> &Params {
        &self.p
    }

    pub fn formato(&self) -> Formato {
        self.fmt
    }

    /// Afín posterior `(a2, b2)` por canal de salida, si lo lleva.
    pub fn posafin(&self) -> Option<(&[f32], &[f32])> {
        self.posafin.as_ref().map(|(a, b)| (a.as_slice(), b.as_slice()))
    }

    pub fn geom(&self) -> &Geom {
        &self.g
    }

    pub fn forma_salida(&self, h: usize, w: usize) -> Result<(usize, usize), ErrorRutinas> {
        self.salida_d(h, w)
    }

    /// Floats de la entrada esperada para una imagen h×w.
    pub fn tam_entrada(&self, h: usize, w: usize) -> usize {
        match self.fmt {
            Formato::Nchwc16 => tam_c16(self.g.cin, h, w),
            Formato::Nchw => crate::prod(&[self.g.cin, h, w]),
        }
    }

    /// Floats de la salida (NCHWc16) para una imagen h×w.
    pub fn tam_salida(&self, h: usize, w: usize) -> Result<usize, ErrorRutinas> {
        let (oh, ow) = self.salida_d(h, w)?;
        Ok(tam_c16(self.g.cout, oh, ow))
    }

    fn valida(&self, h: usize, w: usize, ent: usize, sal: usize, res: Option<usize>) -> Result<(usize, usize), ErrorRutinas> {
        let (oh, ow) = self.salida_d(h, w)?;
        chequea("entrada", self.tam_entrada(h, w), ent)?;
        chequea("salida", tam_c16(self.g.cout, oh, ow), sal)?;
        if let Some(r) = res {
            chequea("residual", tam_c16(self.g.cout, oh, ow), r)?;
        }
        Ok((oh, ow))
    }

    /// Ejecuta con despacho: AVX-512F si existe, si no la referencia escalar.
    pub fn ejecutar(&self, h: usize, w: usize, entrada: &[f32], salida: &mut [f32], residual: Option<&[f32]>) -> Result<(), ErrorRutinas> {
        let (oh, ow) = self.valida(h, w, entrada.len(), salida.len(), residual.map(|r| r.len()))?;
        let _esc = self.escratch_bf16(h, w)?;
        let _cuant = self.scratch_int8(h, w)?;
        #[cfg(target_arch = "x86_64")]
        if hay_avx512() && (self.pkb.is_none() || crate::bf16::hay_bf16()) && (self.q8.is_none() || crate::int8::hay_vnni()) {
            let (ci, co) = (self.cbs_entrada(h, w), oh * ow * BLOQUE);
            if let Some(wp) = self.ancho_relleno(w, ow) {
                let pad = self.rellenar(h, w, wp, entrada, 1)?;
                // SAFETY: como abajo; `pad` tiene nci*h*wp*16 floats y el kernel lee solo dentro de ese plano.
                unsafe {
                    self.ejecutar_avx_r(h, w, oh, ow, pad.como_ref().as_ptr(), h * wp * BLOQUE, salida.as_mut_ptr(), co, residual.map_or(std::ptr::null(), |r| r.as_ptr()), co, &Rango::TODO, wp);
                }
                return Ok(());
            }
            // SAFETY: AVX-512F confirmado; `valida` comprobó que entrada, salida y residual tienen exactamente los
            // tamaños que el kernel recorre para esta forma.
            unsafe {
                self.ejecutar_avx(h, w, oh, ow, entrada.as_ptr(), ci, salida.as_mut_ptr(), co, residual.map_or(std::ptr::null(), |r| r.as_ptr()), co);
            }
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        if hay_avx2() && self.pkb.is_none() && (self.q8.is_none() || crate::int8::hay_vnni()) {
            let (ci, co) = (self.cbs_entrada(h, w), oh * ow * BLOQUE);
            // SAFETY: AVX2+FMA confirmados por `hay_avx2`; mismos tamaños comprobados por `valida` que en AVX-512.
            unsafe {
                self.ejecutar_avx2(h, w, oh, ow, entrada.as_ptr(), ci, salida.as_mut_ptr(), co, residual.map_or(std::ptr::null(), |r| r.as_ptr()), co);
            }
            return Ok(());
        }
        self.ejecutar_escalar(h, w, entrada, salida, residual)
    }

    /// Como `ejecutar`, repartida en `hilos` hilos: filas de salida (o tramos de píxeles si la capa es 1x1 lisa) con
    /// reparto dinámico. f32 y bf16 en paralelo (INT8 va a un hilo). El resultado es bit a bit el de `ejecutar`: cada píxel
    /// de salida se calcula con el mismo orden de reducción sin importar quién lo calcule.
    pub fn ejecutar_par(&self, h: usize, w: usize, entrada: &[f32], salida: &mut [f32], residual: Option<&[f32]>, hilos: usize) -> Result<(), ErrorRutinas> {
        self.ejecutar_par_con(h, w, entrada, salida, residual, hilos, None)
    }

    /// `ejecutar_par` con un punto de control por tarea (cierra §Abierto: la Conv fundida no se podía cortar
    /// dentro de un lote con cancelación sola). Con corte, las tareas son de a lo sumo unos 2^32 MAC (una fila de salida
    /// como mínimo); si se corta, `ErrorRutinas::Cortado` y la salida queda incompleta. Sin corte, la ruta de siempre.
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
        {
            let avx512 = hay_avx512();
            if hilos > 1 && self.q8.is_none() && (if self.pkb.is_some() { crate::bf16::hay_bf16() } else { avx512 || hay_avx2() }) {
                #[cfg(feature = "sonda_tareas")]
                let a0_o25 = crate::sonda_tareas::tsc();
                let (oh, ow) = self.valida(h, w, entrada.len(), salida.len(), residual.map(|r| r.len()))?;
                let _esc = self.escratch_bf16(h, w)?;
                let g = &self.g;
                let plano_1x1 = g.kh == 1 && g.kw == 1 && g.sh == 1 && g.sw == 1 && g.pt + g.pl + g.pb + g.pr == 0;
                // trabajos: (oy0, oy1, x0, x1)
                let mut trabajos: Vec<Rango> = Vec::new();
                if plano_1x1 {
                    let n = h * w;
                    // Trozo mínimo según el trabajo por píxel (~0.5 MFLOP por trabajo, ~2 us): con 2 MFLOP las capas de 4 a 16 MFLOP
                    // (1x1 de 14x14 a 28x28) salían en 1 a 3 trabajos y quedaban casi en serie (25-36 -> 15-17 us por capa).
                    let minimo = (500_000 / (2 * g.cin * g.cout).max(1)).clamp(48, 256);
                    let trozo = n.div_ceil(hilos.saturating_mul(4)).max(minimo).div_ceil(24) * 24;
                    let mut x = 0;
                    while x < n {
                        trabajos.push(Rango { oy0: 0, oy1: 1, x0: x, x1: (x + trozo).min(n), ob0: 0, ob1: usize::MAX, bf_listo: false });
                        x += trozo;
                    }
                } else {
                    let mut porcion = oh.div_ceil(hilos.saturating_mul(3)).max(1);
                    if corte.is_some() {
                        let por_fila = (ow as u64).saturating_mul((g.cin * g.cout * g.kh * g.kw) as u64).max(1);
                        porcion = porcion.min(((1u64 << 32) / por_fila).max(1) as usize);
                    }
                    let mut y = 0;
                    while y < oh {
                        trabajos.push(Rango { oy0: y, oy1: (y + porcion).min(oh), x0: 0, x1: usize::MAX, ob0: 0, ob1: usize::MAX, bf_listo: false });
                        y += porcion;
                    }
                }
                // Pocas filas o pocos píxeles (mapas de 7x7 a 15x15 con cientos de canales): además se reparten los canales de
                // salida, de modo que cada hilo lea solo su tramo de los pesos (con filas, todos leen todos los pesos).
                let oc_tareas = hilos.saturating_mul(OC_TAREAS_POR_HILO);
                if trabajos.len() < oc_tareas && 4 * g.cin * g.cout * g.kh * g.kw >= OC_PESO_MIN {
                    // inicios de los grupos de bloques de la ejecución en serie (en AVX2 todos de 1 bloque)
                    let ncob = bloques(g.cout);
                    let mut inicios = Vec::new();
                    let mut ob = 0;
                    while ob < ncob {
                        inicios.push(ob);
                        ob += if avx512 { grupo_bloques(ncob - ob) } else { 1 };
                    }
                    let k = oc_tareas.div_ceil(trabajos.len()).min(inicios.len()).max(1);
                    if k > 1 {
                        let filas = std::mem::take(&mut trabajos);
                        for j in 0..k {
                            let ob0 = inicios[inicios.len() * j / k];
                            let ob1 = if j + 1 == k { usize::MAX } else { inicios[inicios.len() * (j + 1) / k] };
                            for rg in &filas {
                                trabajos.push(Rango { ob0, ob1, ..*rg });
                            }
                        }
                    }
                }
                if trabajos.len() > 1 {
                    let (mut ci, co) = (self.cbs_entrada(h, w), oh * ow * BLOQUE);
                    let relleno = if avx512 { self.ancho_relleno(w, ow) } else { None };
                    let pad = relleno.map(|wp| self.rellenar(h, w, wp, entrada, hilos)).transpose()?;
                    if let Some(wp) = relleno {
                        ci = h * wp * BLOQUE;
                    }
                    // bf16: la entrada se convierte una sola vez y todas las tareas la comparten. Con entrada grande la
                    // conversión se reparte DENTRO de esta misma llamada (fase 1, barrera, fase 2): sin llamada aparte al pool.
                    let bf = self.pkb.is_some();
                    let mut plan_conv: Option<crate::bf16::PlanConv> = None;
                    let ent_ptr = if bf {
                        let (nci, plano) = (bloques(g.cin), h * w * BLOQUE);
                        // SAFETY: hay_bf16() confirmado arriba; `valida` comprobó que `entrada` trae los nci planos de h*w*16 floats.
                        let pc = unsafe { crate::bf16::plan_conversion(entrada.as_ptr(), ci, nci, plano) };
                        let e = pc.resultado();
                        if nci * plano < (1 << 16) || pc.tareas <= 1 {
                            // SAFETY: igual; cada tarea una vez, en este hilo.
                            for t in 0..pc.tareas {
                                unsafe { pc.tarea(t) };
                            }
                        } else {
                            plan_conv = Some(pc);
                        }
                        ci = plano;
                        for t in trabajos.iter_mut() {
                            t.bf_listo = true;
                        }
                        e
                    } else {
                        pad.as_ref().map_or(entrada.as_ptr(), |p| p.como_ref().as_ptr())
                    };
                    let ptrs = PtrsPar { e: ent_ptr, s: salida.as_mut_ptr(), r: residual.map_or(std::ptr::null(), |r| r.as_ptr()) };
                    let sig = crate::reparto::Reparto::nuevo(trabajos.len(), hilos.min(trabajos.len()));
                    let sigc = crate::reparto::Reparto::nuevo(plan_conv.as_ref().map_or(0, |p| p.tareas), hilos.min(trabajos.len()));
                    let hechas = std::sync::atomic::AtomicUsize::new(0);
                    let cortado = std::sync::atomic::AtomicBool::new(false);
                    #[cfg(feature = "sonda_tareas")]
                    let son = crate::sonda_tareas::Llamada::nueva(
                        a0_o25,
                        [h as u32, w as u32, g.cin as u32, g.cout as u32, g.kh as u32, g.kw as u32, g.sh as u32, bf as u32, residual.is_some() as u32, trabajos.len() as u32, hilos as u32, g.pt as u32],
                    );
                    let obra = || {
                        let ptrs = &ptrs;
                        #[cfg(feature = "sonda_tareas")]
                        let (si, mut prev_o25) = (son.entrar(), crate::sonda_tareas::tsc());
                        if let Some(pc) = &plan_conv {
                            use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
                            let mut partc = sigc.participante();
                            loop {
                                let Some(t) = partc.siguiente() else { break };
                                // Cuenta la tarea aunque `tarea` entrara en pánico: la barrera nunca espera para siempre
                                // (el pánico sigue su camino hasta el pool y la llamada falla).
                                struct Cuenta<'a>(&'a std::sync::atomic::AtomicUsize);
                                impl Drop for Cuenta<'_> {
                                    fn drop(&mut self) {
                                        self.0.fetch_add(1, Release);
                                    }
                                }
                                let _cuenta = Cuenta(&hechas);
                                // SAFETY: AVX512_BF16 confirmado; cada tarea la reclama un solo participante.
                                unsafe { pc.tarea(t) };
                            }
                            // Barrera: quien reclamó una tarea la termina siempre, así que la espera es corta y no hay bloqueo.
                            // Con la reserva sobresuscrita quien la reclamó puede estar sin CPU: tras un rato se cede el turno.
                            let mut giros = 0u32;
                            while hechas.load(Acquire) < pc.tareas {
                                if giros < 4096 {
                                    giros += 1;
                                    std::hint::spin_loop();
                                } else {
                                    std::thread::yield_now();
                                }
                            }
                        }
                        #[cfg(feature = "sonda_tareas")]
                        {
                            let ahora = crate::sonda_tareas::tsc();
                            son.slots[si].conv_c.store(ahora - prev_o25, std::sync::atomic::Ordering::Relaxed);
                            prev_o25 = ahora;
                        }
                        let mut part = sig.participante();
                        loop {
                            if let Some(c) = corte
                                && c.vencido()
                            {
                                cortado.store(true, std::sync::atomic::Ordering::Relaxed);
                                break;
                            }
                            let Some(i) = part.siguiente() else { break };
                            let Some(rg) = trabajos.get(i) else { break };
                            #[cfg(feature = "sonda_tareas")]
                            let ta_o25 = crate::sonda_tareas::tsc();
                            // SAFETY: AVX-512F/AVX2 confirmados arriba; `valida` comprobó los tamaños de entrada, salida y
                            // residual. Dos trabajos distintos escriben filas (o tramos de píxeles) disjuntas de la salida
                            // y solo leen la entrada y el residual, que no cambian durante la llamada.
                            unsafe {
                                if avx512 {
                                    self.ejecutar_avx_r(h, w, oh, ow, ptrs.e, ci, ptrs.s, co, ptrs.r, co, rg, relleno.unwrap_or(0));
                                } else {
                                    self.ejecutar_avx2_r(h, w, oh, ow, ptrs.e, ci, ptrs.s, co, ptrs.r, co, rg);
                                }
                            }
                            #[cfg(feature = "sonda_tareas")]
                            {
                                use std::sync::atomic::Ordering::Relaxed;
                                let tb = crate::sonda_tareas::tsc();
                                let sl = &son.slots[si];
                                sl.espera_c.fetch_add(ta_o25 - prev_o25, Relaxed);
                                sl.tareas_c.fetch_add(tb - ta_o25, Relaxed);
                                sl.prep_c.fetch_add(crate::sonda_tareas::toma(&crate::sonda_tareas::PREP), Relaxed);
                                sl.borde_c.fetch_add(crate::sonda_tareas::toma(&crate::sonda_tareas::BORDE), Relaxed);
                                sl.ntar.fetch_add(1, Relaxed);
                                prev_o25 = tb;
                            }
                        }
                        #[cfg(feature = "sonda_tareas")]
                        son.slots[si].fin.store(crate::sonda_tareas::tsc(), std::sync::atomic::Ordering::Relaxed);
                    };
                    let n = hilos.min(trabajos.len());
                    #[cfg(feature = "sonda_tareas")]
                    son.t0.store(crate::sonda_tareas::tsc(), std::sync::atomic::Ordering::Relaxed);
                    crate::pool::en_paralelo(n, &obra);
                    #[cfg(feature = "sonda_tareas")]
                    crate::sonda_tareas::cerrar(&son, crate::sonda_tareas::tsc());
                    if cortado.load(std::sync::atomic::Ordering::Relaxed) {
                        return Err(ErrorRutinas::Cortado);
                    }
                    return Ok(());
                }
            }
        }
        self.ejecutar(h, w, entrada, salida, residual)
    }

    /// Ancho del plano con columnas de relleno (ceros) si compensa: con dilataciones grandes casi todos los píxeles
    /// quedan en el borde y irían de uno en uno (microkernel de 1 píxel, ~2.5x más lento por toma). Con el relleno
    /// todos usan el mosaico completo, a costa de multiplicar por cero las tomas fuera de la imagen; solo se usa si al
    /// menos el 45 % de las tomas son útiles. Solo AVX-512, f32, NCHWc16.
    fn ancho_relleno(&self, w: usize, ow: usize) -> Option<usize> {
        let g = &self.g;
        if self.fmt != Formato::Nchwc16 || self.pkb.is_some() || self.q8.is_some() || g.pl == 0 || ow < 4 {
            return None;
        }
        let ekw = self.dil.1 * (g.kw - 1) + 1;
        let lo = g.pl.div_ceil(g.sw).min(ow);
        let hi = if w + g.pl >= ekw { ((w + g.pl - ekw) / g.sw + 1).min(ow) } else { 0 };
        let interior = hi.saturating_sub(lo);
        if ow - interior < 2 {
            return None;
        }
        let mut utiles = 0usize;
        for kx in 0..g.kw {
            for x in 0..ow {
                let ix = (x * g.sw + kx * self.dil.1) as isize - g.pl as isize;
                if ix >= 0 && (ix as usize) < w {
                    utiles += 1;
                }
            }
        }
        if utiles * 100 < 45 * ow * g.kw {
            return None;
        }
        Some((ow - 1) * g.sw + ekw)
    }

    /// bytes del plano con relleno que `ejecutar`/`ejecutar_par` pueden reservar en una llamada con entrada
    /// `h x w` (0 si esta forma no lo usa), para que quien llama los cuente en el presupuesto antes.: y, en bf16, el
    /// búfer del hilo con la entrada convertida (2 B por elemento NCHWc16), que crece con la entrada.
    pub fn bytes_trabajo(&self, h: usize, w: usize) -> usize {
        let Ok((_, ow)) = self.forma_salida(h, w) else { return 0 };
        let relleno = self.ancho_relleno(w, ow).map_or(0, |wp| bloques(self.g.cin).saturating_mul(h).saturating_mul(wp).saturating_mul(BLOQUE * 4));
        let bf = if self.pkb.is_some() { bloques(self.g.cin).saturating_mul(h).saturating_mul(w).saturating_mul(BLOQUE * 2).saturating_add(128) } else { 0 };
        relleno.saturating_add(bf)
    }

    /// en bf16, el búfer del hilo para la entrada convertida crece aquí, con reserva falible, y la guarda lo suelta
    /// al terminar la llamada si pasa de lo que el hilo puede retener.
    fn escratch_bf16(&self, h: usize, w: usize) -> Result<Option<crate::bf16::GuardaEscratch>, ErrorRutinas> {
        if self.pkb.is_none() {
            return Ok(None);
        }
        let n = bloques(self.g.cin).checked_mul(h).and_then(|x| x.checked_mul(w)).and_then(|x| x.checked_mul(BLOQUE));
        let n = n.ok_or(ErrorRutinas::SinMemoria(crate::memoria::SinMemoria { bytes: usize::MAX }))?;
        crate::bf16::asegurar_escratch(n).map_err(ErrorRutinas::SinMemoria)?;
        Ok(Some(crate::bf16::GuardaEscratch))
    }

    /// en INT8, los búferes del hilo de la entrada cuantizada crecen aquí, con reserva falible (antes, `resize` dentro
    /// del núcleo), y la guarda los suelta al terminar la llamada si pasan de lo que el hilo puede retener.
    fn scratch_int8(&self, h: usize, w: usize) -> Result<Option<crate::int8::GuardaCuant>, ErrorRutinas> {
        if self.q8.is_none() {
            return Ok(None);
        }
        let npx = h.checked_mul(w).ok_or(ErrorRutinas::SinMemoria(crate::memoria::SinMemoria { bytes: usize::MAX }))?;
        crate::int8::asegurar_cuant(npx, self.cieff / BLOQUE).map_err(ErrorRutinas::SinMemoria)?;
        Ok(Some(crate::int8::GuardaCuant))
    }

    /// Copia la entrada NCHWc16 a un plano con `pl` columnas de ceros a la izquierda y ancho total `wp`.
    /// el plano crece con la entrada; si no cabe es un error de la llamada (una reserva por llamada, como antes).
    fn rellenar(&self, h: usize, w: usize, wp: usize, entrada: &[f32], hilos: usize) -> Result<Buf64, ErrorRutinas> {
        let nci = bloques(self.g.cin);
        let pl = self.g.pl;
        let mut b = Buf64::probar_sin_iniciar(nci * h * wp * BLOQUE).map_err(ErrorRutinas::SinMemoria)?;
        let copia = w.min(wp.saturating_sub(pl));
        let filas = nci * h;
        let dst = b.como_mut();
        let dst_ptr = PtrsPar { e: entrada.as_ptr(), s: dst.as_mut_ptr(), r: std::ptr::null() };
        let dp = &dst_ptr;
        let trabajo = |i: usize| {
            let (cb, y) = (i / h, i % h);
            // SAFETY: la fila `i` del destino (wp*16 floats) es exclusiva de esta tarea; la fuente es de solo lectura y la
            // fila (cb, y) existe porque `entrada` tiene nci*h*w*16 floats (comprobado por `valida`).
            unsafe {
                let d = std::slice::from_raw_parts_mut(dp.s.add(i * wp * BLOQUE), wp * BLOQUE);
                let o = std::slice::from_raw_parts(dp.e.add((cb * h + y) * w * BLOQUE), copia * BLOQUE);
                d[..pl * BLOQUE].fill(0.0);
                d[pl * BLOQUE..(pl + copia) * BLOQUE].copy_from_slice(o);
                d[(pl + copia) * BLOQUE..].fill(0.0);
            }
        };
        crate::por_tareas(filas, if filas * wp * BLOQUE >= 1 << 16 { hilos } else { 1 }, &trabajo);
        Ok(b)
    }

    pub(crate) fn posoff(&self) -> usize {
        if self.posafin.is_some() { bloques(self.g.cout) * BLOQUE } else { 0 }
    }

    fn cbs_entrada(&self, h: usize, w: usize) -> usize {
        match self.fmt {
            Formato::Nchwc16 => h * w * BLOQUE,
            Formato::Nchw => h * w,
        }
    }

    /// Variante con ventana de filas: `entrada`, `salida` y `residual` empiezan en la primera fila de la ventana del
    /// bloque (o canal) 0 y los bloques siguientes están a `*_cbs` floats (>= filas·ancho·16; en Nchw, >= filas·ancho).
    /// Permite que varias capas compartan búferes con más filas que la ventana que se procesa.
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
        let (oh, ow) = self.salida_d(h, w)?;
        let (nci, pu) = match self.fmt {
            Formato::Nchwc16 => (bloques(self.g.cin), BLOQUE),
            Formato::Nchw => (self.g.cin, 1),
        };
        let nco = bloques(self.g.cout);
        chequea_ventana("entrada", nci, ent_cbs, crate::prod(&[h, w, pu]), entrada.len())?;
        chequea_ventana("salida", nco, sal_cbs, crate::prod(&[oh, ow, BLOQUE]), salida.len())?;
        if let Some((r, rc)) = residual {
            chequea_ventana("residual", nco, rc, crate::prod(&[oh, ow, BLOQUE]), r.len())?;
        }
        // la ventana (det por franjas y cola) convertía a bf16 y cuantizaba a INT8 en búferes del hilo que crecían
        // con `resize` dentro del núcleo (aborto si no cabía) y no se soltaban; ahora crecen aquí, falibles, como en `ejecutar`.
        let _esc = self.escratch_bf16(h, w)?;
        let _cuant = self.scratch_int8(h, w)?;
        #[cfg(target_arch = "x86_64")]
        if hay_avx512() && (self.pkb.is_none() || crate::bf16::hay_bf16()) && (self.q8.is_none() || crate::int8::hay_vnni()) {
            // SAFETY: AVX-512F confirmado; `chequea_ventana` comprobó que cada bloque de entrada, salida y residual
            // cabe en su rebanada con el paso entre bloques dado.
            unsafe {
                self.ejecutar_avx(
                    h,
                    w,
                    oh,
                    ow,
                    entrada.as_ptr(),
                    ent_cbs,
                    salida.as_mut_ptr(),
                    sal_cbs,
                    residual.map_or(std::ptr::null(), |r| r.0.as_ptr()),
                    residual.map_or(0, |r| r.1),
                );
            }
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        if hay_avx2() && self.pkb.is_none() && (self.q8.is_none() || crate::int8::hay_vnni()) {
            // SAFETY: AVX2+FMA confirmados; `chequea_ventana` comprobó los pasos entre bloques.
            unsafe {
                self.ejecutar_avx2(h, w, oh, ow, entrada.as_ptr(), ent_cbs, salida.as_mut_ptr(), sal_cbs, residual.map_or(std::ptr::null(), |r| r.0.as_ptr()), residual.map_or(0, |r| r.1));
            }
            return Ok(());
        }
        // Respaldo: compacta la ventana, usa la referencia y reparte.
        let mut e = vec![0.0f32; self.tam_entrada(h, w)];
        compacta(entrada, ent_cbs, nci, h * w * pu, &mut e);
        let r = residual.map(|(r, rc)| {
            let mut v = vec![0.0f32; tam_c16(self.g.cout, oh, ow)];
            compacta(r, rc, nco, oh * ow * BLOQUE, &mut v);
            v
        });
        let mut s = vec![0.0f32; tam_c16(self.g.cout, oh, ow)];
        self.ejecutar_escalar(h, w, &e, &mut s, r.as_deref())?;
        for b in 0..nco {
            salida[b * sal_cbs..b * sal_cbs + oh * ow * BLOQUE].copy_from_slice(&s[b * oh * ow * BLOQUE..(b + 1) * oh * ow * BLOQUE]);
        }
        Ok(())
    }

    /// Respaldo escalar: convierte a NCHW, aplica la referencia y vuelve a NCHWc16.
    pub fn ejecutar_escalar(&self, h: usize, w: usize, entrada: &[f32], salida: &mut [f32], residual: Option<&[f32]>) -> Result<(), ErrorRutinas> {
        let (oh, ow) = self.valida(h, w, entrada.len(), salida.len(), residual.map(|r| r.len()))?;
        let g = &self.g;
        let x = match self.fmt {
            Formato::Nchw => entrada.to_vec(),
            Formato::Nchwc16 => {
                let mut x = vec![0.0; g.cin * h * w];
                c16_a_nchw(entrada, g.cin, h, w, &mut x)?;
                x
            }
        };
        let mut x = x;
        if self.pkb.is_some() {
            crate::bf16::redondea_bf16(&mut x);
        }
        if self.q8.is_some() {
            let pre = self.q8.as_ref().and_then(|d| d.pre.as_ref()).map(|(a, b)| (&a.como_ref()[..g.cin], &b.como_ref()[..g.cin]));
            crate::int8::cuantiza_desc_nchw(&mut x, g.cin, h * w, pre);
        }
        let r = match residual {
            Some(r) => {
                let mut v = vec![0.0; g.cout * oh * ow];
                c16_a_nchw(r, g.cout, oh, ow, &mut v)?;
                Some(v)
            }
            None => None,
        };
        let completa;
        let p = if self.p.pesos.is_empty() {
            completa = Params { pesos: self.pesos_oihw()?, ..self.p.clone() };
            &completa
        } else {
            &self.p
        };
        let mut y = referencia::conv_nchw_dil(g, 1, p, h, w, &x, r.as_deref(), self.dil)?;
        if let Some((a2, b2)) = &self.posafin {
            for (c, plano) in y.chunks_exact_mut(oh * ow).enumerate() {
                for v in plano {
                    *v = (*v as f64 * a2[c] as f64 + b2[c] as f64) as f32;
                }
            }
        }
        nchw_a_c16(&y, g.cout, oh, ow, salida)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn ejecutar_avx(&self, h: usize, w: usize, oh: usize, ow: usize, inp: *const f32, cbs_in: usize, out: *mut f32, cbs_out: usize, res: *const f32, cbs_res: usize) {
        self.ejecutar_avx_r(h, w, oh, ow, inp, cbs_in, out, cbs_out, res, cbs_res, &Rango::TODO, 0)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn ejecutar_avx2(&self, h: usize, w: usize, oh: usize, ow: usize, inp: *const f32, cbs_in: usize, out: *mut f32, cbs_out: usize, res: *const f32, cbs_res: usize) {
        self.ejecutar_avx2_r(h, w, oh, ow, inp, cbs_in, out, cbs_out, res, cbs_res, &Rango::TODO)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn ejecutar_avx_r(&self, h: usize, w: usize, oh: usize, ow: usize, inp: *const f32, cbs_in: usize, out: *mut f32, cbs_out: usize, res: *const f32, cbs_res: usize, rg: &Rango, wpad: usize) {
        let (dh, dw) = self.dil;
        let ekw = dw * (self.g.kw - 1) + 1;
        if self.q8.is_some() {
            return self.ejecutar_int8(h, w, inp, cbs_in, out, cbs_out, res, cbs_res);
        }
        #[cfg(feature = "sonda_tareas")]
        let s0_o25 = crate::sonda_tareas::tsc();
        let g = &self.g;
        let bf = self.pkb.is_some();
        // bf16: convierte la entrada de la capa a bf16 compacto (mismo NCHWc16, paso entre bloques = plano) y sigue
        // con ese puntero; todos los desplazamientos de entrada se cuentan en elementos (16 por píxel y bloque).
        let (inp, cbs_in) = if bf && !rg.bf_listo {
            let nci = bloques(g.cin);
            (crate::bf16::convierte_entrada(inp, cbs_in, nci, h * w * BLOQUE), h * w * BLOQUE)
        } else {
            (inp, cbs_in)
        };
        let plano_1x1 = g.kh == 1 && g.kw == 1 && g.sh == 1 && g.sw == 1 && g.pt + g.pl + g.pb + g.pr == 0;
        // 1x1 liso: una sola "fila" de h*w píxeles.
        let (hh, ww, oh, ow) = if plano_1x1 { (1, h * w, 1, h * w) } else { (h, w, oh, ow) };
        let (ww, pl) = if wpad > 0 { (wpad, 0) } else { (ww, g.pl) };
        let (pu, k) = match self.fmt {
            Formato::Nchwc16 => (16usize, K { act: self.p.activacion, antes: self.p.residual_antes, ncb: bloques(g.cin), nj: 16, cbs: cbs_in, cls: 1, ps: g.sw * 16, post: self.posoff(), bf }),
            Formato::Nchw => (1usize, K { act: self.p.activacion, antes: self.p.residual_antes, ncb: g.cin, nj: 1, cbs: cbs_in, cls: 0, ps: g.sw, post: self.posoff(), bf: false }),
        };
        let ncob = bloques(g.cout);
        let panel = g.kh * g.kw * self.cieff * BLOQUE;
        let lo = pl.div_ceil(g.sw).min(ow);
        let hi = if ww + pl >= ekw { ((ww + pl - ekw) / g.sw + 1).min(ow) } else { 0 };
        let (lo, hi) = if lo < hi { (lo, hi) } else { (ow, ow) };
        let mut taps: Vec<Tap> = Vec::with_capacity(g.kh * g.kw);
        // tomas de UN píxel de borde (a lo sumo kh*kw, acotado por los pesos); se generan por píxel, no por fila
        let mut bt: Vec<Tap> = Vec::with_capacity(g.kh * g.kw);
        #[cfg(feature = "sonda_tareas")]
        crate::sonda_tareas::suma(&crate::sonda_tareas::PREP, crate::sonda_tareas::tsc() - s0_o25);
        for oy in rg.oy0..rg.oy1.min(oh) {
            #[cfg(feature = "sonda_tareas")]
            let r0_o25 = crate::sonda_tareas::tsc();
            taps.clear();
            for ky in 0..g.kh {
                let iy = (oy * g.sh + ky * dh) as isize - g.pt as isize;
                if iy < 0 || iy >= hh as isize {
                    continue;
                }
                for kx in 0..g.kw {
                    // sin `- pl`: va en la base del mosaico (ver abajo)
                    taps.push(Tap { in_off: (iy * ww as isize + (kx * dw) as isize) * pu as isize, w_off: (ky * g.kw + kx) * self.cieff * BLOQUE });
                }
            }
            #[cfg(feature = "sonda_tareas")]
            crate::sonda_tareas::suma(&crate::sonda_tareas::PREP, crate::sonda_tareas::tsc() - r0_o25);
            let mut ob = 0;
            while ob < ncob {
                let nb = grupo_bloques(ncob - ob);
                // Los grupos de bloques son los de la ejecución en serie; cada tarea hace los que EMPIEZAN en su rango, así
                // el resultado es bit a bit el mismo repartan como se repartan.
                if ob < rg.ob0 || ob >= rg.ob1 {
                    ob += nb;
                    continue;
                }
                let ptr = |base: *const f32, paso: usize, n: usize| base.add((ob + n) * paso);
                let pesos = self.pkb.as_ref().unwrap_or(&self.pk).como_ref().as_ptr();
                let wp: [*const f32; 4] = core::array::from_fn(|n| if n < nb { avanza(pesos, (ob + n) * panel, bf) } else { std::ptr::null() });
                let ap: [*const f32; 4] = core::array::from_fn(|n| if n < nb { ptr(self.a16.como_ref().as_ptr(), BLOQUE, n) } else { std::ptr::null() });
                let bp: [*const f32; 4] = core::array::from_fn(|n| if n < nb { ptr(self.b16.como_ref().as_ptr(), BLOQUE, n) } else { std::ptr::null() });
                let op = |x: usize| -> [*mut f32; 4] { core::array::from_fn(|n| if n < nb { out.add((ob + n) * cbs_out + (oy * ow + x) * BLOQUE) } else { std::ptr::null_mut() }) };
                let rp = |x: usize| -> [*const f32; 4] {
                    core::array::from_fn(|n| if n < nb && !res.is_null() { res.add((ob + n) * cbs_res + (oy * ow + x) * BLOQUE) } else { std::ptr::null() })
                };
                // trozos en K: el panel de pesos de un trozo (todas las tomas × nb bloques) cabe en L1
                let ncb = k.ncb;
                let cbc = if self.fmt == Formato::Nchw { ncb } else { (PRESUPUESTO_PESOS / (g.kh * g.kw * nb * if bf { 512 } else { 1024 })).clamp(1, ncb) };
                let nchunks = ncb.div_ceil(cbc);
                let cbc = ncb.div_ceil(nchunks);
                // interior, por segmentos de píxeles para que la entrada del segmento resida en L2
                let mut seg = lo.max(rg.x0);
                while seg < hi.min(rg.x1) {
                    let seg_fin = (seg + MC_PIXELES).min(hi.min(rg.x1));
                    for c in 0..nchunks {
                        let (cb0, cb1) = (c * cbc, ((c + 1) * cbc).min(ncb));
                        let fase = Fase { cb0, cb1, ini: c > 0, fin: c + 1 == nchunks };
                        let mut x = seg;
                        while x < seg_fin {
                            let rest = seg_fin - x;
                            // interior: x·sw >= pl. Con `x·sw` a secas la base podía quedar más allá del final de la entrada
                            // si el relleno supera al núcleo (aritmética de punteros fuera de la reserva: UB aunque no se lea).
                            let base = avanza(inp, (x * g.sw - pl) * pu, bf);
                            let usado = match nb {
                                4 => {
                                    let m = [6, 5, 4, 3, 2, 1].into_iter().find(|&m| m <= rest).unwrap_or(1);
                                    match m {
                                        6 => micro::<6, 4>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                        5 => micro::<5, 4>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                        4 => micro::<4, 4>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                        3 => micro::<3, 4>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                        2 => micro::<2, 4>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                        _ => micro::<1, 4>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                    }
                                    m
                                }
                                3 => {
                                    let m = [8, 6, 5, 4, 3, 2, 1].into_iter().find(|&m| m <= rest).unwrap_or(1);
                                    match m {
                                        8 => micro::<8, 3>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                        6 => micro::<6, 3>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                        5 => micro::<5, 3>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                        4 => micro::<4, 3>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                        3 => micro::<3, 3>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                        2 => micro::<2, 3>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                        _ => micro::<1, 3>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                    }
                                    m
                                }
                                2 => {
                                    let m = [12, 8, 4, 2, 1].into_iter().find(|&m| m <= rest).unwrap_or(1);
                                    match m {
                                        12 => micro::<12, 2>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                        8 => micro::<8, 2>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                        4 => micro::<4, 2>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                        2 => micro::<2, 2>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                        _ => micro::<1, 2>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                    }
                                    m
                                }
                                _ => {
                                    let m = [12, 8, 4, 2, 1].into_iter().find(|&m| m <= rest).unwrap_or(1);
                                    match m {
                                        12 => micro::<12, 1>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                        8 => micro::<8, 1>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                        4 => micro::<4, 1>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                        2 => micro::<2, 1>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                        _ => micro::<1, 1>(&k, &fase, base, &taps, wp, ap, bp, op(x), rp(x)),
                                    }
                                    m
                                }
                            };
                            x += usado;
                        }
                    }
                    seg = seg_fin;
                }
                // bordes: de uno en uno, con solo las tomas válidas
                #[cfg(feature = "sonda_tareas")]
                let b0_o25 = crate::sonda_tareas::tsc();
                for x in (0..lo).chain(hi..ow).filter(|&x| x >= rg.x0 && x < rg.x1) {
                    bt.clear();
                    for ky in 0..g.kh {
                        let iy = (oy * g.sh + ky * dh) as isize - g.pt as isize;
                        if iy < 0 || iy >= hh as isize {
                            continue;
                        }
                        for kx in 0..g.kw {
                            let ix = (x * g.sw + kx * dw) as isize - pl as isize;
                            if ix < 0 || ix >= ww as isize {
                                continue;
                            }
                            bt.push(Tap { in_off: (iy * ww as isize + ix) * pu as isize, w_off: (ky * g.kw + kx) * self.cieff * BLOQUE });
                        }
                    }
                    let t = &bt[..];
                    for c in 0..nchunks {
                        let (cb0, cb1) = (c * cbc, ((c + 1) * cbc).min(ncb));
                        let fase = Fase { cb0, cb1, ini: c > 0, fin: c + 1 == nchunks };
                        match nb {
                            4 => micro::<1, 4>(&k, &fase, inp, t, wp, ap, bp, op(x), rp(x)),
                            3 => micro::<1, 3>(&k, &fase, inp, t, wp, ap, bp, op(x), rp(x)),
                            2 => micro::<1, 2>(&k, &fase, inp, t, wp, ap, bp, op(x), rp(x)),
                            _ => micro::<1, 1>(&k, &fase, inp, t, wp, ap, bp, op(x), rp(x)),
                        }
                    }
                }
                #[cfg(feature = "sonda_tareas")]
                crate::sonda_tareas::suma(&crate::sonda_tareas::BORDE, crate::sonda_tareas::tsc() - b0_o25);
                ob += nb;
            }
        }
    }
}

/// Avanza `n` elementos un puntero que es de f32 o, en modo bf16, de bf16 (`u16`) disfrazado.
#[inline(always)]
unsafe fn avanza(p: *const f32, n: usize, bf: bool) -> *const f32 {
    if bf { (p as *const u16).add(n) as *const f32 } else { p.add(n) }
}

/// Trozo de K (bloques de canales de entrada `cb0..cb1`): `ini` = continúa desde el parcial guardado en la salida;
/// `fin` = aplica el epílogo (si no, guarda el parcial sin tocar).
pub(crate) struct Fase {
    pub(crate) cb0: usize,
    pub(crate) cb1: usize,
    pub(crate) ini: bool,
    pub(crate) fin: bool,
}

/// Bytes de pesos por trozo de K (todas las tomas × bloques de salida), para que quepan en L1 con la entrada fluyendo.
/// Tamaño del próximo grupo de bloques de salida: 4 mientras sobren más de 5; el resto se reparte en 3 y 2/3 para no
/// dejar un bloque suelto (el microkernel de 1 bloque carga casi una vez por FMA).
pub(crate) fn grupo_bloques(resto: usize) -> usize {
    match resto {
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5 => 3,
        6 => 3,
        7 => 4,
        _ => 4,
    }
}

pub(crate) const PRESUPUESTO_PESOS: usize = 33 * 1024;
/// Píxeles por segmento: su entrada (MC × K × 4 B) debe residir en L2 mientras se recorren los grupos de canales.
pub(crate) const MC_PIXELES: usize = 192;

/// Microkernel: MR píxeles × NB (1, 2 o 4) bloques de 16 canales de salida, sobre el trozo de K `fase`. Los
/// acumuladores van en arreglos separados con índices constantes para que LLVM los mantenga en registros.
/// SAFETY: `inp + tap.in_off + (m*ps + canal*..)` y `wp[n] + tap.w_off + ci*16` deben ser legibles para todo tap,
/// píxel m < MR y canal del trozo; `out[n]`/`res[n]` (n < NB) deben admitir MR vectores de 16 f32 consecutivos.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline(never)]
unsafe fn micro<const MR: usize, const NB: usize>(
    k: &K,
    fase: &Fase,
    inp: *const f32,
    taps: &[Tap],
    wp: [*const f32; 4],
    a: [*const f32; 4],
    b: [*const f32; 4],
    out: [*mut f32; 4],
    res: [*const f32; 4],
) {
    if k.bf {
        return crate::bf16::micro_bf16::<MR, NB>(k, fase, inp, taps, wp, a, b, out, res);
    }
    let z = _mm512_setzero_ps();
    let mut acc0 = [z; MR];
    let mut acc1 = [z; MR];
    let mut acc2 = [z; MR];
    let mut acc3 = [z; MR];
    for t in taps {
        let ibase = inp.offset(t.in_off);
        let mut w0 = wp[0].add(t.w_off + fase.cb0 * 256);
        let mut w1 = if NB >= 2 { wp[1].add(t.w_off + fase.cb0 * 256) } else { w0 };
        let mut w2 = if NB >= 3 { wp[2].add(t.w_off + fase.cb0 * 256) } else { w0 };
        let mut w3 = if NB == 4 { wp[3].add(t.w_off + fase.cb0 * 256) } else { w0 };
        for cb in fase.cb0..fase.cb1 {
            let ib = ibase.add(cb * k.cbs);
            for j in 0..k.nj {
                let ip = ib.add(j * k.cls);
                let wv0 = _mm512_loadu_ps(w0);
                w0 = w0.add(BLOQUE);
                if NB == 3 {
                    let wv1 = _mm512_loadu_ps(w1);
                    let wv2 = _mm512_loadu_ps(w2);
                    w1 = w1.add(BLOQUE);
                    w2 = w2.add(BLOQUE);
                    for m in 0..MR {
                        let bc = _mm512_set1_ps(*ip.add(m * k.ps));
                        acc0[m] = _mm512_fmadd_ps(bc, wv0, acc0[m]);
                        acc1[m] = _mm512_fmadd_ps(bc, wv1, acc1[m]);
                        acc2[m] = _mm512_fmadd_ps(bc, wv2, acc2[m]);
                    }
                } else if NB == 4 {
                    let wv1 = _mm512_loadu_ps(w1);
                    let wv2 = _mm512_loadu_ps(w2);
                    let wv3 = _mm512_loadu_ps(w3);
                    w1 = w1.add(BLOQUE);
                    w2 = w2.add(BLOQUE);
                    w3 = w3.add(BLOQUE);
                    for m in 0..MR {
                        let bc = _mm512_set1_ps(*ip.add(m * k.ps));
                        acc0[m] = _mm512_fmadd_ps(bc, wv0, acc0[m]);
                        acc1[m] = _mm512_fmadd_ps(bc, wv1, acc1[m]);
                        acc2[m] = _mm512_fmadd_ps(bc, wv2, acc2[m]);
                        acc3[m] = _mm512_fmadd_ps(bc, wv3, acc3[m]);
                    }
                } else if NB == 2 {
                    let wv1 = _mm512_loadu_ps(w1);
                    w1 = w1.add(BLOQUE);
                    for m in 0..MR {
                        let bc = _mm512_set1_ps(*ip.add(m * k.ps));
                        acc0[m] = _mm512_fmadd_ps(bc, wv0, acc0[m]);
                        acc1[m] = _mm512_fmadd_ps(bc, wv1, acc1[m]);
                    }
                } else {
                    for m in 0..MR {
                        let bc = _mm512_set1_ps(*ip.add(m * k.ps));
                        acc0[m] = _mm512_fmadd_ps(bc, wv0, acc0[m]);
                    }
                }
            }
        }
    }
    cola_micro!(fase, k, out, res, a, b, MR, NB, acc0, acc1, acc2, acc3);
}

/// Comprueba que `nb` bloques de `plano` floats con paso `cbs` caben en una rebanada de `len`.
pub(crate) fn chequea_ventana(que: &'static str, nb: usize, cbs: usize, plano: usize, len: usize) -> Result<(), ErrorRutinas> {
    if cbs < plano {
        return Err(ErrorRutinas::Forma(format!("{que}: paso entre bloques {cbs} menor que el plano {plano}")));
    }
    let necesita = crate::prod(&[nb.saturating_sub(1), cbs]).saturating_add(plano);
    if len < necesita {
        return Err(ErrorRutinas::Longitud { que, esperada: necesita, recibida: len });
    }
    Ok(())
}

/// Copia `nb` planos de `plano` floats con paso `cbs` a un tensor compacto.
pub(crate) fn compacta(src: &[f32], cbs: usize, nb: usize, plano: usize, dst: &mut [f32]) {
    for b in 0..nb {
        dst[b * plano..(b + 1) * plano].copy_from_slice(&src[b * cbs..b * cbs + plano]);
    }
}

#[cfg(test)]
mod pruebas_desborde {
    use super::*;

    #[test]
    fn geometria_que_desborda_se_rechaza_sin_panico() {
        // cout*cin*kh*kw da la vuelta en usize: antes podía igualar la longitud de los pesos.
        let g = Geom { cin: 1 << 33, cout: 1 << 31, kh: 1, kw: 1, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 };
        let p = Params { pesos: Vec::new(), sesgo: None, escala: None, desplazamiento: None, activacion: crate::Activacion::Ninguna, residual_antes: false };
        assert!(valida_params(&g, g.cin, &p).is_err());
    }
}

#[cfg(test)]
mod pruebas_sin_pesos {
    use super::*;

    #[test]
    fn sin_copia_de_pesos_da_lo_mismo_y_el_respaldo_escalar_los_reconstruye() {
        for &(cin, cout, k, fmt) in &[(32usize, 40usize, 3usize, Formato::Nchwc16), (3, 16, 3, Formato::Nchw), (20, 33, 1, Formato::Nchwc16)] {
            let p = k / 2;
            let g = Geom { cin, cout, kh: k, kw: k, sh: 1, sw: 1, pt: p, pl: p, pb: p, pr: p };
            let pesos: Vec<f32> = (0..cout * cin * k * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 60.0).collect();
            let params = || Params { pesos: pesos.clone(), sesgo: None, escala: None, desplazamiento: None, activacion: crate::Activacion::Ninguna, residual_antes: false };
            let (h, w) = (9usize, 11usize);
            let x: Vec<f32> = (0..crate::tam_c16(cin, h, w)).map(|i| ((i * 13 % 29) as f32 - 14.0) / 20.0).collect();
            let con = ConvDensa::nueva(g, fmt, params()).unwrap();
            let sin = ConvDensa::nueva(g, fmt, params()).unwrap().sin_copia_de_pesos();
            assert!(sin.p.pesos.is_empty());
            let x = if fmt == Formato::Nchw { (0..cin * h * w).map(|i| ((i * 13 % 29) as f32 - 14.0) / 20.0).collect() } else { x };
            let mut ya = vec![0.0f32; con.tam_salida(h, w).unwrap()];
            let mut yb = ya.clone();
            con.ejecutar_escalar(h, w, &x, &mut ya, None).unwrap();
            sin.ejecutar_escalar(h, w, &x, &mut yb, None).unwrap();
            assert_eq!(ya, yb);
            let mut yc = ya.clone();
            sin.ejecutar(h, w, &x, &mut yc, None).unwrap();
            let err = ya.iter().zip(&yc).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(err < 1e-4, "{err}");
        }
    }
}
