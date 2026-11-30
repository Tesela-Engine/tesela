//! Rutinas de cómputo de UN hilo para Tesela.
//!
//! Formato interno: NCHWc16, es decir `[C/16][H][W][16]` (canales rellenos con ceros hasta múltiplo de 16).
//! Los carriles de relleno de una salida quedan sin especificar (pueden valer, por ejemplo, 0.5 tras un
//! HardSigmoid): quien consuma no debe depender de ellos; los pesos empaquetados los multiplican por cero.
//!
//! Epílogo fundido, en este orden: `y = (acc + sesgo) * escala + desplazamiento`; si `residual_antes`,
//! `y += residual`; activación; si no `residual_antes`, `y += residual`.
//!
//! Despacho: AVX-512F si `is_x86_feature_detected!` lo confirma; si no AVX2+FMA; si no, respaldo escalar (la referencia).
//! `TESELA_ISA=avx512|avx2|escalar` fuerza un camino más bajo.
//! Determinismo: el orden de reducción es fijo por rutina y no depende de nada externo.
#![allow(clippy::too_many_arguments)]

#[macro_use]
mod epilogo;
#[macro_use]
pub mod avx2;
mod frente;
mod afinidad;
mod cabeza;
pub mod copia;
mod reparto;
mod bf16;
mod int8;
mod conv3;
mod densa;
pub mod empaquetado;
mod gemm;
pub mod atencion;
mod gemm_bf16;
mod unario;
mod depthwise;
mod dw3;
mod conv1x1_c16;
mod replica;
mod ventana;
pub mod referencia;

mod reserva;
#[cfg(feature = "veneno")]
pub mod veneno;
pub mod memoria;
pub mod pool;
#[cfg(feature = "sonda_tareas")]
pub mod sonda_tareas;
mod vect;
pub use vect::{argmax_filas_f32, softmax_filas_a_bf16, softmax_filas_f32, softmax_filas_f32_h};
pub use afinidad::fijar_hilo;
pub use int8::{hay_vnni, cuantiza_pixel_ref};
pub use bf16::{Precision, a_bf16, convierte_entrada_banco, de_bf16, hay_bf16, redondea_bf16};
pub use cabeza::{sigmoide_reparto, t2_sigmoide};
pub use reserva::{GuardaTope, con_tope_hilo, envenenar_reserva, estado_reserva, fijar_tope_reserva, recortar_reserva, vaciar_reserva};
pub use conv3::Conv3C16;
pub use densa::ConvDensa;
pub use gemm_bf16::{ancho_a_bf16, atencion_bf16_disponible, bytes_emp_bf16, convertir_filas_bf16, empaquetar_b_bf16, empaquetar_vista_bf16, gemm_a_bf16, gemm_bf16_ref};
pub use gemm::{BEmpaquetada, Epilogo, Offsets, ancho_panel_actual, bytes_panel_gemm, bytes_panel_gemm_b, empaquetar_b, empaquetar_b_f16, empaquetar_vista, sgemm_emp_partes, sgemm_vista_emp, sgemm_lote, sgemm_lote_emp, sgemm_lote_emp_epi, sgemm_lote_epi, sgemm_lote_vista, sgemm_ref};
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub use gemm_bf16::{banco_conv, banco_kernel};
pub use unario::{Unaria, unaria_f32};
pub use frente::{EstadoFrente, Frente, Fuente};
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub use frente::c1_acceso;
pub use depthwise::Depthwise;
pub use conv1x1_c16::Pw16;
pub use replica::{ConvReplica3, EntRep};
pub use epilogo::{Activacion, erf_f64, exp_v};
#[cfg(target_arch = "x86_64")]
pub use avx2::exp_v2;
pub use ventana::{maxpool2x2, maxpool_escalar, mul_canal, sumar_canal};

use std::fmt;

/// Longitud de bloque de canales.
pub const BLOQUE: usize = 16;

/// Punto de control que los hilos de la reserva sí ven: el presupuesto del hilo que llama es suyo, así que el
/// corte se pasa explícito, como una bandera y un instante. Lo mira cada tarea de un núcleo repartido antes de empezar.
#[derive(Clone, Copy, Debug, Default)]
pub struct Corte<'a> {
    pub bandera: Option<&'a std::sync::atomic::AtomicBool>,
    pub plazo: Option<std::time::Instant>,
}

impl Corte<'_> {
    /// ¿Se levantó la bandera o venció el plazo?
    pub fn vencido(&self) -> bool {
        self.bandera.is_some_and(|b| b.load(std::sync::atomic::Ordering::Relaxed)) || self.plazo.is_some_and(|p| std::time::Instant::now() >= p)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ErrorRutinas {
    Forma(String),
    /// La llamada se cortó a mitad por plazo o cancelación (`Corte`): la salida queda incompleta.
    Cortado,
    Longitud { que: &'static str, esperada: usize, recibida: usize },
    /// Un búfer de trabajo que crece con la entrada no cupo.
    SinMemoria(memoria::SinMemoria),
}

impl fmt::Display for ErrorRutinas {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ErrorRutinas::Forma(m) => write!(f, "forma inválida: {m}"),
            ErrorRutinas::Longitud { que, esperada, recibida } => {
                write!(f, "longitud de {que}: se esperaban {esperada} y llegaron {recibida}")
            }
            ErrorRutinas::SinMemoria(e) => write!(f, "{e}"),
            ErrorRutinas::Cortado => write!(f, "plazo vencido o ejecución cancelada a mitad del núcleo"),
        }
    }
}
impl std::error::Error for ErrorRutinas {}

/// Geometría de una convolución (pads: arriba, izquierda, abajo, derecha).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Geom {
    pub cin: usize,
    pub cout: usize,
    pub kh: usize,
    pub kw: usize,
    pub sh: usize,
    pub sw: usize,
    pub pt: usize,
    pub pl: usize,
    pub pb: usize,
    pub pr: usize,
}

impl Geom {
    pub fn salida(&self, h: usize, w: usize) -> Result<(usize, usize), ErrorRutinas> {
        self.salida_dil(h, w, (1, 1))
    }

    /// Salida con dilatación `(dh, dw)`: el núcleo efectivo mide `d*(k-1)+1`.
    pub fn salida_dil(&self, h: usize, w: usize, (dh, dw): (usize, usize)) -> Result<(usize, usize), ErrorRutinas> {
        if dh == 0 || dw == 0 {
            return Err(ErrorRutinas::Forma("dilatación en cero".into()));
        }
        if self.kh == 0 || self.kw == 0 || self.sh == 0 || self.sw == 0 || self.cin == 0 || self.cout == 0 {
            return Err(ErrorRutinas::Forma("núcleo, paso o canales en cero".into()));
        }
        let (hp, wp) = (h.saturating_add(self.pt).saturating_add(self.pb), w.saturating_add(self.pl).saturating_add(self.pr));
        let (eh, ew) = (dh.saturating_mul(self.kh - 1).saturating_add(1), dw.saturating_mul(self.kw - 1).saturating_add(1));
        // los núcleos rehacen `w + pl`, `(oy·sh + ky) as isize − pt` y `(x + MR)·sw` sin comprobar; con este tope
        // (holgado para cualquier capa real) ninguna de esas cuentas desborda en `usize` ni en `isize`.
        if [hp, wp, eh, ew, self.sh, self.sw].iter().any(|&v| v >= TOPE_EXTENSION) {
            return Err(ErrorRutinas::Forma("relleno, paso o dilatación fuera de rango".into()));
        }
        if hp < eh || wp < ew {
            return Err(ErrorRutinas::Forma("entrada menor que el núcleo".into()));
        }
        Ok(((hp - eh) / self.sh + 1, (wp - ew) / self.sw + 1))
    }
}

/// Tope de alto y ancho con relleno, núcleo dilatado y paso en `Geom::salida_dil` (2^57: `17·TOPE` cabe en `isize`).
pub(crate) const TOPE_EXTENSION: usize = isize::MAX as usize / 64;

/// Parámetros de una capa (pesos OIHW: `[cout][cin/grupos][kh][kw]`) y su epílogo.
#[derive(Debug, Clone)]
pub struct Params {
    pub pesos: Vec<f32>,
    pub sesgo: Option<Vec<f32>>,
    pub escala: Option<Vec<f32>>,
    pub desplazamiento: Option<Vec<f32>>,
    pub activacion: Activacion,
    pub residual_antes: bool,
}

impl Params {
    /// `clone` falible: rehacer el plan del det en plena llamada copia los pesos de cada capa, y esa copia
    /// no debe abortar el proceso si la memoria está al límite.
    pub fn probar_clonar(&self) -> Result<Params, memoria::SinMemoria> {
        let opcion = |v: &Option<Vec<f32>>| v.as_deref().map(memoria::copia).transpose();
        Ok(Params {
            pesos: memoria::copia(&self.pesos)?,
            sesgo: opcion(&self.sesgo)?,
            escala: opcion(&self.escala)?,
            desplazamiento: opcion(&self.desplazamiento)?,
            activacion: self.activacion,
            residual_antes: self.residual_antes,
        })
    }
}

/// Formato de la entrada de una convolución densa.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Formato {
    Nchwc16,
    /// `[C][H][W]` plano (el tallo, Cin = 3).
    Nchw,
}

pub fn bloques(c: usize) -> usize {
    c.div_ceil(BLOQUE)
}

/// Floats de un tensor NCHWc16.
pub fn tam_c16(c: usize, h: usize, w: usize) -> usize {
    prod(&[bloques(c), h, w, BLOQUE])
}

/// Producto para los chequeos de tamaño: `usize::MAX` si desborda, que nunca coincide con el largo de un slice de f32
/// (en release la multiplicación envuelve y un chequeo con el valor envuelto podría aceptar una geometría absurda).
pub(crate) fn prod(f: &[usize]) -> usize {
    f.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).unwrap_or(usize::MAX)
}

struct PtrMut(*mut f32);
// SAFETY: cada tarea escribe una región distinta (ver `a_c16_par` y `a_nchw_par`).
unsafe impl Send for PtrMut {}
unsafe impl Sync for PtrMut {}

/// Píxeles por tarea en las conversiones de diseño (múltiplo de 16).
const PIXELES_TAREA: usize = 2048;

/// Reparte `n` tareas entre `hilos` hilos con una cola atómica (en el hilo actual si no vale la pena).
fn por_tareas(n: usize, hilos: usize, f: &(dyn Fn(usize) + Sync)) {
    let h = hilos.max(1).min(n);
    if h <= 1 {
        (0..n).for_each(f);
        return;
    }
    let sig = std::sync::atomic::AtomicUsize::new(0);
    let obra = || loop {
        let i = sig.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if i >= n {
            break;
        }
        f(i);
    };
    pool::en_paralelo(h, &obra);
}


/// Transpone 16 filas de 16 f32 (leídas con `leer(i)`) y escribe la fila transpuesta `c` con `escribir(c, v)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn trasponer16(entrada: [core::arch::x86_64::__m512; 16]) -> [core::arch::x86_64::__m512; 16] {
    use core::arch::x86_64::*;
    let r = entrada;
    let mut t = [_mm512_setzero_ps(); 16];
    for i in 0..8 {
        t[2 * i] = _mm512_unpacklo_ps(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm512_unpackhi_ps(r[2 * i], r[2 * i + 1]);
    }
    let mut s = [_mm512_setzero_ps(); 16];
    for g in 0..4 {
        let b = 4 * g;
        let (a0, a1, a2, a3) = (_mm512_castps_pd(t[b]), _mm512_castps_pd(t[b + 1]), _mm512_castps_pd(t[b + 2]), _mm512_castps_pd(t[b + 3]));
        s[b] = _mm512_castpd_ps(_mm512_unpacklo_pd(a0, a2));
        s[b + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(a0, a2));
        s[b + 2] = _mm512_castpd_ps(_mm512_unpacklo_pd(a1, a3));
        s[b + 3] = _mm512_castpd_ps(_mm512_unpackhi_pd(a1, a3));
    }
    let mut o = [_mm512_setzero_ps(); 16];
    for q in 0..4 {
        let u0 = _mm512_shuffle_f32x4::<0x88>(s[q], s[4 + q]);
        let u1 = _mm512_shuffle_f32x4::<0xdd>(s[q], s[4 + q]);
        let v0 = _mm512_shuffle_f32x4::<0x88>(s[8 + q], s[12 + q]);
        let v1 = _mm512_shuffle_f32x4::<0xdd>(s[8 + q], s[12 + q]);
        o[q] = _mm512_shuffle_f32x4::<0x88>(u0, v0);
        o[4 + q] = _mm512_shuffle_f32x4::<0x88>(u1, v1);
        o[8 + q] = _mm512_shuffle_f32x4::<0xdd>(u0, v0);
        o[12 + q] = _mm512_shuffle_f32x4::<0xdd>(u1, v1);
    }
    o
}

/// Mosaico 16x16 completo: filas `src + i*ld_src` (i < 16) -> filas `dst + j*ld_dst` transpuestas.
/// SAFETY: AVX-512F disponible; 16 filas de 16 f32 legibles desde `src` con paso `ld_src` y escribibles desde `dst` con
/// paso `ld_dst`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn mosaico16(src: *const f32, ld_src: usize, dst: *mut f32, ld_dst: usize) {
    use core::arch::x86_64::*;
    let mut r = [_mm512_setzero_ps(); 16];
    // SAFETY: lo que exige la función: 16 filas legibles en `src` y escribibles en `dst` con sus pasos.
    unsafe {
        for (i, v) in r.iter_mut().enumerate() {
            *v = _mm512_loadu_ps(src.add(i * ld_src));
        }
        let o = trasponer16(r);
        for (j, v) in o.iter().enumerate() {
            _mm512_storeu_ps(dst.add(j * ld_dst), *v);
        }
    }
}

/// NCHW → NCHWc16 (relleno con ceros).
pub fn nchw_a_c16(src: &[f32], c: usize, h: usize, w: usize, dst: &mut [f32]) -> Result<(), ErrorRutinas> {
    nchw_a_c16_par(src, c, h, w, dst, 1)
}

/// Como `nchw_a_c16`, en mosaicos de 16 canales x 16 píxeles y con `hilos` hilos (solo si el tensor es grande).
pub fn nchw_a_c16_par(src: &[f32], c: usize, h: usize, w: usize, dst: &mut [f32], hilos: usize) -> Result<(), ErrorRutinas> {
    let hw = h * w;
    chequea("origen NCHW", prod(&[c, h, w]), src.len())?;
    chequea("destino NCHWc16", tam_c16(c, h, w), dst.len())?;
    if hw == 0 || c == 0 {
        return Ok(());
    }
    let por_bloque = hw.div_ceil(PIXELES_TAREA);
    let tareas = bloques(c) * por_bloque;
    let hilos = if c * hw >= (1 << 19) { hilos } else { 1 };
    let pd = PtrMut(dst.as_mut_ptr());
    por_tareas(tareas, hilos, &|t| {
        let pd = &pd;
        let (cb, tr) = (t / por_bloque, t % por_bloque);
        let (p_ini, p_fin) = (tr * PIXELES_TAREA, ((tr + 1) * PIXELES_TAREA).min(hw));
        let nj = (c - cb * BLOQUE).min(BLOQUE);
        // SAFETY: la tarea `t` solo escribe `dst[cb*hw*16 + p*16 ..][..16]` para `p` en su tramo de píxeles; los tramos de
        // distintas tareas no se solapan y `dst` mide `tam_c16(c, h, w) = bloques(c)*hw*16` (comprobado arriba).
        let d = unsafe { core::slice::from_raw_parts_mut(pd.0.add(cb * hw * BLOQUE + p_ini * BLOQUE), (p_fin - p_ini) * BLOQUE) };
        let mut p0 = 0;
        while p0 < p_fin - p_ini {
            let pn = (p_fin - p_ini - p0).min(BLOQUE);
            #[cfg(target_arch = "x86_64")]
            if pn == BLOQUE && nj == BLOQUE && hay_avx512() {
                // SAFETY: AVX-512F confirmado; lee los 16 canales del bloque (16 píxeles cada uno, dentro de `src`) y
                // escribe 16 píxeles x 16 canales contiguos dentro del tramo `d` de esta tarea.
                unsafe { mosaico16(src.as_ptr().add(cb * BLOQUE * hw + p_ini + p0), hw, d.as_mut_ptr().add(p0 * BLOQUE), BLOQUE) };
                p0 += pn;
                continue;
            }
            let mut tile = [0.0f32; BLOQUE * BLOQUE];
            for j in 0..nj {
                let s = &src[(cb * BLOQUE + j) * hw + p_ini + p0..][..pn];
                for (pp, v) in s.iter().enumerate() {
                    tile[pp * BLOQUE + j] = *v;
                }
            }
            d[p0 * BLOQUE..(p0 + pn) * BLOQUE].copy_from_slice(&tile[..pn * BLOQUE]);
            p0 += pn;
        }
    });
    Ok(())
}

/// NCHWc16 → NCHW.
pub fn c16_a_nchw(src: &[f32], c: usize, h: usize, w: usize, dst: &mut [f32]) -> Result<(), ErrorRutinas> {
    c16_a_nchw_par(src, c, h, w, dst, 1)
}

/// Como `c16_a_nchw`, en mosaicos y con `hilos` hilos.
pub fn c16_a_nchw_par(src: &[f32], c: usize, h: usize, w: usize, dst: &mut [f32], hilos: usize) -> Result<(), ErrorRutinas> {
    let hw = h * w;
    chequea("origen NCHWc16", tam_c16(c, h, w), src.len())?;
    chequea("destino NCHW", c * hw, dst.len())?;
    if hw == 0 || c == 0 {
        return Ok(());
    }
    let por_bloque = hw.div_ceil(PIXELES_TAREA);
    let tareas = bloques(c) * por_bloque;
    let hilos = if c * hw >= (1 << 19) { hilos } else { 1 };
    let pd = PtrMut(dst.as_mut_ptr());
    por_tareas(tareas, hilos, &|t| {
        let pd = &pd;
        let (cb, tr) = (t / por_bloque, t % por_bloque);
        let (p_ini, p_fin) = (tr * PIXELES_TAREA, ((tr + 1) * PIXELES_TAREA).min(hw));
        let nj = (c - cb * BLOQUE).min(BLOQUE);
        let mut p0 = p_ini;
        while p0 < p_fin {
            let pn = (p_fin - p0).min(BLOQUE);
            let tile = &src[cb * hw * BLOQUE + p0 * BLOQUE..][..pn * BLOQUE];
            #[cfg(target_arch = "x86_64")]
            if pn == BLOQUE && nj == BLOQUE && hay_avx512() {
                // SAFETY: AVX-512F confirmado; lee 16 píxeles x 16 canales de `tile` y escribe 16 canales x 16 píxeles
                // en `dst` (canales del bloque, píxeles p0..p0+16 <= hw), exclusivos de esta tarea.
                unsafe { mosaico16(tile.as_ptr(), BLOQUE, pd.0.add(cb * BLOQUE * hw + p0), hw) };
                p0 += pn;
                continue;
            }
            for j in 0..nj {
                // SAFETY: escribe `dst[(cb*16+j)*hw + p0 ..][..pn]`, dentro de `dst` (j < c - cb*16, p0+pn <= hw) y
                // exclusivo de esta tarea (los canales y tramos de píxeles de las tareas son disjuntos).
                let fila = unsafe { core::slice::from_raw_parts_mut(pd.0.add((cb * BLOQUE + j) * hw + p0), pn) };
                for (pp, d) in fila.iter_mut().enumerate() {
                    *d = tile[pp * BLOQUE + j];
                }
            }
            p0 += pn;
        }
    });
    Ok(())
}

pub(crate) fn chequea(que: &'static str, esperada: usize, recibida: usize) -> Result<(), ErrorRutinas> {
    if esperada == recibida { Ok(()) } else { Err(ErrorRutinas::Longitud { que, esperada, recibida }) }
}

/// Conjunto de instrucciones con que se ejecutan las rutinas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Isa {
    Escalar,
    /// AVX2 + FMA (ymm, 16 registros).
    Avx2,
    /// AVX-512F (zmm, 32 registros).
    Avx512,
}

impl Isa {
    pub fn nombre(self) -> &'static str {
        match self {
            Isa::Escalar => "escalar",
            Isa::Avx2 => "avx2",
            Isa::Avx512 => "avx512",
        }
    }
}

/// Mejor ISA que ofrece el hardware.
pub fn isa_hardware() -> Isa {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            return Isa::Avx512;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return Isa::Avx2;
        }
    }
    Isa::Escalar
}

/// ISA pedida con `TESELA_ISA=avx512|avx2|escalar` (otro valor o ausente = automático). Nunca sube por encima de lo que
/// ofrece el hardware.
pub fn isa_pedida(valor: Option<&str>, hw: Isa) -> Isa {
    let quiere = match valor.map(|v| v.trim().to_ascii_lowercase()) {
        Some(v) if v == "avx512" => Isa::Avx512,
        Some(v) if v == "avx2" => Isa::Avx2,
        Some(v) if v == "escalar" || v == "scalar" => Isa::Escalar,
        _ => hw,
    };
    quiere.min(hw)
}

thread_local! {
    static FORZADA: std::cell::Cell<Option<Isa>> = const { std::cell::Cell::new(None) };
}

fn isa_global() -> Isa {
    static ISA: std::sync::OnceLock<Isa> = std::sync::OnceLock::new();
    *ISA.get_or_init(|| isa_pedida(entorno::var("ISA").ok().as_deref(), isa_hardware()))
}

/// ISA activa: se decide una vez por proceso (hardware + variable `TESELA_ISA`), salvo dentro de `con_isa`.
pub fn isa() -> Isa {
    FORZADA.with(|f| f.get()).unwrap_or_else(isa_global)
}

/// Corre `f` en ESTE hilo con la ISA `pedida` (sin pasar de lo que ofrece el hardware). Es para pruebas que comparan
/// los tres caminos en un mismo proceso; los hilos que `f` lance usan la ISA global.
pub fn con_isa<R>(pedida: Isa, f: impl FnOnce() -> R) -> R {
    let nueva = pedida.min(isa_hardware());
    let antes = FORZADA.with(|c| c.replace(Some(nueva)));
    let r = f();
    FORZADA.with(|c| c.set(antes));
    r
}

/// Las ISA que este hardware puede ejecutar, de la más baja a la más alta (para pruebas).
pub fn isas_disponibles() -> Vec<Isa> {
    [Isa::Escalar, Isa::Avx2, Isa::Avx512].into_iter().filter(|i| *i <= isa_hardware()).collect()
}

/// ¿Se usa AVX-512F? (hardware y variable `TESELA_ISA`).
pub fn hay_avx512() -> bool {
    isa() == Isa::Avx512
}

/// ¿Se usa AVX2+FMA (y no AVX-512)?
pub fn hay_avx2() -> bool {
    isa() == Isa::Avx2
}

/// Pico medido de FMA f32 en AVX-512 de un hilo, en GFLOP/s (16 cadenas independientes). 0 si no hay AVX-512.
pub fn pico_fma_gflops() -> f64 {
    #[cfg(target_arch = "x86_64")]
    if hay_avx512() {
        let iter: u64 = 20_000_000;
        let mut mejor = 0.0f64;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            // SAFETY: AVX-512F confirmado por hay_avx512().
            let s = unsafe { epilogo::bucle_fma(iter) };
            let dt = t.elapsed().as_secs_f64();
            std::hint::black_box(s);
            mejor = mejor.max(iter as f64 * 16.0 * 32.0 / dt / 1e9);
        }
        return mejor;
    }
    0.0
}

/// Búfer de f32 alineado a 64 bytes (línea de caché): las cargas de 512 bits que cruzan línea cuestan el doble.
/// Los tensores de entrada, salida y residual deben salir de aquí (o de algo igual de alineado) para el pico.
pub struct Buf64 {
    raw: Vec<f32>,
    ini: usize,
    n: usize,
}

impl Default for Buf64 {
    fn default() -> Self {
        Buf64 { raw: Vec::new(), ini: 0, n: 0 }
    }
}

impl Clone for Buf64 {
    fn clone(&self) -> Self {
        let mut b = Buf64::ceros(self.n);
        b.como_mut().copy_from_slice(self.como_ref());
        b
    }
}

impl Drop for Buf64 {
    fn drop(&mut self) {
        #[cfg(feature = "veneno")]
        veneno::soltado(&mut self.raw);
        if self.raw.len() >= reserva::UMBRAL {
            entorno::saneado::envenenar(self.raw.as_ptr(), self.raw.len());
            reserva::devolver(std::mem::take(&mut self.raw));
        }
    }
}

impl Buf64 {
    /// La holgura de alineación no es de nadie: bajo ASan queda envenenada (`entorno::saneado`).
    #[inline(always)]
    fn armar(raw: Vec<f32>, ini: usize, n: usize) -> Self {
        entorno::saneado::envenenar(raw.as_ptr(), ini);
        entorno::saneado::envenenar(raw.as_ptr().wrapping_add(ini + n), raw.len() - ini - n);
        Buf64 { raw, ini, n }
    }

    /// Libera el bloque al sistema en vez de devolverlo a la reserva (la cuenta de bloques en uso baja igual).
    pub(crate) fn sin_retener(mut self) {
        #[cfg(feature = "veneno")]
        veneno::soltado(&mut self.raw);
        let raw = std::mem::take(&mut self.raw);
        if raw.len() >= reserva::UMBRAL {
            reserva::descontar(raw.len() * 4);
        }
    }

    pub fn ceros(n: usize) -> Self {
        // una reserva que no cabe es un pánico (que el `catch_unwind` de quien llama vuelve error), no un aborto.
        Self::probar_ceros(n).unwrap_or_else(|e| panic!("Buf64: {e}"))
    }

    /// Como `ceros`, con la reserva falible: para los búferes cuyo tamaño sale de la entrada.
    pub fn probar_ceros(n: usize) -> Result<Self, memoria::SinMemoria> {
        let total = n.checked_add(16).ok_or(memoria::SinMemoria { bytes: usize::MAX })?;
        if let Some(mut raw) = reserva::tomar(total) {
            let ini = ((64 - (raw.as_ptr() as usize % 64)) % 64) / 4;
            raw[ini..ini + n].fill(0.0);
            #[cfg(feature = "veneno")]
            veneno::bordes(&mut raw, ini, n);
            return Ok(Self::armar(raw, ini, n));
        }
        #[cfg_attr(not(feature = "veneno"), allow(unused_mut))]
        let mut raw = memoria::ceros::<f32>(total).inspect_err(|_| reserva::no_reservado(total))?;
        let ini = ((64 - (raw.as_ptr() as usize % 64)) % 64) / 4;
        #[cfg(feature = "veneno")]
        veneno::bordes(&mut raw, ini, n);
        Ok(Self::armar(raw, ini, n))
    }

    /// Como `ceros`, pero un bloque reciclado de la reserva conserva su contenido anterior (no se pone a cero): solo
    /// para tensores de activación que la rutina escribe por completo antes de leer. Con `envenenar_reserva(true)`
    /// el contenido se llena de NaN (prueba de que nadie lee lo no escrito).
    pub fn sin_iniciar(n: usize) -> Self {
        Self::probar_sin_iniciar(n).unwrap_or_else(|e| panic!("Buf64: {e}"))
    }

    /// Como `sin_iniciar`, con la reserva falible.
    pub fn probar_sin_iniciar(n: usize) -> Result<Self, memoria::SinMemoria> {
        let veneno = reserva::envenenado();
        let total = n.checked_add(16).ok_or(memoria::SinMemoria { bytes: usize::MAX })?;
        if let Some(mut raw) = reserva::tomar(total) {
            let ini = ((64 - (raw.as_ptr() as usize % 64)) % 64) / 4;
            if veneno {
                raw[ini..ini + n].fill(f32::NAN);
            }
            #[cfg(feature = "veneno")]
            crate::veneno::activacion(&mut raw);
            entorno::saneado::sin_iniciar(raw.as_ptr().wrapping_add(ini), n);
            return Ok(Self::armar(raw, ini, n));
        }
        #[cfg_attr(not(feature = "veneno"), allow(unused_mut))]
        let mut raw = if veneno { memoria::llenos(total, f32::NAN) } else { memoria::ceros::<f32>(total) }.inspect_err(|_| reserva::no_reservado(total))?;
        let ini = ((64 - (raw.as_ptr() as usize % 64)) % 64) / 4;
        #[cfg(feature = "veneno")]
        crate::veneno::activacion(&mut raw);
        entorno::saneado::sin_iniciar(raw.as_ptr().wrapping_add(ini), n);
        Ok(Self::armar(raw, ini, n))
    }
    pub fn desde(v: &[f32]) -> Self {
        Self::probar_desde(v).unwrap_or_else(|e| panic!("Buf64: {e}"))
    }

    /// Como `desde`, con la reserva falible.
    pub fn probar_desde(v: &[f32]) -> Result<Self, memoria::SinMemoria> {
        let mut b = Self::probar_ceros(v.len())?;
        b.como_mut().copy_from_slice(v);
        Ok(b)
    }
    pub fn como_ref(&self) -> &[f32] {
        &self.raw[self.ini..self.ini + self.n]
    }
    pub fn como_mut(&mut self) -> &mut [f32] {
        &mut self.raw[self.ini..self.ini + self.n]
    }
    /// El mismo búfer visto como bytes (cuatro por f32): pesos INT8 empaquetados y,, la copia u8 de la
    /// entrada del det que hace la extensión de Python en un bloque de la reserva.
    pub fn como_mut_bytes(&mut self) -> &mut [u8] {
        let s = self.como_mut();
        // SAFETY: un f32 son cuatro bytes contiguos; la longitud se cuadruplica y el préstamo es el de `self`.
        unsafe { core::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, s.len() * 4) }
    }

    /// Lectura de `como_mut_bytes`.
    pub fn como_bytes(&self) -> &[u8] {
        let s = self.como_ref();
        // SAFETY: un f32 son cuatro bytes contiguos e iniciados; la longitud se cuadruplica y el préstamo es el de `self`.
        unsafe { core::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
    }

    pub(crate) fn como_mut_u16(&mut self) -> &mut [u16] {
        let s = self.como_mut();
        // SAFETY: un f32 son dos u16 contiguos y alineados; la longitud se duplica y el préstamo es el de `self`.
        unsafe { core::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u16, s.len() * 2) }
    }
}

/// Interruptor de desarrollo: `TESELA_SIN_DW3_FRENTE=1` devuelve el depthwise 3x3 a la ruta general y Conv.0/Conv.2 del
/// frente a las rutinas previas, para medir su efecto en el det completo.
pub fn sin_o6h() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| entorno::var_os("SIN_DW3_FRENTE").is_some())
}
