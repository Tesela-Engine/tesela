//! Convolución densa con productos bf16 y acumulación f32 (`vdpbf16ps`).
//!
//! Diseño: los pesos se redondean una vez a bf16 y se empaquetan en pares de K (`[tomas][K/2][16 canales][2]`, 64 B por
//! par de K y bloque de salida). La entrada de la capa (NCHWc16 en f32) se convierte entera a bf16 con `vcvtne2ps2bf16`
//! a un búfer propio del hilo, con el mismo diseño `[bloque][píxel][16]`: el par de K de un píxel son dos canales
//! contiguos, o sea un dword que se difunde con `{1to16}`. Cada instrucción reduce 2 pasos de K con orden fijo: el par
//! se suma dentro de la instrucción y los pares en el orden del bucle. Las activaciones en memoria siguen en f32; el
//! epílogo es el de f32. Mismo bloqueo en K y misma forma de microkernel que `densa.rs`.
#![allow(unsafe_op_in_unsafe_fn)]
#[allow(unused_imports)]
use crate::epilogo::Activacion;
use crate::densa::{ConvDensa, Fase, K, Tap};
use crate::{BLOQUE, Buf64, ErrorRutinas, Formato, bloques};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use std::cell::UnsafeCell;

/// Precisión de los productos de las convoluciones densas: f32 (el de siempre) o bf16 con acumulación f32.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Precision {
    #[default]
    F32,
    Bf16,
    /// Productos enteros `vpdpbusd` en las 1x1 y MatMul con peso que traigan pesos s8 (archivo lateral, ver `int8.rs`);
    /// el resto sigue en f32. Exige AVX512-VNNI: sin ella, todo en f32.
    Int8,
}

/// ¿La CPU tiene AVX512_BF16 (y AVX-512F/BW)?
pub fn hay_bf16() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::hay_avx512() && std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("avx512bf16")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// f32 -> bf16 con redondeo al par; denormales a cero y NaN silenciado (igual que `vcvtneps2bf16`).
pub fn a_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    if b & 0x7f80_0000 == 0 {
        return ((b >> 16) & 0x8000) as u16;
    }
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// bf16 -> f32 (exacto).
pub fn de_bf16(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// Redondea cada valor al bf16 más cercano (se queda en f32).
pub fn redondea_bf16(v: &mut [f32]) {
    for x in v {
        *x = de_bf16(a_bf16(*x));
    }
}

impl ConvDensa {
    /// Pasa la capa a modo bf16: pesos redondeados y empaquetados en pares de K. Solo actúa en NCHWc16 con `cin >= 16`
    /// (el tallo, con 3 canales, se queda en f32: es la capa más sensible y la que menos cuesta). Devuelve la capa
    /// intacta si no aplica (también sin AVX-512 BF16 o con `TESELA_ISA` más bajo: queda en f32); `es_bf16()` dice qué pasó.
    pub fn con_bf16(mut self) -> Result<Self, ErrorRutinas> {
        if self.fmt != Formato::Nchwc16 || self.g.cin < BLOQUE || self.pkb.is_some() || !hay_bf16() {
            return Ok(self);
        }
        self.restaurar_pesos()?;
        redondea_bf16(&mut self.p.pesos);
        let g = self.g;
        let ncob = bloques(g.cout);
        let panel = g.kh * g.kw * self.cieff * BLOQUE;
        if crate::empaquetado::tomar(ncob * panel / 2).is_err() {
            return Ok(self); // sin sitio en el tope: la capa sigue en f32
        }
        let mut pk = Buf64::probar_ceros(ncob * panel / 2).map_err(ErrorRutinas::SinMemoria)?;
        let d = pk.como_mut_u16();
        for oc in 0..g.cout {
            let (ocb, j) = (oc / BLOQUE, oc % BLOQUE);
            for ci in 0..g.cin {
                for ky in 0..g.kh {
                    for kx in 0..g.kw {
                        let dst = (((ocb * g.kh + ky) * g.kw + kx) * self.cieff + (ci / 2) * 2) * BLOQUE + j * 2 + (ci % 2);
                        d[dst] = a_bf16(self.p.pesos[((oc * g.cin + ci) * g.kh + ky) * g.kw + kx]);
                    }
                }
            }
        }
        self.pkb = Some(pk);
        Ok(self)
    }

    /// ¿Corre con productos bf16?
    pub fn es_bf16(&self) -> bool {
        self.pkb.is_some()
    }
}

struct Esc(UnsafeCell<Vec<u16>>);

thread_local! {
    static ESCRATCH: Esc = const { Esc(UnsafeCell::new(Vec::new())) };
}

/// hace crecer el búfer del hilo de la conversión a `n` elementos con una reserva FALIBLE. Crece con la entrada
/// (2 B por elemento NCHWc16): con `resize` una entrada grande abortaba el proceso si el sistema no daba la memoria.
/// Quien llama (las entradas de `ConvDensa`) lo cuenta antes en el presupuesto (`ConvDensa::bytes_trabajo`).
pub(crate) fn asegurar_escratch(n: usize) -> Result<(), crate::memoria::SinMemoria> {
    let total = n.checked_add(64).ok_or(crate::memoria::SinMemoria { bytes: usize::MAX })?;
    ESCRATCH.with(|e| {
        // SAFETY: acceso exclusivo al búfer de este hilo: ningún puntero suyo sigue vivo entre llamadas de una capa.
        let v = unsafe { &mut *e.0.get() };
        if v.len() < total { crate::memoria::redimensionar(v, total, 0) } else { Ok(()) }
    })
}

/// al salir de la capa, el búfer del hilo se suelta si pasa de lo que este hilo puede retener (`con_tope_hilo`,
/// M/16 con un tope de memoria abierto; sin tope, nada cambia).
pub(crate) struct GuardaEscratch;

impl Drop for GuardaEscratch {
    fn drop(&mut self) {
        let tope = crate::reserva::tope_hilo();
        let _ = ESCRATCH.try_with(|e| {
            // SAFETY: la capa terminó: nadie usa ya punteros a este búfer.
            let v = unsafe { &mut *e.0.get() };
            if v.capacity().saturating_mul(2) > tope {
                *v = Vec::new();
            }
        });
    }
}

/// Convierte `nci` planos de `plano` floats (paso `cbs_in`) a bf16 compacto y devuelve el puntero (del hilo, válido
/// hasta la próxima llamada en este hilo), disfrazado de `*const f32`.
/// SAFETY: `inp` debe permitir leer `nci` planos de `plano` floats con paso `cbs_in`; se requiere AVX512_BF16.
pub(crate) unsafe fn convierte_entrada(inp: *const f32, cbs_in: usize, nci: usize, plano: usize) -> *const f32 {
    ESCRATCH.with(|e| {
        let v = &mut *e.0.get();
        let n = nci * plano + 64;
        if v.len() < n {
            v.resize(n, 0);
        }
        #[cfg(feature = "veneno")]
        entorno::veneno::rociar_u16(v);
        let ini = (64 - (v.as_ptr() as usize % 64)) % 64 / 2;
        let base = v.as_mut_ptr().add(ini);
        convierte(inp, cbs_in, nci, plano, base);
        base as *const f32
    })
}

/// Solo para bancos: mide la conversión f32 -> bf16 de la entrada de una capa, `nci` bloques de `plano` floats. Exige AVX512_BF16.
#[doc(hidden)]
pub fn convierte_entrada_banco(inp: &[f32], nci: usize, plano: usize) -> usize {
    // `convierte` cierra cada plano con una carga de 16 floats: `plano` debe ser múltiplo de 16 (en las capas es
    // píxeles·16); y `prod` porque `nci * plano` envolvía en release.
    assert!(hay_bf16() && plano % BLOQUE == 0 && inp.len() >= crate::prod(&[nci, plano]));
    // SAFETY: se comprobó AVX512_BF16 y que `inp` contiene los `nci` planos compactos (paso = plano, múltiplo de 16).
    unsafe { convierte_entrada(inp.as_ptr(), plano, nci, plano) as usize }
}

/// Plan de la conversión repartida de la entrada de una capa bf16: el búfer es el del hilo que llama y las tareas se
/// pueden correr dentro de la propia llamada de la capa (sin llamada aparte al pool).
pub(crate) struct PlanConv {
    base: *mut u16,
    inp: *const f32,
    cbs_in: usize,
    plano: usize,
    tramo: usize,
    por_bloque: usize,
    /// Número de tareas de conversión.
    pub(crate) tareas: usize,
}

// SAFETY: cada tarea escribe un tramo distinto del destino y solo lee la entrada; ambos viven más que el plan.
unsafe impl Sync for PlanConv {}

impl PlanConv {
    /// Puntero a la entrada convertida (bf16 compacto disfrazado de `*const f32`).
    pub(crate) fn resultado(&self) -> *const f32 {
        self.base as *const f32
    }

    /// Convierte la tarea `t` (< `tareas`).
    /// SAFETY: las de `convierte_entrada`; se requiere AVX512_BF16; cada `t` se corre una sola vez.
    pub(crate) unsafe fn tarea(&self, t: usize) {
        let (b, j) = (t / self.por_bloque, t % self.por_bloque);
        let (i0, i1) = (j * self.tramo, ((j + 1) * self.tramo).min(self.plano));
        // SAFETY: tramo [i0, i1) del bloque b: dentro de `plano` y disjunto de los demás; i0 es múltiplo de 32.
        convierte_tramo(self.inp.add(b * self.cbs_in + i0), self.base.add(b * self.plano + i0), i1 - i0);
    }
}

/// Prepara el búfer del hilo y el reparto en tareas de la conversión de `nci` planos de `plano` floats (paso `cbs_in`).
/// SAFETY: `inp` debe permitir leer `nci` planos de `plano` floats con paso `cbs_in` mientras viva el plan.
pub(crate) unsafe fn plan_conversion(inp: *const f32, cbs_in: usize, nci: usize, plano: usize) -> PlanConv {
    let base = ESCRATCH.with(|e| {
        let v = &mut *e.0.get();
        let n = nci * plano + 64;
        if v.len() < n {
            v.resize(n, 0);
        }
        let ini = (64 - (v.as_ptr() as usize % 64)) % 64 / 2;
        v.as_mut_ptr().add(ini)
    });
    let tramo = 4096usize.max(plano.div_ceil(8) / 32 * 32).min(plano.max(32));
    let tramo = tramo.div_ceil(32) * 32;
    let por_bloque = plano.div_ceil(tramo);
    PlanConv { base, inp, cbs_in, plano, tramo, por_bloque, tareas: nci * por_bloque }
}

/// Como `convierte_entrada`, repartida en `hilos` hilos por tramos de bloque y píxeles (resultado idéntico). El búfer es
/// el del hilo que llama. Es una llamada aparte al pool; las capas usan `plan_conversion` dentro de su propia llamada.
/// SAFETY: las de `convierte_entrada`.
pub(crate) unsafe fn convierte_entrada_par(inp: *const f32, cbs_in: usize, nci: usize, plano: usize, hilos: usize) -> *const f32 {
    let pc = plan_conversion(inp, cbs_in, nci, plano);
    if hilos <= 1 || pc.tareas <= 1 || nci * plano < (1 << 16) {
        convierte(inp, cbs_in, nci, plano, pc.base);
        return pc.resultado();
    }
    // SAFETY: AVX512_BF16 exigido por el contrato; cada tarea se corre una vez.
    let f = |t: usize| unsafe { pc.tarea(t) };
    crate::por_tareas(pc.tareas, hilos, &f);
    pc.resultado()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn convierte_tramo(s: *const f32, d: *mut u16, n: usize) {
    let mut i = 0;
    while i + 32 <= n {
        let lo = _mm512_loadu_ps(s.add(i));
        let hi = _mm512_loadu_ps(s.add(i + 16));
        _mm512_storeu_si512(d.add(i) as *mut _, core::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(hi, lo)));
        i += 32;
    }
    if i < n {
        let lo = _mm512_loadu_ps(s.add(i));
        _mm256_storeu_si256(d.add(i) as *mut _, core::mem::transmute::<__m256bh, __m256i>(_mm512_cvtneps_pbh(lo)));
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn convierte_tramo(_: *const f32, _: *mut u16, _: usize) {
    unreachable!("bf16 solo existe en x86_64")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn convierte(inp: *const f32, cbs_in: usize, nci: usize, plano: usize, dst: *mut u16) {
    for b in 0..nci {
        let s = inp.add(b * cbs_in);
        let d = dst.add(b * plano);
        let mut i = 0;
        while i + 32 <= plano {
            let lo = _mm512_loadu_ps(s.add(i));
            let hi = _mm512_loadu_ps(s.add(i + 16));
            _mm512_storeu_si512(d.add(i) as *mut _, core::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(hi, lo)));
            i += 32;
        }
        if i < plano {
            let lo = _mm512_loadu_ps(s.add(i));
            _mm256_storeu_si256(d.add(i) as *mut _, core::mem::transmute::<__m256bh, __m256i>(_mm512_cvtneps_pbh(lo)));
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn convierte(_: *const f32, _: usize, _: usize, _: usize, _: *mut u16) {
    unreachable!("bf16 solo existe en x86_64")
}

/// Microkernel bf16: MR píxeles × NB bloques de 16 canales de salida sobre el trozo de K `fase`. Un paso consume un par
/// de K: pesos `[16][2]` bf16 del bloque (una carga de 64 B) y el dword (par de canales) del píxel, difundido.
/// SAFETY: como `micro` de `densa.rs`, con `inp` y `wp[n]` apuntando a bf16 (`u16`) y todos los desplazamientos en
/// elementos bf16; se requiere AVX512_BF16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
#[inline(never)]
pub(crate) unsafe fn micro_bf16<const MR: usize, const NB: usize>(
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
    let inp = inp as *const u16;
    let z = _mm512_setzero_ps();
    let mut acc0 = [z; MR];
    let mut acc1 = [z; MR];
    let mut acc2 = [z; MR];
    let mut acc3 = [z; MR];
    let carga = |p: *const u16| core::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(p as *const _));
    for t in taps {
        let ibase = inp.offset(t.in_off);
        let wo = t.w_off + fase.cb0 * 256;
        let mut w0 = (wp[0] as *const u16).add(wo);
        let mut w1 = if NB >= 2 { (wp[1] as *const u16).add(wo) } else { w0 };
        let mut w2 = if NB >= 3 { (wp[2] as *const u16).add(wo) } else { w0 };
        let mut w3 = if NB == 4 { (wp[3] as *const u16).add(wo) } else { w0 };
        for cb in fase.cb0..fase.cb1 {
            let ib = ibase.add(cb * k.cbs) as *const i32;
            for jp in 0..8 {
                let wv0 = carga(w0);
                w0 = w0.add(32);
                macro_rules! bc {
                    ($m:expr) => {
                        core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(core::ptr::read_unaligned(ib.add($m * (k.ps / 2) + jp))))
                    };
                }
                if NB == 3 {
                    let wv1 = carga(w1);
                    let wv2 = carga(w2);
                    w1 = w1.add(32);
                    w2 = w2.add(32);
                    for m in 0..MR {
                        let x = bc!(m);
                        acc0[m] = _mm512_dpbf16_ps(acc0[m], x, wv0);
                        acc1[m] = _mm512_dpbf16_ps(acc1[m], x, wv1);
                        acc2[m] = _mm512_dpbf16_ps(acc2[m], x, wv2);
                    }
                } else if NB == 4 {
                    let wv1 = carga(w1);
                    let wv2 = carga(w2);
                    let wv3 = carga(w3);
                    w1 = w1.add(32);
                    w2 = w2.add(32);
                    w3 = w3.add(32);
                    for m in 0..MR {
                        let x = bc!(m);
                        acc0[m] = _mm512_dpbf16_ps(acc0[m], x, wv0);
                        acc1[m] = _mm512_dpbf16_ps(acc1[m], x, wv1);
                        acc2[m] = _mm512_dpbf16_ps(acc2[m], x, wv2);
                        acc3[m] = _mm512_dpbf16_ps(acc3[m], x, wv3);
                    }
                } else if NB == 2 {
                    let wv1 = carga(w1);
                    w1 = w1.add(32);
                    for m in 0..MR {
                        let x = bc!(m);
                        acc0[m] = _mm512_dpbf16_ps(acc0[m], x, wv0);
                        acc1[m] = _mm512_dpbf16_ps(acc1[m], x, wv1);
                    }
                } else {
                    for m in 0..MR {
                        let x = bc!(m);
                        acc0[m] = _mm512_dpbf16_ps(acc0[m], x, wv0);
                    }
                }
            }
        }
    }
    cola_micro!(fase, k, out, res, a, b, MR, NB, acc0, acc1, acc2, acc3);
}

#[cfg(not(target_arch = "x86_64"))]
pub(crate) unsafe fn micro_bf16<const MR: usize, const NB: usize>(_: &K, _: &Fase, _: *const f32, _: &[Tap], _: [*const f32; 4], _: [*const f32; 4], _: [*const f32; 4], _: [*mut f32; 4], _: [*const f32; 4]) {
    unreachable!("bf16 solo existe en x86_64")
}
