//! GEMM con pesos bf16 (`C = A·B`): `B` constante se empaqueta una vez en bf16 por pares de K y las filas de `A` se
//! convierten al vuelo (una vez por llamada, en paralelo) a bf16 con K rellenado a par. El producto es `vdpbf16ps`
//! (acumulación f32, el par de K se suma dentro de la instrucción); las sumas parciales se cierran cada `KC` pares, como
//! en el kernel f32. Paneles de 32 columnas: por par de K, 64 bf16 = `[16 columnas][2]` dos veces.
//!
//! Sin AVX512_BF16 (o con `TESELA_ISA` más bajo) `empaquetar_b_bf16` devuelve `None` y el llamador sigue en f32.
#![allow(unsafe_op_in_unsafe_fn, clippy::too_many_arguments)]
use crate::gemm::BEmpaquetada;
use crate::{Buf64, Isa, a_bf16, hay_bf16, isa};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

const NR: usize = 32;
/// Pares de K por tramo de acumulación.
const KC: usize = 128;
/// Filas por microkernel.
const MR: usize = 8;
/// Elementos u16 del búfer de pila de A convertida por tarea (64 KB).
const ABUF: usize = 32768;

struct Ptr<T>(*mut T);
impl<T> Ptr<T> {
    fn p(&self) -> *mut T {
        self.0
    }
}
// SAFETY: las tareas escriben regiones disjuntas (ver los usos).
unsafe impl<T> Send for Ptr<T> {}
unsafe impl<T> Sync for Ptr<T> {}

/// Empaqueta `b` (`k x n`, orden de filas) en bf16 por pares de K. `None` sin AVX-512 con BF16.
pub fn empaquetar_b_bf16(k: usize, n: usize, b: &[f32]) -> Option<BEmpaquetada> {
    let paneles = n.div_ceil(NR);
    let kp = k.div_ceil(2);
    // `prod`: en release un producto que envuelve aceptaba `b` corto y un búfer de paneles diminuto, y las tareas
    // escribían por puntero crudo más allá.
    let tam = crate::prod(&[paneles, kp, 64]);
    if isa() != Isa::Avx512 || !hay_bf16() || b.len() < crate::prod(&[k, n]) || k == 0 || n == 0 || tam == usize::MAX || crate::empaquetado::tomar(tam / 2).is_err() {
        return None;
    }
    let mut datos = Buf64::probar_ceros(tam.div_ceil(2)).ok()?;
    let d = Ptr(datos.como_mut_u16().as_mut_ptr());
    let dp = &d;
    let f = |p: usize| {
        let cols = NR.min(n - p * NR);
        // SAFETY: el panel `p` ocupa kp*64 elementos u16 exclusivos de esta tarea, dentro del búfer.
        let panel = unsafe { std::slice::from_raw_parts_mut(dp.p().add(p * kp * 64), kp * 64) };
        for q in 0..kp {
            for j in 0..cols {
                for t in 0..2 {
                    let kk = 2 * q + t;
                    if kk < k {
                        panel[(q * NR + j) * 2 + t] = a_bf16(b[kk * n + p * NR + j]);
                    }
                }
            }
        }
    };
    crate::por_tareas(paneles, if k * n >= 1 << 18 { 8 } else { 1 }, &f);
    Some(BEmpaquetada { k, n, nr: NR, datos, mitad: false, bf: true })
}

thread_local! {
    /// Búfer de la A convertida que el hilo retiene entre llamadas. `lote` lo SACA (`take`) mientras dura y lo devuelve en
    /// `GuardaA`: el epílogo es código del llamador y puede llamar a otro GEMM bf16 en este hilo, que encuentra el búfer
    /// vacío y reserva el suyo (revisión).
    static AESC: Cell<Vec<u16>> = const { Cell::new(Vec::new()) };
}

/// Convierte una fila de `k` floats a bf16 y rellena con ceros hasta `kpad`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn conv_fila(s: *const f32, d: *mut u16, k: usize, kpad: usize) {
    let mut i = 0;
    while i + 32 <= k {
        let lo = _mm512_loadu_ps(s.add(i));
        let hi = _mm512_loadu_ps(s.add(i + 16));
        _mm512_storeu_si512(d.add(i) as *mut _, core::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(hi, lo)));
        i += 32;
    }
    while i < k {
        let r = (k - i).min(16);
        let v = _mm512_maskz_loadu_ps(((1u32 << r) - 1) as u16, s.add(i));
        let mut tmp = [0u16; 16];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut _, core::mem::transmute::<__m256bh, __m256i>(_mm512_cvtneps_pbh(v)));
        core::ptr::copy_nonoverlapping(tmp.as_ptr(), d.add(i), r);
        i += r;
    }
    if kpad > k {
        *d.add(k) = 0;
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn conv_fila(_: *const f32, _: *mut u16, _: usize, _: usize) {
    unreachable!("bf16 solo existe en x86_64")
}

/// `C[oc..] = A[oa..] · B` para cada `(oa, oc)` del lote; `B` empaquetada con `empaquetar_b_bf16`. El llamador comprobó
/// los tamaños de A y C y que hay AVX-512 con BF16.
#[cfg(target_arch = "x86_64")]
pub(crate) fn lote(m: usize, lote: &[(usize, usize)], a: &[f32], bp: &BEmpaquetada, c: &mut [f32], hilos: usize, epi: Option<crate::Epilogo>) -> Result<(), crate::ErrorRutinas> {
    let (n, k) = (bp.n, bp.k);
    let kpad = k.div_ceil(2) * 2;
    let kp = kpad / 2;
    let paneles = n.div_ceil(NR);
    let flops = 2.0 * (lote.len() * m * n * k) as f64;
    let h = if flops < 3.0e6 && n * k < (1 << 20) { 1 } else { hilos.max(1) };
    // con epílogo y filas de sobra, cada tarea calcula un bloque de filas con TODOS los paneles y aplica el epílogo a
    // filas completas (una llamada por fila, no por tramo de 32 columnas), con el bloque aún en caché.
    {
        let bloque = if h == 1 { 4 * MR } else { [4 * MR, 2 * MR, MR].into_iter().find(|&b| m.div_ceil(b) >= 2 * h).unwrap_or(MR) };
        let bloques = m.div_ceil(bloque);
        // A se convierte por grupos de filas en un búfer de PILA de la tarea (nada por hilo prestado durante el epílogo).
        let grupo = ((ABUF / kpad.max(1)) / MR * MR).min(bloque);
        let b_cabe = n * kpad * 2 <= 512 << 10;
        // A 1 hilo, una B que no cabe en L2 se relee en cada bloque (minilm_l6 1 h +3 %): por paneles y epílogo después.
        // Sin epílogo solo si hay hilos y B cabe en L2: a 1 hilo, o con B grande, el reparto por paneles de antes es más rápido.
        let usa = if epi.is_some() { if h == 1 { b_cabe } else { bloques >= 2 * h && (bloque == 4 * MR || b_cabe) } } else { h > 1 && bloques >= 2 * h && b_cabe };
        if grupo >= MR && usa {
            let total = lote.len() * bloques;
            let pc = Ptr(c.as_mut_ptr());
            let sig = AtomicUsize::new(0);
            let obra = || {
                let mut abuf = std::mem::MaybeUninit::<[u16; ABUF]>::uninit();
                let abp = abuf.as_mut_ptr() as *mut u16;
                // con veneno, la pila de A también se rocía (antes lo hacía el búfer por hilo).
                #[cfg(feature = "veneno")]
                if let Some(b) = entorno::veneno::byte() {
                    // SEGURIDAD: abp apunta a ABUF u16 propios de esta tarea; se escriben bytes sin crear referencia a memoria sin inicializar.
                    unsafe { std::ptr::write_bytes(abp, b, ABUF) };
                }
                let pc = &pc;
                loop {
                    let t = sig.fetch_add(1, Ordering::Relaxed);
                    if t >= total {
                        break;
                    }
                    let (bi, mb) = (t / bloques, t % bloques);
                    let oc = lote[bi].1;
                    let (m0, m1) = (mb * bloque, ((mb + 1) * bloque).min(m));
                    // SAFETY: AVX512_BF16 confirmado; A y C se comprobaron; cada tarea escribe filas m0..m1 del item bi, distintas de las demás;
                    // `abp` es la pila de esta tarea (ABUF elementos) y cada grupo usa grupo·kpad <= ABUF.
                    unsafe {
                        let mut g0 = m0;
                        while g0 < m1 {
                            let g1 = (g0 + grupo).min(m1);
                            for r in g0..g1 {
                                conv_fila(a.as_ptr().add(lote[bi].0 + r * k), abp.add((r - g0) * kpad), k, kpad);
                            }
                            for p in 0..paneles {
                                let (j0, cols) = (p * NR, NR.min(n - p * NR));
                                let cp = pc.p().add(oc + g0 * n + j0);
                                let bpan = (bp.datos.como_ref().as_ptr() as *const u16).add(p * kp * 64);
                                let mut i = g0;
                                while i < g1 {
                                    let r = (g1 - i).min(MR);
                                    k_bf(r, kp, abp.add((i - g0) * kpad) as *const u16, kpad, bpan, cp.add((i - g0) * n), n, cols);
                                    i += r;
                                }
                            }
                            g0 = g1;
                        }
                        if let Some(epi) = epi {
                            for r in m0..m1 {
                                let mut j = 0;
                                while j < n {
                                    let w = (n - j).min(1024);
                                    epi(oc / n + r, j, std::slice::from_raw_parts_mut(pc.p().add(oc + r * n + j), w));
                                    j += w;
                                }
                            }
                        }
                    }
                }
            };
            let nh = h.min(total);
            if nh <= 1 {
                obra();
            } else {
                crate::pool::en_paralelo(nh, &obra);
            }
            return Ok(());
        }
    }

    // 1) A -> bf16 con K par, en el búfer del hilo (válido durante esta llamada).
    // El llamador comprobó A y C (`lote.len()·m·n <= c.len()`), así que esto solo desborda con lotes imposibles.
    // el búfer crece con la entrada (la mitad de A): con reserva FALIBLE (antes `resize`, aborto si no cabía) y la
    // guarda lo suelta al salir si pasa de lo que el hilo puede retener (M/16 con tope de memoria), como el.
    let sin_memoria = || crate::ErrorRutinas::SinMemoria(crate::memoria::SinMemoria { bytes: usize::MAX });
    let total_a = lote.len().checked_mul(m).and_then(|x| x.checked_mul(kpad)).filter(|x| x.checked_add(32).is_some()).ok_or_else(sin_memoria)?;
    let mut guarda = GuardaA(AESC.with(Cell::take));
    let abase: *mut u16 = {
        let v = &mut guarda.0;
        if v.len() < total_a + 32 {
            crate::memoria::redimensionar(v, total_a + 32, 0).map_err(crate::ErrorRutinas::SinMemoria)?;
        }
        #[cfg(feature = "veneno")]
        entorno::veneno::rociar_u16(v);
        let ini = (64 - (v.as_ptr() as usize % 64)) % 64 / 2;
        // SAFETY: ini < 32 y el búfer tiene total_a + 32 elementos.
        unsafe { v.as_mut_ptr().add(ini) }
    };
    let filas_tarea = (16384 / kpad.max(1)).clamp(1, m.max(1));
    let por_item = m.div_ceil(filas_tarea);
    let pa = Ptr(abase);
    let pac = &pa;
    let conv = |t: usize| {
        let (i, j) = (t / por_item, t % por_item);
        let (r0, r1) = (j * filas_tarea, ((j + 1) * filas_tarea).min(m));
        let oa = lote[i].0;
        for r in r0..r1 {
            // SAFETY: AVX512_BF16 confirmado por el llamador; la fila r del item i de A existe (comprobado) y su destino es exclusivo.
            unsafe { conv_fila(a.as_ptr().add(oa + r * k), pac.p().add((i * m + r) * kpad), k, kpad) };
        }
    };
    crate::por_tareas(lote.len() * por_item, if lote.len() * m * k >= 1 << 16 { h } else { 1 }, &conv);
    // Sin bloques de filas (pocas filas, o una B que no cabe en L2 por bloque): el GEMM va por paneles y el epílogo después,
    // por filas completas (en serie si C es chica, si no repartido por bloques de filas).
    let serie = epi;
    // 2) tareas (item, panel, tramo de filas)
    let base = lote.len() * paneles;
    let trozos_m = if base >= h * 2 { 1 } else { (h * 3).div_ceil(base).min(m.div_ceil(MR)) };
    let mchunk = if trozos_m <= 1 { m } else { m.div_ceil(trozos_m).div_ceil(MR) * MR };
    let n_m = m.div_ceil(mchunk);
    let total = base * n_m;
    let pc = Ptr(c.as_mut_ptr());
    let sig = AtomicUsize::new(0);
    let obra = || {
        let (pc, pa) = (&pc, &pa);
        loop {
            let t = sig.fetch_add(1, Ordering::Relaxed);
            if t >= total {
                break;
            }
            let (bi, resto) = (t / (paneles * n_m), t % (paneles * n_m));
            let (p, mi) = (resto / n_m, resto % n_m);
            let oc = lote[bi].1;
            let (m0, m1) = (mi * mchunk, ((mi + 1) * mchunk).min(m));
            let (j0, cols) = (p * NR, NR.min(n - p * NR));
            // SAFETY: AVX512_BF16 confirmado; A (convertida) y C se comprobaron; cada tarea escribe una región distinta de C.
            unsafe {
                let ap = pa.p().add((bi * m + m0) * kpad) as *const u16;
                let cp = pc.p().add(oc + m0 * n + j0);
                let bpan = (bp.datos.como_ref().as_ptr() as *const u16).add(p * kp * 64);
                let mut i = m0;
                while i < m1 {
                    let r = (m1 - i).min(MR);
                    k_bf(r, kp, ap.add((i - m0) * kpad), kpad, bpan, cp.add((i - m0) * n), n, cols);
                    i += r;
                }
            }
        }
    };
    let nh = h.min(total);
    if nh <= 1 {
        obra();
    } else {
        crate::pool::en_paralelo(nh, &obra);
    }
    if let Some(epi) = serie {
        let fila = |oc: usize, r: usize| {
            let mut j = 0;
            while j < n {
                let w = (n - j).min(1024);
                // SAFETY: la región de C del item (m·n) se comprobó en el llamador, las tareas del GEMM ya terminaron y cada fila la toma una sola tarea.
                epi(oc / n + r, j, unsafe { std::slice::from_raw_parts_mut(pc.p().add(oc + r * n + j), w) });
                j += w;
            }
        };
        if lote.len() * m * n <= 1 << 16 {
            for &(_, oc) in lote {
                (0..m).for_each(|r| fila(oc, r));
            }
        } else {
            let bl = m.div_ceil(MR);
            crate::por_tareas(lote.len() * bl, h, &|t| {
                let (bi, b) = (t / bl, t % bl);
                (b * MR..((b + 1) * MR).min(m)).for_each(|r| fila(lote[bi].1, r));
            });
        }
    }
    Ok(())
}

/// solo la pasada de conversión de A (como en `lote`), a un búfer ajeno.
#[doc(hidden)]
#[cfg(target_arch = "x86_64")]
pub fn banco_conv(m: usize, k: usize, a: &[f32], out: &mut [u16], hilos: usize) -> Result<(), &'static str> {
    if isa() != Isa::Avx512 || !hay_bf16() {
        return Err("sin AVX-512 con BF16");
    }
    let kpad = k.div_ceil(2) * 2;
    let (mk, mkpad) = (m.checked_mul(k), m.checked_mul(kpad).and_then(|x| x.checked_add(32)));
    if !matches!((mk, mkpad), (Some(x), Some(y)) if a.len() >= x && out.len() >= y) {
        return Err("tamaños de A o de la salida insuficientes (o desbordan)");
    }
    let filas_tarea = (16384 / kpad.max(1)).clamp(1, m.max(1));
    let por_item = m.div_ceil(filas_tarea);
    let po = Ptr(out.as_mut_ptr());
    let poc = &po;
    let conv = |t: usize| {
        let (r0, r1) = (t * filas_tarea, ((t + 1) * filas_tarea).min(m));
        for r in r0..r1 {
            // SEGURIDAD: AVX512_BF16 confirmado arriba; r < m, así que A (m·k, comprobado sin desborde) y la salida (m·kpad + 32) cubren la fila.
            unsafe { conv_fila(a.as_ptr().add(r * k), poc.p().add(r * kpad), k, kpad) };
        }
    };
    crate::por_tareas(por_item, if m * k >= 1 << 16 { hilos } else { 1 }, &conv);
    Ok(())
}

/// solo el kernel, con A ya convertida (`abf`, `kpad` por fila), reparto por paneles como `lote` sin epílogo.
#[doc(hidden)]
#[cfg(target_arch = "x86_64")]
pub fn banco_kernel(m: usize, abf: &[u16], bp: &BEmpaquetada, c: &mut [f32], hilos: usize) -> Result<(), &'static str> {
    if isa() != Isa::Avx512 || !hay_bf16() || !bp.bf || bp.nr != NR {
        return Err("sin AVX-512 con BF16, o B no empaquetada con empaquetar_b_bf16");
    }
    let (n, k) = (bp.n, bp.k);
    let kpad = k.div_ceil(2) * 2;
    let kp = kpad / 2;
    let paneles = n.div_ceil(NR);
    if !matches!((m.checked_mul(kpad), m.checked_mul(n)), (Some(x), Some(y)) if abf.len() >= x && c.len() >= y) {
        return Err("tamaños de A o de C insuficientes (o desbordan)");
    }
    let h = hilos.max(1);
    let trozos_m = if paneles >= h * 2 { 1 } else { (h * 3).div_ceil(paneles).min(m.div_ceil(MR)) };
    let mchunk = if trozos_m <= 1 { m } else { m.div_ceil(trozos_m).div_ceil(MR) * MR };
    let n_m = m.div_ceil(mchunk);
    let total = paneles * n_m;
    let pc = Ptr(c.as_mut_ptr());
    let sig = AtomicUsize::new(0);
    let obra = || {
        let pc = &pc;
        loop {
            let t = sig.fetch_add(1, Ordering::Relaxed);
            if t >= total {
                break;
            }
            let (p, mi) = (t / n_m, t % n_m);
            let (m0, m1) = (mi * mchunk, ((mi + 1) * mchunk).min(m));
            let (j0, cols) = (p * NR, NR.min(n - p * NR));
            // SEGURIDAD: AVX512_BF16 y B bf16 confirmados arriba; abf (m·kpad) y c (m·n) comprobados sin desborde; cada tarea escribe
            // paneles/trozos de filas distintos; el panel p < paneles existe en bp.datos.
            unsafe {
                let ap = abf.as_ptr().add(m0 * kpad);
                let cp = pc.p().add(m0 * n + j0);
                let bpan = (bp.datos.como_ref().as_ptr() as *const u16).add(p * kp * 64);
                let mut i = m0;
                while i < m1 {
                    let r = (m1 - i).min(MR);
                    k_bf(r, kp, ap.add((i - m0) * kpad), kpad, bpan, cp.add((i - m0) * n), n, cols);
                    i += r;
                }
            }
        }
    };
    let nh = h.min(total);
    if nh <= 1 { obra() } else { crate::pool::en_paralelo(nh, &obra) }
    Ok(())
}

/// Dueña del búfer de la A convertida durante `lote`; al salir lo devuelve al hilo, salvo que pase de lo que este hilo puede
/// retener (`con_tope_hilo`). Si una llamada reentrante (desde el epílogo) dejó otro, se queda el de mayor capacidad.
#[cfg(target_arch = "x86_64")]
struct GuardaA(Vec<u16>);

#[cfg(target_arch = "x86_64")]
impl Drop for GuardaA {
    fn drop(&mut self) {
        let propio = std::mem::take(&mut self.0);
        if propio.capacity().saturating_mul(2) > crate::reserva::tope_hilo() {
            return;
        }
        let _ = AESC.try_with(|e| {
            let otro = e.take();
            e.set(if otro.capacity() > propio.capacity() { otro } else { propio });
        });
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn lote(_: usize, _: &[(usize, usize)], _: &[f32], _: &BEmpaquetada, _: &mut [f32], _: usize, _: Option<crate::Epilogo>) -> Result<(), crate::ErrorRutinas> {
    unreachable!("bf16 solo existe en x86_64")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn k_bf(r: usize, kp: usize, a: *const u16, lda: usize, b: *const u16, c: *mut f32, ldc: usize, cols: usize) {
    match r {
        1 => k_bf_n::<1>(kp, a, lda, b, c, ldc, cols),
        2 => k_bf_n::<2>(kp, a, lda, b, c, ldc, cols),
        3 => k_bf_n::<3>(kp, a, lda, b, c, ldc, cols),
        4 => k_bf_n::<4>(kp, a, lda, b, c, ldc, cols),
        5 => k_bf_n::<5>(kp, a, lda, b, c, ldc, cols),
        6 => k_bf_n::<6>(kp, a, lda, b, c, ldc, cols),
        7 => k_bf_n::<7>(kp, a, lda, b, c, ldc, cols),
        _ => k_bf_n::<8>(kp, a, lda, b, c, ldc, cols),
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn k_bf_n<const R: usize>(kp: usize, a: *const u16, lda: usize, b: *const u16, c: *mut f32, ldc: usize, cols: usize) {
    let z = _mm512_setzero_ps();
    let mut tot = [[z; 2]; R];
    let mut q0 = 0;
    while q0 < kp {
        let q1 = (q0 + KC).min(kp);
        let mut acc = [[z; 2]; R];
        for q in q0..q1 {
            let bq = b.add(q * 64);
            let w0 = core::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(bq as *const _));
            let w1 = core::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(bq.add(32) as *const _));
            for r in 0..R {
                let x = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(core::ptr::read_unaligned((a.add(r * lda) as *const i32).add(q))));
                acc[r][0] = _mm512_dpbf16_ps(acc[r][0], x, w0);
                acc[r][1] = _mm512_dpbf16_ps(acc[r][1], x, w1);
            }
        }
        for r in 0..R {
            tot[r][0] = _mm512_add_ps(tot[r][0], acc[r][0]);
            tot[r][1] = _mm512_add_ps(tot[r][1], acc[r][1]);
        }
        q0 = q1;
    }
    for r in 0..R {
        let cp = c.add(r * ldc);
        if cols >= 32 {
            _mm512_storeu_ps(cp, tot[r][0]);
            _mm512_storeu_ps(cp.add(16), tot[r][1]);
        } else if cols > 16 {
            _mm512_storeu_ps(cp, tot[r][0]);
            _mm512_mask_storeu_ps(cp.add(16), ((1u32 << (cols - 16)) - 1) as u16, tot[r][1]);
        } else {
            _mm512_mask_storeu_ps(cp, ((1u32 << cols) - 1) as u16, tot[r][0]);
        }
    }
}

/// Referencia escalar del mismo cálculo: pesos y activaciones redondeados a bf16, productos exactos (bf16 x bf16 cabe
/// en f32), acumulación en f64. Para las pruebas.
pub fn gemm_bf16_ref(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f64;
            for t in 0..k {
                s += crate::de_bf16(a_bf16(a[i * k + t])) as f64 * crate::de_bf16(a_bf16(b[t * n + j])) as f64;
            }
            c[i * n + j] = s as f32;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// piezas de la atención por teselas en bf16. Un hilo, sin estado propio: el llamador pone los búferes.
// ---------------------------------------------------------------------------------------------------------------------

/// ¿Se puede correr la atención bf16 aquí? (AVX-512 activo con BF16.)
pub fn atencion_bf16_disponible() -> bool {
    isa() == Isa::Avx512 && hay_bf16()
}

/// Elementos u16 por fila de una `A` bf16 con `k` columnas (K rellenado a par).
pub fn ancho_a_bf16(k: usize) -> usize {
    k.div_ceil(2) * 2
}

/// Bytes de un `BEmpaquetada` bf16 de `k x n` (paneles de 32 columnas, K por pares), o `None` si desborda.
pub fn bytes_emp_bf16(k: usize, n: usize) -> Option<usize> {
    n.div_ceil(NR)
        .checked_mul(k.div_ceil(2))?
        .checked_mul(128)?
        .checked_add(64)
}

fn comprobar_vista(
    que: &'static str,
    necesario: usize,
    hay: usize,
) -> Result<(), crate::ErrorRutinas> {
    if hay < necesario {
        return Err(crate::ErrorRutinas::Longitud {
            que,
            esperada: necesario,
            recibida: hay,
        });
    }
    Ok(())
}

/// Empaqueta una vista de `B` (`k x n`: `B[ob + kk·ldb + j]` o, con `trans_b`, `B[ob + j·ldb + kk]`) en bf16 por pares de K,
/// como `empaquetar_b_bf16` pero para un temporal de una llamada (sin tocar el tope de compilación; reserva falible).
/// `Forma` sin AVX-512 con BF16; `Longitud` si la vista no cabe; `SinMemoria` si no cupo.
pub fn empaquetar_vista_bf16(
    k: usize,
    n: usize,
    b: &[f32],
    ob: usize,
    ldb: usize,
    trans_b: bool,
) -> Result<BEmpaquetada, crate::ErrorRutinas> {
    if !atencion_bf16_disponible() || k == 0 || n == 0 {
        return Err(crate::ErrorRutinas::Forma(
            "empaquetar_vista_bf16: sin AVX-512 BF16 o vacío".into(),
        ));
    }
    let fin = |filas: usize, ld: usize, ancho: usize| {
        filas
            .checked_mul(ld)
            .and_then(|t| ob.checked_add(t))
            .and_then(|t| t.checked_add(ancho))
            .unwrap_or(usize::MAX)
    };
    let largo = if trans_b {
        fin(n - 1, ldb, k)
    } else {
        fin(k - 1, ldb, n)
    };
    comprobar_vista("B", largo, b.len())?;
    let paneles = n.div_ceil(NR);
    let kp = k.div_ceil(2);
    let tam = crate::prod(&[paneles, kp, 64]);
    if tam == usize::MAX {
        return Err(crate::ErrorRutinas::Forma(
            "empaquetar_vista_bf16: tamaño".into(),
        ));
    }
    let mut datos =
        Buf64::probar_ceros(tam.div_ceil(2)).map_err(crate::ErrorRutinas::SinMemoria)?;
    let d = datos.como_mut_u16();
    for p in 0..paneles {
        let cols = NR.min(n - p * NR);
        let panel = &mut d[p * kp * 64..][..kp * 64];
        if trans_b {
            for j in 0..cols {
                let col = &b[ob + (p * NR + j) * ldb..][..k];
                for (kk, &x) in col.iter().enumerate() {
                    panel[((kk / 2) * NR + j) * 2 + (kk & 1)] = a_bf16(x);
                }
            }
        } else {
            for kk in 0..k {
                let fila = &b[ob + kk * ldb + p * NR..][..cols];
                let base = (kk / 2) * NR * 2 + (kk & 1);
                for (j, &x) in fila.iter().enumerate() {
                    panel[base + j * 2] = a_bf16(x);
                }
            }
        }
    }
    Ok(BEmpaquetada {
        k,
        n,
        nr: NR,
        datos,
        mitad: false,
        bf: true,
    })
}

/// Convierte `filas` filas de `k` floats (`src[off + f·ld ..]`) a bf16 en `dst` con paso `ldd` (>= `ancho_a_bf16(k)`);
/// la columna de relleno de un `k` impar queda en cero.
pub fn convertir_filas_bf16(
    src: &[f32],
    off: usize,
    ld: usize,
    filas: usize,
    k: usize,
    dst: &mut [u16],
    ldd: usize,
) -> Result<(), crate::ErrorRutinas> {
    if filas == 0 {
        return Ok(());
    }
    if !atencion_bf16_disponible() || ldd < ancho_a_bf16(k) {
        return Err(crate::ErrorRutinas::Forma(
            "convertir_filas_bf16: ISA o paso".into(),
        ));
    }
    let fin = (filas - 1)
        .checked_mul(ld)
        .and_then(|t| off.checked_add(t))
        .and_then(|t| t.checked_add(k))
        .unwrap_or(usize::MAX);
    comprobar_vista("A", fin, src.len())?;
    comprobar_vista(
        "A bf16",
        (filas - 1)
            .saturating_mul(ldd)
            .saturating_add(ancho_a_bf16(k)),
        dst.len(),
    )?;
    for f in 0..filas {
        // SAFETY: AVX512_BF16 confirmado arriba; la fila f de `src` (k elementos) y la de `dst` (kpad elementos) están
        // dentro de sus rebanadas (comprobado) y `dst` es exclusivo (&mut).
        unsafe {
            conv_fila(
                src.as_ptr().add(off + f * ld),
                dst.as_mut_ptr().add(f * ldd),
                k,
                ancho_a_bf16(k),
            )
        };
    }
    Ok(())
}

/// `C[f·ldc + j] = Σ A[f·lda ..]·B` para `f < m`, con `A` ya en bf16 (K par, relleno en cero) y `bp` de `empaquetar_*_bf16`.
/// Un hilo. Mismos kernels y mismo orden de suma que `lote`.
pub fn gemm_a_bf16(
    m: usize,
    a: &[u16],
    lda: usize,
    bp: &BEmpaquetada,
    c: &mut [f32],
    ldc: usize,
) -> Result<(), crate::ErrorRutinas> {
    if m == 0 {
        return Ok(());
    }
    let (n, k) = (bp.n, bp.k);
    let kp = k.div_ceil(2);
    if !bp.bf || !atencion_bf16_disponible() || lda < kp * 2 || ldc < n {
        return Err(crate::ErrorRutinas::Forma(
            "gemm_a_bf16: B no es bf16, ISA, lda o ldc".into(),
        ));
    }
    comprobar_vista(
        "A bf16",
        (m - 1).saturating_mul(lda).saturating_add(kp * 2),
        a.len(),
    )?;
    comprobar_vista("C", (m - 1).saturating_mul(ldc).saturating_add(n), c.len())?;
    let paneles = n.div_ceil(NR);
    comprobar_vista("B bf16", paneles * kp * 64, bp.datos.como_ref().len() * 2)?;
    let (ap, cp) = (a.as_ptr(), c.as_mut_ptr());
    let bb = bp.datos.como_ref().as_ptr() as *const u16;
    for p in 0..paneles {
        let (j0, cols) = (p * NR, NR.min(n - p * NR));
        let mut i = 0;
        while i < m {
            let r = (m - i).min(MR);
            // SAFETY: AVX512_BF16 confirmado; las filas i..i+r de A (kp pares) y de C (cols columnas desde j0) están dentro
            // de sus rebanadas (comprobado arriba), el panel p de B tiene kp·64 u16 (comprobado) y C es exclusivo (&mut).
            unsafe {
                k_bf(
                    r,
                    kp,
                    ap.add(i * lda),
                    lda,
                    bb.add(p * kp * 64),
                    cp.add(i * ldc + j0),
                    ldc,
                    cols,
                )
            };
            i += r;
        }
    }
    Ok(())
}
