//! Atención por teselas de filas: `softmax(escala(Q·Kᵀ))·V` sin materializar la matriz de atención.
//! Cada fila de la salida depende solo de la misma fila de `S`, así que una tarea calcula `t` filas de `S` en un scratch
//! propio (que cabe en L2), les aplica el epílogo y el Softmax por fila y las multiplica por `V`. Usa los mismos kernels
//! (`sgemm_lote_vista`) y el mismo `softmax_filas_f32_h` de la ruta de tres etapas, con el mismo orden de suma por
//! elemento: la salida es idéntica bit a bit.
use crate::gemm::{BEmpaquetada, Epilogo, empaquetar_vista, sgemm_lote_vista, sgemm_vista_emp};
use crate::memoria;
use crate::{Corte, ErrorRutinas, Isa, isa};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

/// Bytes de scratch por tarea (dos tesela de `S`) que caben en el L2 de un núcleo (1 MiB en Zen 5) con holgura.
const SCRATCH_TAREA: usize = 768 * 1024;
/// Menos filas que esto y el kernel repite demasiado el empaquetado de `K` por tesela (medido: 8 filas, x0.4-0.99).
pub const MIN_FILAS_TESELA: usize = 32;
/// Un lote enorme no se comprueba (el llamador sigue por el camino de siempre).
const MAX_LOTE: usize = 1024;
/// Tope de bytes del empaquetado compartido de K y V de una llamada. Por encima se empaqueta en cada tesela, como
/// antes. El llamador puede bajarlo (`atencion_teselas_tope`): el ejecutor lo cuenta en el presupuesto de memoria.
pub const MAX_EMPAQUE: usize = 64 << 20;
/// Hasta aquí el temporal se recicla en la reserva al volver; uno mayor se devuelve al sistema: no se retiene
/// más de lo que el empaque necesita de ordinario (modelos reales: 1-10 MiB).
const RETENER_MAX: usize = 16 << 20;

/// Filas por tesela para claves de largo `n`, o `None` si el scratch de una tesela útil no cabe en L2 (n grande) o `n` es
/// demasiado corto para que la tesela valga la pena.
pub fn filas_tesela(n: usize) -> Option<usize> {
    if n < 2 {
        return None;
    }
    let t = (SCRATCH_TAREA / (8 * n)) / 8 * 8;
    (t >= MIN_FILAS_TESELA).then_some(t.min(128))
}

/// Geometría de una atención: `m` consultas, `n` claves, `dh` = largo de la cabeza en Q/K, `dv` = en V y la salida.
#[derive(Clone, Copy, Debug)]
pub struct GeomAtencion {
    pub m: usize,
    pub n: usize,
    pub dh: usize,
    pub dv: usize,
    pub ldq: usize,
    pub ldk: usize,
    pub ldv: usize,
    pub ldo: usize,
}

struct PtrSal(*mut f32);
// SEGURIDAD: cada tarea escribe solo las filas de su tesela dentro de la región de su elemento de lote; `atencion_teselas`
// comprueba antes que esas regiones no se solapan y caben en `out`, y el puntero no sobrevive a la llamada.
unsafe impl Send for PtrSal {}
unsafe impl Sync for PtrSal {}

fn regiones_disjuntas(m: usize, w: usize, ld: usize, ocs: &[usize]) -> bool {
    let (m, w, ld) = (m as i128, w as i128, ld as i128);
    for i in 0..ocs.len() {
        for j in i + 1..ocs.len() {
            let d = ocs[j] as i128 - ocs[i] as i128;
            let q = d.div_euclid(ld);
            if [q, q + 1].iter().any(|&di| di.abs() < m && (d - di * ld).abs() < w) {
                return false;
            }
        }
    }
    true
}

fn fin(desp: usize, filas: usize, ld: usize, ancho: usize) -> usize {
    filas.checked_mul(ld).and_then(|t| desp.checked_add(t)).and_then(|t| t.checked_add(ancho)).unwrap_or(usize::MAX)
}

/// `out[oo + i·ldo + j] = Σ_c softmax_fila(epi(Q[oq + i·ldq ..]·K[ok + c·ldk ..]))[c] · V[ov + c·ldv + j]` para cada
/// `(oq, ok, ov, oo)` del lote, con `i < m`, `j < dv`. `epi` se aplica a cada tramo de `S` (fila relativa a la tesela,
/// columna, tramo): solo para pasos que no dependan de la fila (escalas). Sobrescribe esas posiciones de `out`.
///
/// `Err(Forma)` antes de escribir nada si el caso no lo cubre (`n < 2`, `dv < 2`, ISA escalar, `filas` fuera de rango,
/// regiones de salida solapadas, lote enorme): el llamador sigue por la ruta de tres etapas. `Err(Cortado)` si el corte
/// vence a mitad (la salida queda incompleta); `Err(SinMemoria)` si no cupo el scratch.
#[allow(clippy::too_many_arguments)]
pub fn atencion_teselas(
    g: GeomAtencion,
    lote: &[(usize, usize, usize, usize)],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    filas: usize,
    hilos: usize,
    epi: Option<Epilogo>,
    corte: Option<&Corte<'_>>,
) -> Result<(), ErrorRutinas> {
    atencion_teselas_tope(g, lote, q, k, v, out, filas, hilos, epi, corte, MAX_EMPAQUE)
}

/// Offsets distintos de un campo del lote (K o V) y, por elemento, el índice de su offset: los elementos que comparten la
/// vista (una K de 2D contra una Q en lote) comparten el panel empaquetado.
struct Unicos {
    desp: Vec<usize>,
    de: Vec<usize>,
}

type Elem = (usize, usize, usize, usize);

fn unicos(lote: &[Elem], campo: impl Fn(&Elem) -> usize) -> Result<Unicos, memoria::SinMemoria> {
    let mut orden: Vec<(usize, usize)> = memoria::con_capacidad(lote.len())?;
    orden.extend(lote.iter().enumerate().map(|(e, l)| (campo(l), e)));
    orden.sort_unstable();
    let mut desp: Vec<usize> = memoria::con_capacidad(lote.len())?;
    let mut de: Vec<usize> = memoria::ceros(lote.len())?;
    for &(o, e) in &orden {
        if desp.last() != Some(&o) {
            desp.push(o);
        }
        de[e] = desp.len() - 1;
    }
    Ok(Unicos { desp, de })
}

/// Plan del empaque compartido: los K y V distintos y sus bytes. `None` si no se comparte (una sola tesela por cabeza) o
/// el tamaño desborda.
fn plan_empaque(g: GeomAtencion, lote: &[Elem], filas: usize, bf16: bool) -> Result<Option<(Unicos, Unicos, usize)>, memoria::SinMemoria> {
    let GeomAtencion { m, n, dh, dv, .. } = g;
    // La ruta bf16 siempre empaqueta (no tiene la variante «cada tesela empaqueta lo suyo»).
    if filas == 0 || (!bf16 && m.div_ceil(filas) < 2) || lote.is_empty() {
        return Ok(None);
    }
    let ancho = crate::gemm::ancho_panel_actual();
    let panel = |c: usize, k: usize| {
        if bf16 {
            crate::bytes_emp_bf16(k, c)
        } else {
            c.div_ceil(ancho).checked_mul(ancho)?.checked_mul(k)?.checked_mul(4)?.checked_add(64)
        }
    };
    let (Some(bk), Some(bv)) = (panel(n, dh), panel(dv, n)) else { return Ok(None) };
    let (uk, uv) = (unicos(lote, |l| l.1)?, unicos(lote, |l| l.2)?);
    let total = uk.desp.len().checked_mul(bk).and_then(|a| a.checked_add(uv.desp.len().checked_mul(bv)?));
    Ok(total.map(|t| (uk, uv, t)))
}

/// Bytes del temporal con que `atencion_teselas` empaqueta K y V una vez por elemento distinto, o `None` si no empaqueta
/// (una sola tesela por cabeza, o no cabe el plan). El ejecutor lo cuenta en el presupuesto antes de llamar.
pub fn bytes_empaque(g: GeomAtencion, lote: &[Elem], filas: usize) -> Option<usize> {
    plan_empaque(g, lote, filas, false).ok().flatten().map(|p| p.2)
}

/// Como `bytes_empaque` para la ruta bf16 (`atencion_teselas_tope_bf16`): paneles de 2 bytes, y empaqueta aun con una sola
/// tesela por cabeza. `None` si el plan desborda o la ISA no sirve.
pub fn bytes_empaque_bf16(g: GeomAtencion, lote: &[Elem], filas: usize) -> Option<usize> {
    if !crate::atencion_bf16_disponible() {
        return None;
    }
    plan_empaque(g, lote, filas, true).ok().flatten().map(|p| p.2)
}

/// Como `atencion_teselas`, con un tope propio (`tope_emp` bytes) para el temporal del empaque compartido: si el plan pasa
/// de `min(tope_emp, MAX_EMPAQUE)` cada tesela empaqueta lo suyo, como antes. `tope_emp = 0` apaga el empaque.
#[allow(clippy::too_many_arguments)]
pub fn atencion_teselas_tope(
    g: GeomAtencion,
    lote: &[(usize, usize, usize, usize)],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    filas: usize,
    hilos: usize,
    epi: Option<Epilogo>,
    corte: Option<&Corte<'_>>,
    tope_emp: usize,
) -> Result<(), ErrorRutinas> {
    atencion_impl(g, lote, q, k, v, out, filas, hilos, epi, corte, tope_emp, false)
}

/// la atención por teselas con los dos GEMM en bf16 (`vdpbf16ps`, acumulación f32). K y V se empaquetan
/// en bf16 una vez por cabeza; Q de la tesela y `P` (el Softmax la escribe ya en bf16) se convierten por tesela. NO es
/// idéntica a la ruta f32: redondea Q, K, V y P a bf16. `Err(Forma)` antes de escribir si no hay AVX-512 BF16, si el plan
/// de empaque no cabe en `min(tope_emp, MAX_EMPAQUE)` o si el caso no lo cubre: el llamador sigue por la ruta f32.
#[allow(clippy::too_many_arguments)]
pub fn atencion_teselas_tope_bf16(
    g: GeomAtencion,
    lote: &[(usize, usize, usize, usize)],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    filas: usize,
    hilos: usize,
    epi: Option<Epilogo>,
    corte: Option<&Corte<'_>>,
    tope_emp: usize,
) -> Result<(), ErrorRutinas> {
    if !crate::atencion_bf16_disponible() {
        return Err(ErrorRutinas::Forma("atencion_teselas: sin AVX-512 BF16".into()));
    }
    atencion_impl(g, lote, q, k, v, out, filas, hilos, epi, corte, tope_emp, true)
}

#[allow(clippy::too_many_arguments)]
fn atencion_impl(
    g: GeomAtencion,
    lote: &[(usize, usize, usize, usize)],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    filas: usize,
    hilos: usize,
    epi: Option<Epilogo>,
    corte: Option<&Corte<'_>>,
    tope_emp: usize,
    bf16: bool,
) -> Result<(), ErrorRutinas> {
    let no_cubre = |que: &str| ErrorRutinas::Forma(format!("atencion_teselas: {que}"));
    let GeomAtencion { m, n, dh, dv, ldq, ldk, ldv, ldo } = g;
    if m == 0 || lote.is_empty() {
        return Ok(());
    }
    if n < 2 || dv < 2 || dh == 0 || ldo < dv || filas == 0 || lote.len() > MAX_LOTE {
        return Err(no_cubre("forma"));
    }
    if isa() == Isa::Escalar {
        return Err(no_cubre("ISA escalar"));
    }
    let largo = |ld: usize, filas_t: usize, ancho: usize, o: usize| fin(o, filas_t - 1, ld, ancho);
    for &(oq, ok, ov, oo) in lote {
        for (que, e, r) in [
            ("Q", largo(ldq, m, dh, oq), q.len()),
            ("K", largo(ldk, n, dh, ok), k.len()),
            ("V", largo(ldv, n, dv, ov), v.len()),
            ("salida", largo(ldo, m, dv, oo), out.len()),
        ] {
            if r < e {
                return Err(ErrorRutinas::Longitud { que, esperada: e, recibida: r });
            }
        }
    }
    let mut oos: Vec<usize> = memoria::con_capacidad(lote.len()).map_err(ErrorRutinas::SinMemoria)?;
    oos.extend(lote.iter().map(|l| l.3));
    if !regiones_disjuntas(m, dv, ldo, &oos) {
        return Err(no_cubre("la salida del lote se solapa"));
    }
    let ntes = m.div_ceil(filas);
    let total = ntes.checked_mul(lote.len()).ok_or_else(|| no_cubre("tareas"))?;
    let h = hilos.clamp(1, total);
    let sig = AtomicUsize::new(0);
    let parar = AtomicBool::new(false);
    let fallo: std::sync::Mutex<Option<ErrorRutinas>> = std::sync::Mutex::new(None);
    let pso = PtrSal(out.as_mut_ptr());
    let pso = &pso;
    let guardar = |e: ErrorRutinas| {
        if let Ok(mut f) = fallo.lock() {
            f.get_or_insert(e);
        }
        parar.store(true, Relaxed);
    };
    // K y V (los distintos del lote) se empaquetan UNA vez, en paralelo, y las teselas los comparten; antes cada
    // tesela rehacía el empaquetado de K (gather escalar, ~30 % de la tesela) y de V. Solo si hay más de una tesela por
    // cabeza (con una sola nadie comparte nada) y el temporal cabe en el tope.
    let mut kp: Vec<OnceLock<BEmpaquetada>> = Vec::new();
    let mut vp: Vec<OnceLock<BEmpaquetada>> = Vec::new();
    let (mut kde, mut vde): (&[usize], &[usize]) = (&[], &[]);
    let plan = plan_empaque(g, lote, filas, bf16).map_err(ErrorRutinas::SinMemoria)?;
    let mut bytes_temporal = 0;
    if bf16 && !plan.as_ref().is_some_and(|p| p.2 <= tope_emp.min(MAX_EMPAQUE)) {
        return Err(no_cubre("el empaque bf16 no cabe"));
    }
    if let Some((uk, uv, bytes)) = plan.as_ref().filter(|p| p.2 <= tope_emp.min(MAX_EMPAQUE)) {
        bytes_temporal = *bytes;
        let (nk, nv) = (uk.desp.len(), uv.desp.len());
        kp = memoria::con_capacidad(nk).map_err(ErrorRutinas::SinMemoria)?;
        vp = memoria::con_capacidad(nv).map_err(ErrorRutinas::SinMemoria)?;
        kp.extend((0..nk).map(|_| OnceLock::new()));
        vp.extend((0..nv).map(|_| OnceLock::new()));
        let sigp = AtomicUsize::new(0);
        let empacar = || loop {
            if parar.load(Relaxed) {
                return;
            }
            if corte.is_some_and(|c| c.vencido()) {
                return guardar(ErrorRutinas::Cortado);
            }
            let i = sigp.fetch_add(1, Relaxed);
            if i >= nk + nv {
                return;
            }
            let r = match (i < nk, bf16) {
                (true, false) => empaquetar_vista(dh, n, k, uk.desp[i], ldk, true).map(|bp| drop(kp[i].set(bp))),
                (false, false) => empaquetar_vista(n, dv, v, uv.desp[i - nk], ldv, false).map(|bp| drop(vp[i - nk].set(bp))),
                (true, true) => crate::empaquetar_vista_bf16(dh, n, k, uk.desp[i], ldk, true).map(|bp| drop(kp[i].set(bp))),
                (false, true) => crate::empaquetar_vista_bf16(n, dv, v, uv.desp[i - nk], ldv, false).map(|bp| drop(vp[i - nk].set(bp))),
            };
            if let Err(e) = r {
                return guardar(e);
            }
        };
        crate::pool::en_paralelo(h.min(nk + nv), &empacar);
        if parar.load(Relaxed) {
            if bytes_temporal > RETENER_MAX {
                soltar_grande(&mut kp, &mut vp);
            }
            return match fallo.into_inner() {
                Ok(Some(e)) => Err(e),
                _ => Err(no_cubre("empaquetado")),
            };
        }
        (kde, vde) = (&uk.de, &uv.de);
    }
    let (kp_r, vp_r) = (&kp, &vp);
    let obra = || {
        let t = filas.min(m);
        // Ruta f32: S y P en f32. Ruta bf16: S en f32, Q y P en bf16 (P con paso par; el relleno queda en cero).
        let (kq, ldp) = (crate::ancho_a_bf16(dh), crate::ancho_a_bf16(n));
        let (nb, nq, np) = if bf16 { (0, t.saturating_mul(kq), t.saturating_mul(ldp)) } else { (t * n, 0, 0) };
        let (Ok(mut a), Ok(mut b), Ok(mut o), Ok(mut q16), Ok(mut p16)) =
            (memoria::ceros::<f32>(t * n), memoria::ceros::<f32>(nb), memoria::ceros::<f32>(t * dv), memoria::ceros::<u16>(nq), memoria::ceros::<u16>(np))
        else {
            return guardar(ErrorRutinas::SinMemoria(memoria::SinMemoria { bytes: 2 * t * n * 4 }));
        };
        loop {
            if parar.load(Relaxed) {
                return;
            }
            if corte.is_some_and(|c| c.vencido()) {
                return guardar(ErrorRutinas::Cortado);
            }
            let i = sig.fetch_add(1, Relaxed);
            if i >= total {
                return;
            }
            let (e, te) = (i / ntes, i % ntes);
            let (oq, ok, ov, oo) = lote[e];
            let r0 = te * filas;
            let mm = filas.min(m - r0);
            let r = if bf16 {
                match (kde.get(e).and_then(|&j| kp_r[j].get()), vde.get(e).and_then(|&j| vp_r[j].get())) {
                    (Some(bk), Some(bv)) => crate::convertir_filas_bf16(q, oq + r0 * ldq, ldq, mm, dh, &mut q16, kq)
                        .and_then(|_| crate::gemm_a_bf16(mm, &q16, kq, bk, &mut a[..mm * n], n))
                        .and_then(|_| crate::softmax_filas_a_bf16(mm, n, &mut a[..mm * n], &mut p16, ldp, epi))
                        .and_then(|_| crate::gemm_a_bf16(mm, &p16, ldp, bv, &mut o[..mm * dv], dv)),
                    _ => Err(ErrorRutinas::Forma("atencion_teselas: falta el empaque bf16".into())),
                }
            } else {
                match (kde.get(e).and_then(|&j| kp_r[j].get()), vde.get(e).and_then(|&j| vp_r[j].get())) {
                (Some(bk), Some(bv)) => sgemm_vista_emp(mm, &[(oq + r0 * ldq, 0)], q, ldq, bk, &mut a[..mm * n], n, 1, epi).and_then(|_| {
                    crate::vect::softmax_filas_f32_h(&a[..mm * n], &mut b[..mm * n], n, 1, usize::MAX);
                    sgemm_vista_emp(mm, &[(0, 0)], &b[..mm * n], n, bv, &mut o[..mm * dv], dv, 1, None)
                }),
                _ => sgemm_lote_vista(mm, n, dh, &[(oq + r0 * ldq, ok, 0)], q, ldq, k, ldk, true, &mut a[..mm * n], n, 1, epi).and_then(|_| {
                    crate::vect::softmax_filas_f32_h(&a[..mm * n], &mut b[..mm * n], n, 1, usize::MAX);
                    sgemm_lote_vista(mm, dv, n, &[(0, ov, 0)], &b[..mm * n], n, v, ldv, false, &mut o[..mm * dv], dv, 1, None)
                }),
                }
            };
            if let Err(e) = r {
                return guardar(e);
            }
            for f in 0..mm {
                // SEGURIDAD: la fila r0+f < m de la región del elemento `e` está dentro de `out` (comprobado arriba:
                // oo + (m-1)·ldo + dv <= out.len()) y solo esta tarea la escribe (regiones disjuntas, tesela única).
                unsafe { std::ptr::copy_nonoverlapping(o.as_ptr().add(f * dv), pso.0.add(oo + (r0 + f) * ldo), dv) };
            }
        }
    };
    crate::pool::en_paralelo(h, &obra);
    if bytes_temporal > RETENER_MAX {
        // Retener lo mínimo: un temporal grande no se recicla en la reserva, vuelve al sistema.
        soltar_grande(&mut kp, &mut vp);
    }
    match fallo.into_inner() {
        Ok(Some(e)) => Err(e),
        _ => Ok(()),
    }
}

/// Un temporal grande no se recicla en la reserva: vuelve al sistema (también al salir por un corte a mitad del empaque).
fn soltar_grande(kp: &mut [OnceLock<BEmpaquetada>], vp: &mut [OnceLock<BEmpaquetada>]) {
    for c in kp.iter_mut().chain(vp.iter_mut()) {
        if let Some(b) = c.take() {
            b.sin_retener();
        }
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use crate::{Isa, con_isa, isas_disponibles};

    fn datos(n: usize, sem: u32, esc: f32) -> Vec<f32> {
        let mut x = sem;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                (((x >> 8) as f32 / 16777216.0) - 0.5) * esc
            })
            .collect()
    }

    /// La ruta de tres etapas (S entera), tal como la corre el ejecutor.
    fn tres_etapas(g: GeomAtencion, h: usize, q: &[f32], k: &[f32], v: &[f32], hilos: usize, esc: f32) -> Vec<f32> {
        let GeomAtencion { m, n, dh, dv, ldq, ldk, ldv, ldo } = g;
        let mut s = vec![0f32; h * m * n];
        let mut p = vec![0f32; h * m * n];
        let mut o = vec![f32::NAN; m * ldo];
        let epi = move |_f: usize, _c: usize, d: &mut [f32]| d.iter_mut().for_each(|x| *x *= esc);
        let l1: Vec<_> = (0..h).map(|i| (i * dh, i * dh, i * m * n)).collect();
        sgemm_lote_vista(m, n, dh, &l1, q, ldq, k, ldk, true, &mut s, n, hilos, Some(&epi)).unwrap();
        crate::vect::softmax_filas_f32_h(&s, &mut p, n, hilos, 1 << 14);
        let l2: Vec<_> = (0..h).map(|i| (i * m * n, i * dv, i * dv)).collect();
        sgemm_lote_vista(m, dv, n, &l2, &p, n, v, ldv, false, &mut o, ldo, hilos, None).unwrap();
        o
    }

    fn caso(m: usize, n: usize, dh: usize, dv: usize, h: usize, filas: usize, hilos: usize) {
        let g = GeomAtencion { m, n, dh, dv, ldq: h * dh, ldk: h * dh, ldv: h * dv, ldo: h * dv };
        let q = datos(m * h * dh, 1, 6.0);
        let k = datos(n * h * dh, 2, 6.0);
        let v = datos(n * h * dv, 3, 1.0);
        let esc = 0.125f32;
        let esperado = tres_etapas(g, h, &q, &k, &v, 1, esc);
        let mut sal = vec![f32::NAN; m * h * dv];
        let epi = move |_f: usize, _c: usize, d: &mut [f32]| d.iter_mut().for_each(|x| *x *= esc);
        let lote: Vec<_> = (0..h).map(|i| (i * dh, i * dh, i * dv, i * dv)).collect();
        atencion_teselas(g, &lote, &q, &k, &v, &mut sal, filas, hilos, Some(&epi), None).unwrap();
        for (i, (a, b)) in esperado.iter().zip(&sal).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "m={m} n={n} dh={dh} dv={dv} h={h} filas={filas} hilos={hilos}: elemento {i}");
        }
    }

    #[test]
    fn identica_a_las_tres_etapas_en_formas_de_borde() {
        let formas: &[(usize, usize, usize, usize, usize, usize)] = &[
            // m, n, dh, dv, cabezas, filas de tesela
            (1, 2, 1, 2, 1, 1),
            (1, 97, 64, 64, 1, 32),
            (5, 7, 3, 5, 2, 1),
            (33, 33, 7, 5, 2, 8),
            (100, 97, 64, 64, 3, 16),
            (130, 131, 64, 64, 6, 64),
            (64, 1500, 64, 64, 2, 32),
            (97, 129, 16, 17, 1, 40),
        ];
        for isa in isas_disponibles().into_iter().filter(|i| *i != Isa::Escalar) {
            for &(m, n, dh, dv, h, f) in formas {
                con_isa(isa, || caso(m, n, dh, dv, h, f, 1));
            }
        }
        // varios hilos (los ayudantes usan la ISA global, que también está disponible)
        for &(m, n, dh, dv, h, f) in formas {
            caso(m, n, dh, dv, h, f, 4);
        }
    }

    /// Referencia f64 de la atención con Q, K, V y P redondeados a bf16 (lo que la ruta bf16 promete): el error que queda es
    /// solo el orden de suma y el `exp` aproximado.
    fn ref_bf16(g: GeomAtencion, h: usize, q: &[f32], k: &[f32], v: &[f32], esc: f32) -> Vec<f64> {
        let GeomAtencion { m, n, dh, dv, ldq, ldk, ldv, ldo } = g;
        let r = |x: f32| crate::de_bf16(crate::a_bf16(x)) as f64;
        let mut o = vec![0f64; m * ldo];
        for c in 0..h {
            for i in 0..m {
                let s: Vec<f64> = (0..n).map(|j| (0..dh).map(|t| r(q[i * ldq + c * dh + t]) * r(k[j * ldk + c * dh + t])).sum::<f64>() * esc as f64).collect();
                let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
                let z: f64 = e.iter().sum();
                let p: Vec<f64> = e.iter().map(|x| r((x / z) as f32)).collect();
                for d in 0..dv {
                    o[i * ldo + c * dv + d] = (0..n).map(|j| p[j] * r(v[j * ldv + c * dv + d])).sum();
                }
            }
        }
        o
    }

    fn caso_bf16(m: usize, n: usize, dh: usize, dv: usize, h: usize, filas: usize, hilos: usize) {
        let g = GeomAtencion { m, n, dh, dv, ldq: h * dh, ldk: h * dh, ldv: h * dv, ldo: h * dv };
        let q = datos(m * h * dh, 1, 6.0);
        let k = datos(n * h * dh, 2, 6.0);
        let v = datos(n * h * dv, 3, 1.0);
        let esc = 0.125f32;
        let esperado = ref_bf16(g, h, &q, &k, &v, esc);
        let mut sal = vec![f32::NAN; m * h * dv];
        let epi = move |_f: usize, _c: usize, d: &mut [f32]| d.iter_mut().for_each(|x| *x *= esc);
        let lote: Vec<_> = (0..h).map(|i| (i * dh, i * dh, i * dv, i * dv)).collect();
        atencion_teselas_tope_bf16(g, &lote, &q, &k, &v, &mut sal, filas, hilos, Some(&epi), None, MAX_EMPAQUE).unwrap();
        for (i, (a, b)) in esperado.iter().zip(&sal).enumerate() {
            assert!((a - *b as f64).abs() <= 2e-3 + 2e-3 * a.abs(), "m={m} n={n} dh={dh} dv={dv} h={h} filas={filas} hilos={hilos}: elemento {i}: {a} contra {b}");
        }
    }

    #[test]
    fn bf16_coincide_con_la_referencia_bf16_en_formas_de_borde() {
        if !crate::atencion_bf16_disponible() {
            return;
        }
        let formas: &[(usize, usize, usize, usize, usize, usize)] = &[
            // m, n, dh, dv, cabezas, filas de tesela
            (1, 2, 1, 2, 1, 1),
            (1, 97, 64, 64, 1, 32),
            (5, 7, 3, 5, 2, 1),
            (33, 33, 7, 5, 2, 8),
            (100, 97, 64, 64, 3, 16),
            (130, 131, 64, 64, 6, 64),
            (64, 1500, 64, 64, 2, 32),
            (97, 129, 16, 17, 1, 40),
            (40, 31, 33, 40, 2, 16),
            (70, 300, 65, 31, 1, 24),
        ];
        for &(m, n, dh, dv, h, f) in formas {
            caso_bf16(m, n, dh, dv, h, f, 1);
            caso_bf16(m, n, dh, dv, h, f, 4);
        }
    }

    #[test]
    fn bf16_sin_avx512_no_escribe() {
        let g = GeomAtencion { m: 4, n: 4, dh: 4, dv: 4, ldq: 4, ldk: 4, ldv: 4, ldo: 4 };
        let (q, k, v) = (vec![0f32; 16], vec![0f32; 16], vec![0f32; 16]);
        for isa in isas_disponibles().into_iter().filter(|i| *i != Isa::Avx512) {
            let mut o = vec![7f32; 16];
            con_isa(isa, || {
                let e = atencion_teselas_tope_bf16(g, &[(0, 0, 0, 0)], &q, &k, &v, &mut o, 2, 1, None, None, MAX_EMPAQUE);
                assert!(matches!(e, Err(ErrorRutinas::Forma(_))));
            });
            assert!(o.iter().all(|&x| x == 7.0));
        }
        // el plan no cabe en el tope: Forma antes de escribir
        if crate::atencion_bf16_disponible() {
            let mut o = vec![7f32; 16];
            let e = atencion_teselas_tope_bf16(g, &[(0, 0, 0, 0)], &q, &k, &v, &mut o, 2, 1, None, None, 0);
            assert!(matches!(e, Err(ErrorRutinas::Forma(_))));
            assert!(o.iter().all(|&x| x == 7.0));
        }
    }

    #[test]
    fn rechaza_sin_escribir_lo_que_no_cubre() {
        let g = GeomAtencion { m: 4, n: 4, dh: 4, dv: 4, ldq: 4, ldk: 4, ldv: 4, ldo: 4 };
        let (q, k, v) = (vec![0f32; 16], vec![0f32; 16], vec![0f32; 16]);
        let mut o = vec![7f32; 24];
        // salidas solapadas
        let e = atencion_teselas(g, &[(0, 0, 0, 0), (0, 0, 0, 2)], &q, &k, &v, &mut o, 2, 1, None, None);
        assert!(matches!(e, Err(ErrorRutinas::Forma(_))));
        // salida corta
        let e = atencion_teselas(g, &[(0, 0, 0, 9)], &q, &k, &v, &mut o, 2, 1, None, None);
        assert!(matches!(e, Err(ErrorRutinas::Longitud { que: "salida", .. })));
        // n = 1, dv = 1, filas = 0
        for gg in [GeomAtencion { n: 1, ..g }, GeomAtencion { dv: 1, ..g }] {
            assert!(atencion_teselas(gg, &[(0, 0, 0, 0)], &q, &k, &v, &mut o, 2, 1, None, None).is_err());
        }
        assert!(atencion_teselas(g, &[(0, 0, 0, 0)], &q, &k, &v, &mut o, 0, 1, None, None).is_err());
        // desbordes de desplazamiento
        let e = atencion_teselas(g, &[(usize::MAX - 1, 0, 0, 0)], &q, &k, &v, &mut o, 2, 1, None, None);
        assert!(matches!(e, Err(ErrorRutinas::Longitud { .. })));
        assert!(o.iter().all(|&x| x == 7.0), "no escribió");
    }

    #[test]
    fn el_corte_vencido_para_el_trabajo() {
        let (m, n, h) = (64usize, 64usize, 2usize);
        let g = GeomAtencion { m, n, dh: 8, dv: 8, ldq: h * 8, ldk: h * 8, ldv: h * 8, ldo: h * 8 };
        let (q, k, v) = (datos(m * h * 8, 1, 1.0), datos(n * h * 8, 2, 1.0), datos(n * h * 8, 3, 1.0));
        let mut o = vec![0f32; m * h * 8];
        let bandera = AtomicBool::new(true);
        let corte = Corte { bandera: Some(&bandera), plazo: None };
        let lote: Vec<_> = (0..h).map(|i| (i * 8, i * 8, i * 8, i * 8)).collect();
        let e = atencion_teselas(g, &lote, &q, &k, &v, &mut o, 16, 2, None, Some(&corte));
        assert!(matches!(e, Err(ErrorRutinas::Cortado)));
    }

    #[test]
    fn filas_de_tesela_acotadas() {
        assert_eq!(filas_tesela(1500), Some(64));
        assert_eq!(filas_tesela(1370), Some(64));
        assert_eq!(filas_tesela(197), Some(128));
        assert_eq!(filas_tesela(1), None);
        assert_eq!(filas_tesela(100_000), None);
    }
}
