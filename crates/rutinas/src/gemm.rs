//! SGEMM f32 de propósito general (`C = A·B`, todo en orden de filas) con microkernels AVX-512 (8x32) y AVX2 (6x16),
//! en lotes y con hilos. Es la base del MatMul/Gemm de la ruta rápida del ejecutor.
//!
//! Con pocas filas (`m <= MR`) el kernel lee `B` directamente (producto matriz-vector con ancho de banda como límite);
//! con más filas empaqueta cada panel de `B` (`k x NR`) una vez por trabajo y lo reutiliza en todas las filas. La
//! acumulación es f32 con FMA en orden creciente de `k`: el resultado de cada elemento no depende de los hilos.
#![allow(unsafe_op_in_unsafe_fn, clippy::too_many_arguments)]
use crate::{ErrorRutinas, Isa, isa};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Desplazamientos (en elementos) de A, B y C de un elemento del lote.
pub type Offsets = (usize, usize, usize);

/// Epílogo por fila de un tramo recién calculado de C: `(fila global, columna inicial, tramo de la fila)`. Se llama desde
/// el hilo que calculó el tramo, con los datos aún en caché. «Fila global» = índice de lote * m + fila.
pub type Epilogo<'a> = &'a (dyn Fn(usize, usize, &mut [f32]) + Sync);

struct PtrC(*mut f32);
// SAFETY: los trabajos escriben regiones de C disjuntas (ver `sgemm_lote`).
unsafe impl Send for PtrC {}
unsafe impl Sync for PtrC {}

/// `B` (`k x n`) ya empaquetada en paneles de `nr` columnas (`k x nr` contiguos cada uno, con ceros de relleno): para
/// pesos que se usan muchas veces. Solo vale con la ISA con que se empaquetó (`nr` distinto en AVX-512 y AVX2).
pub struct BEmpaquetada {
    pub(crate) k: usize,
    pub(crate) n: usize,
    pub(crate) nr: usize,
    pub(crate) datos: crate::Buf64,
    /// Paneles guardados como binary16 (la mitad de bytes; se expanden a f32 al cargar). Solo AVX-512.
    pub(crate) mitad: bool,
    /// Paneles en bf16 por pares de K (`gemm_bf16.rs`): el producto es `vdpbf16ps` con acumulación f32. Solo AVX-512 con BF16.
    pub(crate) bf: bool,
}

impl BEmpaquetada {
    /// Suelta los paneles al sistema sin pasar por la reserva de búferes (temporales grandes).
    pub(crate) fn sin_retener(self) {
        self.datos.sin_retener();
    }
    pub fn k(&self) -> usize {
        self.k
    }
    pub fn n(&self) -> usize {
        self.n
    }
}

/// Cota de los bytes que el GEMM de B por filas reserva de trabajo en una llamada: un panel `k x nr` por hilo que haga
/// falta (crece con `k`). 0 si no hay panel (ISA escalar, `n <= 1`). El ejecutor lo cuenta en el
/// presupuesto antes de llamar.
pub fn bytes_panel_gemm(m: usize, n: usize, k: usize, lote: usize, hilos: usize) -> usize {
    bytes_panel_gemm_b(m, n, k, lote, hilos, true)
}

/// Como `bytes_panel_gemm` sabiendo si B va traspuesta: con B por filas, `n` múltiplo del ancho del panel y `m <= mr`,
/// ninguna tarea empaqueta (el kernel lee B en su sitio) y no se reserva panel.
pub fn bytes_panel_gemm_b(m: usize, n: usize, k: usize, lote: usize, hilos: usize, trans_b: bool) -> usize {
    let modo = isa();
    if modo == Isa::Escalar || n <= 1 || m == 0 || k == 0 || lote == 0 {
        return 0;
    }
    let (nr, mr) = (ancho_panel(modo), if modo == Isa::Avx512 { 8 } else { 6 });
    if !trans_b && n % nr == 0 && m <= mr {
        return 0;
    }
    let tareas = lote.saturating_mul(n.div_ceil(nr)).saturating_mul(m.div_ceil(mr));
    let h = if 2.0 * (lote as f64) * (m as f64) * (n as f64) * (k as f64) < 3.0e6 { 1 } else { hilos.max(1) };
    h.min(tareas).saturating_mul(k).saturating_mul(nr).saturating_mul(4)
}

fn ancho_panel(modo: Isa) -> usize {
    if modo == Isa::Avx512 { 32 } else { 16 }
}

/// Empaqueta `b` (`k x n`, orden de filas). `None` si la ISA activa es la escalar (no hay kernels que la usen).
pub fn empaquetar_b(k: usize, n: usize, b: &[f32]) -> Option<BEmpaquetada> {
    let modo = isa();
    let nr = ancho_panel(modo);
    let paneles = n.div_ceil(nr);
    let tam = crate::prod(&[paneles, k, nr]);
    if modo == Isa::Escalar || b.len() < crate::prod(&[k, n]) || k == 0 || n == 0 || tam == usize::MAX || crate::empaquetado::tomar(tam).is_err() {
        return None;
    }
    let mut datos = crate::Buf64::probar_ceros(tam).ok()?;
    let d = datos.como_mut();
    for p in 0..paneles {
        let cols = nr.min(n - p * nr);
        for kk in 0..k {
            d[(p * k + kk) * nr..][..cols].copy_from_slice(&b[kk * n + p * nr..][..cols]);
        }
    }
    Some(BEmpaquetada { k, n, nr, datos, mitad: false, bf: false })
}

impl BEmpaquetada {
    pub fn es_f16(&self) -> bool {
        self.mitad
    }
}

/// Como `empaquetar_b`, pero los pesos se guardan redondeados a binary16 (la mitad de bytes por leer: el MatMul de
/// vector x matriz grande es de ancho de banda). Pierde precisión en los pesos (error relativo <= 2^-11): es opt-in del
/// llamador. Solo con AVX-512 (si no, `None`).
pub fn empaquetar_b_f16(k: usize, n: usize, b: &[f32]) -> Option<BEmpaquetada> {
    #[cfg(target_arch = "x86_64")]
    {
        let nr = 32;
        let paneles = n.div_ceil(nr);
        let tam = crate::prod(&[paneles, k, nr]);
        if isa() != Isa::Avx512 || b.len() < crate::prod(&[k, n]) || k == 0 || n == 0 || tam == usize::MAX || crate::empaquetado::tomar(tam / 2).is_err() {
            return None;
        }
        let mut datos = crate::Buf64::probar_ceros(tam.div_ceil(2)).ok()?;
        let d = datos.como_mut_u16();
        // SAFETY: AVX-512F confirmado por `isa()`; `d` tiene paneles*k*nr elementos u16 y `b` k*n.
        unsafe { empaquetar_f16_512(k, n, nr, b, d) };
        return Some(BEmpaquetada { k, n, nr, datos, mitad: true, bf: false });
    }
    #[allow(unreachable_code)]
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn empaquetar_f16_512(k: usize, n: usize, nr: usize, b: &[f32], d: &mut [u16]) {
    let paneles = n.div_ceil(nr);
    for p in 0..paneles {
        let cols = nr.min(n - p * nr);
        for kk in 0..k {
            let mut tmp = [0.0f32; 32];
            tmp[..cols].copy_from_slice(&b[kk * n + p * nr..][..cols]);
            let dst = d.as_mut_ptr().add((p * k + kk) * nr) as *mut __m256i;
            for h in 0..2 {
                let v = _mm512_loadu_ps(tmp.as_ptr().add(h * 16));
                _mm256_storeu_si256(dst.add(h), _mm512_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(v));
            }
        }
    }
}

/// Empaqueta una vista de `B` (`k x n`, como `B[ob + kk·ldb + j]` o, con `trans_b`, `B[ob + j·ldb + kk]`) en paneles del ancho de
/// la ISA activa, sin tocar el tope de compilación: es un temporal de una llamada (atención por teselas), acotado por el
/// llamador. Los paneles son los mismos que arma `trabajo` en cada llamada, así que `sgemm_vista_emp` da los mismos bits que
/// `sgemm_lote_vista`. `Forma` si la ISA es escalar o la vista no cabe en `b`; `SinMemoria` si no cupo.
pub fn empaquetar_vista(k: usize, n: usize, b: &[f32], ob: usize, ldb: usize, trans_b: bool) -> Result<BEmpaquetada, ErrorRutinas> {
    let modo = isa();
    if modo == Isa::Escalar || k == 0 || n == 0 {
        return Err(ErrorRutinas::Forma("empaquetar_vista: ISA escalar o vacío".into()));
    }
    let largo = if trans_b { fin(ob, n - 1, ldb).saturating_add(k) } else { fin(ob, k - 1, ldb).saturating_add(n) };
    comprobar("B", largo, b.len())?;
    let nr = ancho_panel(modo);
    let paneles = n.div_ceil(nr);
    let tam = crate::prod(&[paneles, k, nr]);
    if tam == usize::MAX {
        return Err(ErrorRutinas::Forma("empaquetar_vista: tamaño".into()));
    }
    let mut datos = crate::Buf64::probar_ceros(tam).map_err(ErrorRutinas::SinMemoria)?;
    let d = datos.como_mut();
    for p in 0..paneles {
        let cols = nr.min(n - p * nr);
        let panel = &mut d[p * k * nr..][..k * nr];
        if trans_b {
            for j in 0..cols {
                let col = &b[ob + (p * nr + j) * ldb..][..k];
                for (kk, &x) in col.iter().enumerate() {
                    panel[kk * nr + j] = x;
                }
            }
        } else {
            for kk in 0..k {
                panel[kk * nr..][..cols].copy_from_slice(&b[ob + kk * ldb + p * nr..][..cols]);
            }
        }
    }
    Ok(BEmpaquetada { k, n, nr, datos, mitad: false, bf: false })
}

/// Como `sgemm_lote_vista` con `B` ya empaquetada (la misma para todo el lote): `lote` trae (desplazamiento de A, de C);
/// A y C con paso de fila propio. Mismo orden de suma y mismos bits que `sgemm_lote_vista` con la misma `B`.
/// El epílogo recibe `(índice del lote · m + fila, columna, tramo)`. `Err` si `bp` no es de la ISA activa o no cabe algo.
pub fn sgemm_vista_emp(m: usize, lote: &[(usize, usize)], a: &[f32], lda: usize, bp: &BEmpaquetada, c: &mut [f32], ldc: usize, hilos: usize, epi: Option<Epilogo>) -> Result<(), ErrorRutinas> {
    let (n, k) = (bp.n, bp.k);
    if m == 0 || lote.is_empty() {
        return Ok(());
    }
    if bp.bf || bp.mitad || n == 1 || ldc < n {
        return Err(ErrorRutinas::Forma("sgemm_vista_emp: B no es f32, n = 1 o ldc < n".into()));
    }
    for &(oa, oc) in lote {
        comprobar("A", fin(oa, m - 1, lda).saturating_add(k), a.len())?;
        comprobar("C", fin(oc, m - 1, ldc).saturating_add(n), c.len())?;
    }
    c_disjuntas_ld(m, n, ldc, lote.iter().map(|l| l.1))?;
    let modo = isa();
    #[cfg(target_arch = "x86_64")]
    {
        if modo != Isa::Escalar && ancho_panel(modo) == bp.nr {
            let l3: Vec<Offsets> = lote.iter().map(|&(oa, oc)| (oa, 0, oc)).collect();
            let pc = PtrC(c.as_mut_ptr());
            return ejecutar_lote_ld(modo, m, n, k, &l3, a, lda, Fuente::Emp(bp), n, false, Dest { ptrs: std::slice::from_ref(&pc), ancho_parte: n, ldc }, hilos, epi, false);
        }
    }
    let _ = modo;
    Err(ErrorRutinas::Longitud { que: "ISA de empaquetado", esperada: bp.nr, recibida: ancho_panel(modo) })
}

/// Como `sgemm_lote` con `B` empaquetada (la misma para todo el lote): `lote` trae (desplazamiento de A, de C).
pub fn sgemm_lote_emp(m: usize, lote: &[(usize, usize)], a: &[f32], bp: &BEmpaquetada, c: &mut [f32], hilos: usize) -> Result<(), ErrorRutinas> {
    sgemm_lote_emp_epi(m, lote, a, bp, c, hilos, None)
}

/// Como `sgemm_lote_emp`, con un epílogo opcional que se aplica a cada tramo de C al calcularlo.
pub fn sgemm_lote_emp_epi(m: usize, lote: &[(usize, usize)], a: &[f32], bp: &BEmpaquetada, c: &mut [f32], hilos: usize, epi: Option<Epilogo>) -> Result<(), ErrorRutinas> {
    let (n, k) = (bp.n, bp.k);
    for &(oa, oc) in lote {
        comprobar("A", fin(oa, m, k), a.len())?;
        comprobar("C", fin(oc, m, n), c.len())?;
    }
    c_disjuntas(m.saturating_mul(n), lote.iter().map(|l| l.1))?;
    if m == 0 || lote.is_empty() {
        return Ok(());
    }
    let modo = isa();
    #[cfg(target_arch = "x86_64")]
    {
        if bp.bf {
            if modo == Isa::Avx512 && crate::hay_bf16() {
                crate::gemm_bf16::lote(m, lote, a, bp, c, hilos, epi)?;
                return Ok(());
            }
            return Err(ErrorRutinas::Longitud { que: "ISA de empaquetado bf16", esperada: 32, recibida: ancho_panel(modo) });
        }
        if modo != Isa::Escalar && ancho_panel(modo) == bp.nr {
            let l3: Vec<Offsets> = lote.iter().map(|&(oa, oc)| (oa, 0, oc)).collect();
            return ejecutar_lote(modo, m, n, k, &l3, a, Fuente::Emp(bp), c, hilos, epi);
        }
    }
    Err(ErrorRutinas::Longitud { que: "ISA de empaquetado", esperada: bp.nr, recibida: ancho_panel(modo) })
}

/// Referencia escalar (mismo orden de suma que los kernels, sin FMA).
pub fn sgemm_ref(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f32;
            for kk in 0..k {
                s += a[i * k + kk] * b[kk * n + j];
            }
            c[i * n + j] = s;
        }
    }
}

fn comprobar(que: &'static str, esperada: usize, recibida: usize) -> Result<(), ErrorRutinas> {
    if recibida < esperada { Err(ErrorRutinas::Longitud { que, esperada, recibida }) } else { Ok(()) }
}

/// `desp + filas·cols`, o `usize::MAX` si desborda (nunca cabe en un slice de f32): en release la aritmética envuelve y
/// un chequeo con el valor envuelto aceptaba geometrías absurdas con slices vacíos .
fn fin(desp: usize, filas: usize, cols: usize) -> usize {
    filas.checked_mul(cols).and_then(|t| desp.checked_add(t)).unwrap_or(usize::MAX)
}

/// Las regiones `C[oc..oc + tam]` del lote no pueden solaparse: los trabajos escriben C por punteros crudos desde
/// varios hilos y el epílogo recibe `&mut` de cada tramo. Llamar después de comprobar `oc + tam <= c.len()`.
fn c_disjuntas(tam: usize, ocs: impl Iterator<Item = usize> + Clone) -> Result<(), ErrorRutinas> {
    if tam == 0 {
        return Ok(());
    }
    let solapa = || ErrorRutinas::Forma("el lote escribe regiones de C que se solapan".into());
    let mut prev: Option<usize> = None;
    let mut crecientes = true;
    for oc in ocs.clone() {
        if prev.is_some_and(|p| oc < p + tam) {
            crecientes = false;
            break;
        }
        prev = Some(oc);
    }
    if crecientes {
        return Ok(());
    }
    let mut v: Vec<usize> = ocs.collect();
    v.sort_unstable();
    if v.windows(2).any(|w| w[1] < w[0] + tam) { Err(solapa()) } else { Ok(()) }
}

/// `C[lote.2 ..] = A[lote.0 ..] (m x k) · B[lote.1 ..] (k x n)` para cada elemento del lote. Sobrescribe C.
/// Los elementos del lote deben escribir regiones de C que no se solapen.
pub fn sgemm_lote(m: usize, n: usize, k: usize, lote: &[Offsets], a: &[f32], b: &[f32], c: &mut [f32], hilos: usize) -> Result<(), ErrorRutinas> {
    sgemm_lote_epi(m, n, k, lote, a, b, c, hilos, None)
}

/// Como `sgemm_lote`, con un epílogo opcional que se aplica a cada tramo de C al calcularlo.
pub fn sgemm_lote_epi(m: usize, n: usize, k: usize, lote: &[Offsets], a: &[f32], b: &[f32], c: &mut [f32], hilos: usize, epi: Option<Epilogo>) -> Result<(), ErrorRutinas> {
    for &(oa, ob, oc) in lote {
        comprobar("A", fin(oa, m, k), a.len())?;
        comprobar("B", fin(ob, k, n), b.len())?;
        comprobar("C", fin(oc, m, n), c.len())?;
    }
    c_disjuntas(m.saturating_mul(n), lote.iter().map(|l| l.2))?;
    if m == 0 || n == 0 || lote.is_empty() {
        return Ok(());
    }
    if k == 0 {
        for &(_, _, oc) in lote {
            c[oc..oc + m * n].fill(0.0);
        }
        if let Some(epi) = epi {
            epilogo_serie(m, n, lote.iter().map(|l| l.2), c, epi);
        }
        return Ok(());
    }
    let modo = isa();
    #[cfg(target_arch = "x86_64")]
    {
        if modo != Isa::Escalar {
            return ejecutar_lote(modo, m, n, k, lote, a, Fuente::Fila(b), c, hilos, epi);
        }
    }
    for &(oa, ob, oc) in lote {
        sgemm_ref(m, n, k, &a[oa..oa + m * k], &b[ob..ob + k * n], &mut c[oc..oc + m * n]);
    }
    if let Some(epi) = epi {
        epilogo_serie(m, n, lote.iter().map(|l| l.2), c, epi);
    }
    Ok(())
}

/// `C[oc + i·ldc + j] = Σ_kk A[oa + i·lda + kk] · B[..]` para cada elemento del lote: operandos con paso de fila
/// propio, para leer vistas de otro tensor (una cabeza de atención dentro de `[B, S, h·dh]`) sin trasponer antes. `B` se
/// lee como `B[ob + kk·ldb + j]` o, con `trans_b`, como `B[ob + j·ldb + kk]` (K de `Q·Kᵀ` sin trasponer). Mismos kernels y
/// mismo orden de suma que `sgemm_lote`: el resultado es idéntico bit a bit al de trasponer primero. Las regiones de C del
/// lote (filas de paso `ldc`) no pueden solaparse. El epílogo recibe `(índice del lote · m + fila, columna, tramo)`.
/// `Err` si el caso no lo cubre (k = 0, n = 1, ISA escalar, `ldc < n`, lote enorme): el llamador cae al camino de siempre.
pub fn sgemm_lote_vista(m: usize, n: usize, k: usize, lote: &[Offsets], a: &[f32], lda: usize, b: &[f32], ldb: usize, trans_b: bool, c: &mut [f32], ldc: usize, hilos: usize, epi: Option<Epilogo>) -> Result<(), ErrorRutinas> {
    let no_cubre = |que: &str| ErrorRutinas::Forma(format!("sgemm_lote_vista: {que}"));
    if m == 0 || n == 0 || lote.is_empty() {
        return Ok(());
    }
    if k == 0 || n == 1 || ldc < n {
        return Err(no_cubre("k = 0, n = 1 o ldc < n"));
    }
    let largo_b = |ob: usize| if trans_b { fin(ob, n - 1, ldb).saturating_add(k) } else { fin(ob, k - 1, ldb).saturating_add(n) };
    for &(oa, ob, oc) in lote {
        comprobar("A", fin(oa, m - 1, lda).saturating_add(k), a.len())?;
        comprobar("B", largo_b(ob), b.len())?;
        comprobar("C", fin(oc, m - 1, ldc).saturating_add(n), c.len())?;
    }
    c_disjuntas_ld(m, n, ldc, lote.iter().map(|l| l.2))?;
    let modo = isa();
    #[cfg(target_arch = "x86_64")]
    {
        if modo != Isa::Escalar {
            let pc = PtrC(c.as_mut_ptr());
            return ejecutar_lote_ld(modo, m, n, k, lote, a, lda, Fuente::Fila(b), ldb, trans_b, Dest { ptrs: std::slice::from_ref(&pc), ancho_parte: n, ldc }, hilos, epi, false);
        }
    }
    let _ = modo;
    Err(no_cubre("ISA escalar"))
}

/// Como `sgemm_lote_emp_epi` con un solo elemento de lote, pero C se reparte en `partes.len()` tensores de igual ancho
/// (`bp.n / partes.len()` columnas cada uno, filas contiguas): las columnas `[i·ancho, (i+1)·ancho)` van a `partes[i]`
/// (q, k y v de una atención con una sola `B` de tres bloques). Mismo cálculo por elemento que con `B` entera.
/// El ancho debe ser múltiplo del ancho de panel (`ancho_panel_actual`). El epílogo recibe la columna GLOBAL.
pub fn sgemm_emp_partes(m: usize, a: &[f32], bp: &BEmpaquetada, partes: &mut [&mut [f32]], hilos: usize, epi: Option<Epilogo>) -> Result<(), ErrorRutinas> {
    let (n, k) = (bp.n, bp.k);
    let np = partes.len();
    if np == 0 || n % np != 0 {
        return Err(ErrorRutinas::Forma("sgemm_emp_partes: el ancho no se reparte en las partes".into()));
    }
    let ancho = n / np;
    comprobar("A", fin(0, m, k), a.len())?;
    for p in partes.iter() {
        comprobar("C", fin(0, m, ancho), p.len())?;
    }
    if m == 0 {
        return Ok(());
    }
    let modo = isa();
    #[cfg(target_arch = "x86_64")]
    {
        if !bp.bf && modo != Isa::Escalar && ancho_panel(modo) == bp.nr && (np == 1 || ancho % bp.nr == 0) {
            let ptrs: Vec<PtrC> = partes.iter_mut().map(|p| PtrC(p.as_mut_ptr())).collect();
            return ejecutar_lote_ld(modo, m, n, k, &[(0, 0, 0)], a, k, Fuente::Emp(bp), n, false, Dest { ptrs: &ptrs, ancho_parte: ancho, ldc: ancho }, hilos, epi, false);
        }
    }
    let _ = modo;
    Err(ErrorRutinas::Longitud { que: "ISA de empaquetado o ancho de parte", esperada: bp.nr, recibida: ancho })
}

/// Ancho de panel (columnas) de los kernels con la ISA activa; una parte de `sgemm_emp_partes` debe ser múltiplo suyo.
pub fn ancho_panel_actual() -> usize {
    ancho_panel(isa())
}

/// Las regiones `{oc + i·ldc + j | i < m, j < n}` del lote no pueden solaparse (`ldc >= n`). Comprobación por pares, exacta:
/// con `d = oc₂ − oc₁`, solapan si `d = di·ldc + dj` con `|di| < m` y `|dj| < n` (como `n <= ldc`, solo hay dos `di`
/// posibles). Con más de `TOPE_LOTE_VISTA` elementos de lote, o si el barrido pasa de `64·L` pasos (mínimo 4096; un lote
/// entrelazado lo haría cuadrático), devuelve `Err` y el llamador cae al camino de siempre: nunca se acepta sin comprobar.
fn c_disjuntas_ld(m: usize, n: usize, ldc: usize, ocs: impl Iterator<Item = usize>) -> Result<(), ErrorRutinas> {
    let solapa = || ErrorRutinas::Forma("el lote escribe regiones de C que se solapan".into());
    let (cota, _) = ocs.size_hint();
    if cota > TOPE_LOTE_VISTA {
        return Err(ErrorRutinas::Forma("sgemm_lote_vista: lote demasiado grande para comprobar C".into()));
    }
    let mut v: Vec<usize> = Vec::new();
    v.try_reserve_exact(cota).map_err(|_| ErrorRutinas::Forma("sgemm_lote_vista: sin memoria para comprobar C".into()))?;
    for oc in ocs {
        if v.len() >= TOPE_LOTE_VISTA {
            return Err(ErrorRutinas::Forma("sgemm_lote_vista: lote demasiado grande para comprobar C".into()));
        }
        v.try_reserve(1).map_err(|_| ErrorRutinas::Forma("sgemm_lote_vista: sin memoria para comprobar C".into()))?;
        v.push(oc);
    }
    v.sort_unstable();
    // ordenadas, una región solo puede pisar a las que empiezan antes de que ella termine (su extensión plana es
    // (m-1)·ldc + n): la comparación par a par era O(L²) con divisiones de 128 bits (650 us seriales con L = 384).
    let alcance = (m as i128 - 1).max(0).saturating_mul(ldc as i128).saturating_add(n as i128);
    let (m, n, ldc) = (m as i128, n as i128, ldc as i128);
    // revisión: el barrido es O(L²) con regiones entrelazadas (L = 65536 tardaba 25 s sin mirar el plazo).
    let tope_pasos = v.len().saturating_mul(64).max(4096);
    let mut pasos = 0usize;
    for i in 0..v.len() {
        for j in i + 1..v.len() {
            let d = v[j] as i128 - v[i] as i128;
            if d >= alcance {
                break;
            }
            pasos += 1;
            if pasos > tope_pasos {
                return Err(ErrorRutinas::Forma("sgemm_lote_vista: lote demasiado entrelazado para comprobar C".into()));
            }
            let q = d.div_euclid(ldc);
            if [q, q + 1].iter().any(|&di| di.abs() < m && (d - di * ldc).abs() < n) {
                return Err(solapa());
            }
        }
    }
    Ok(())
}

/// Elementos de lote que `sgemm_lote_vista` comprueba (más allá cae al camino de siempre).
const TOPE_LOTE_VISTA: usize = 1 << 16;

/// Aplica `epi` a todas las filas de C, en serie (caminos sin epílogo por tramo).
fn epilogo_serie(m: usize, n: usize, ocs: impl Iterator<Item = usize>, c: &mut [f32], epi: Epilogo) {
    for oc in ocs {
        for r in 0..m {
            epi(oc / n.max(1) + r, 0, &mut c[oc + r * n..oc + (r + 1) * n]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
enum Fuente<'a> {
    Fila(&'a [f32]),
    Emp(&'a BEmpaquetada),
}

/// `n == 1` (producto punto de cada fila de A con la columna de B): el kernel de paneles usaria un solo carril de 32 y
/// acumularia todo `k` en una cadena; aqui `k` se reparte entre 4 acumuladores de vector (el error crece como
/// raiz(k/64) y no como raiz(k)), el mismo reparto de las bibliotecas de referencia.
#[cfg(target_arch = "x86_64")]
fn columna_unica(modo: Isa, m: usize, k: usize, lote: &[Offsets], a: &[f32], b: &[f32], c: &mut [f32], hilos: usize) {
    let filas = lote.len() * m;
    let flops = 2.0 * (filas * k) as f64;
    let h = if flops < 3.0e7 { 1 } else { hilos.max(1) };
    let trozo = filas.div_ceil(h * 4).max(1);
    let total = filas.div_ceil(trozo);
    let pc = PtrC(c.as_mut_ptr());
    let sig = AtomicUsize::new(0);
    let obra = || {
        let pc = &pc;
        loop {
            let t = sig.fetch_add(1, Ordering::Relaxed);
            if t >= total {
                break;
            }
            for f in t * trozo..((t + 1) * trozo).min(filas) {
                let (bi, i) = (f / m, f % m);
                let (oa, ob, oc) = lote[bi];
                // SAFETY: ISA confirmada por `isa()`; los rangos de A, B y C se comprobaron en `sgemm_lote`; cada fila
                // de C la escribe un solo trabajo.
                unsafe {
                    let ap = a.as_ptr().add(oa + i * k);
                    let bp = b.as_ptr().add(ob);
                    *pc.0.add(oc + i) = if modo == Isa::Avx512 { dot512(k, ap, bp) } else { dot256(k, ap, bp) };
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
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot512(k: usize, a: *const f32, b: *const f32) -> f32 {
    let mut acc = [_mm512_setzero_ps(); 4];
    let mut i = 0;
    while i + 64 <= k {
        for j in 0..4 {
            acc[j] = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(i + 16 * j)), _mm512_loadu_ps(b.add(i + 16 * j)), acc[j]);
        }
        i += 64;
    }
    let mut j = 0;
    while i + 16 <= k {
        acc[j & 3] = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)), acc[j & 3]);
        i += 16;
        j += 1;
    }
    if i < k {
        let mk = ((1u32 << (k - i)) - 1) as u16;
        acc[j & 3] = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mk, a.add(i)), _mm512_maskz_loadu_ps(mk, b.add(i)), acc[j & 3]);
    }
    let s = _mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3]));
    _mm512_reduce_add_ps(s)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot256(k: usize, a: *const f32, b: *const f32) -> f32 {
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= k {
        for j in 0..4 {
            acc[j] = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i + 8 * j)), _mm256_loadu_ps(b.add(i + 8 * j)), acc[j]);
        }
        i += 32;
    }
    let mut j = 0;
    while i + 8 <= k {
        acc[j & 3] = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc[j & 3]);
        i += 8;
        j += 1;
    }
    let s = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
    let mut v = [0f32; 8];
    _mm256_storeu_ps(v.as_mut_ptr(), s);
    let mut t = (v[0] + v[4]) + (v[1] + v[5]) + ((v[2] + v[6]) + (v[3] + v[7]));
    while i < k {
        t += *a.add(i) * *b.add(i);
        i += 1;
    }
    t
}

#[cfg(target_arch = "x86_64")]
fn ejecutar_lote(modo: Isa, m: usize, n: usize, k: usize, lote: &[Offsets], a: &[f32], b: Fuente, c: &mut [f32], hilos: usize, epi: Option<Epilogo>) -> Result<(), ErrorRutinas> {
    if n == 1 && let Fuente::Fila(bs) = b {
        columna_unica(modo, m, k, lote, a, bs, c, hilos);
        if let Some(epi) = epi {
            epilogo_serie(m, n, lote.iter().map(|l| l.2), c, epi);
        }
        return Ok(());
    }
    let pc = PtrC(c.as_mut_ptr());
    ejecutar_lote_ld(modo, m, n, k, lote, a, k, b, n, false, Dest { ptrs: std::slice::from_ref(&pc), ancho_parte: n, ldc: n }, hilos, epi, true)
}

/// Destino de C: `ptrs.len()` partes de `ancho_parte` columnas cada una (las columnas `[i·ancho, (i+1)·ancho)` van a la
/// parte `i`), filas de paso `ldc`. El llamador garantiza que las regiones que se escriben son disjuntas y caben.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Dest<'a> {
    ptrs: &'a [PtrC],
    ancho_parte: usize,
    ldc: usize,
}

/// GEMM por lotes con pasos de fila explícitos: `A[oa + i·lda + kk]`, `B[ob + kk·ldb + j]` (o `B[ob + j·ldb + kk]` con
/// `trans_b`) y C según `dst`. Con `lda = k`, `ldb = n`, `ldc = n` y una sola parte es el camino de siempre.
/// `fila_oc`: la fila global que ve el epílogo es `oc / n + r` (camino de siempre) o `índice del lote · m + r`.
#[cfg(target_arch = "x86_64")]
fn ejecutar_lote_ld(modo: Isa, m: usize, n: usize, k: usize, lote: &[Offsets], a: &[f32], lda: usize, b: Fuente, ldb: usize, trans_b: bool, dst: Dest, hilos: usize, epi: Option<Epilogo>, fila_oc: bool) -> Result<(), ErrorRutinas> {
    let nr = ancho_panel(modo);
    let mr = if modo == Isa::Avx512 { 8 } else { 6 };
    let paneles = n.div_ceil(nr);
    let flops = 2.0 * (lote.len() * m * n * k) as f64;
    // Con B fija en memoria (vector x matriz grande) manda el ancho de banda: se reparte con menos trabajo mínimo.
    let h = if flops < 3.0e6 && !(matches!(b, Fuente::Emp(_)) && n * k >= (1 << 20)) { 1 } else { hilos.max(1) };
    let base = lote.len() * paneles;
    let trozos_m = if base >= h * 2 { 1 } else { (h * 3).div_ceil(base).min(m.div_ceil(mr)) };
    let mchunk = if trozos_m <= 1 { m } else { m.div_ceil(trozos_m).div_ceil(mr) * mr };
    let n_m = m.div_ceil(mchunk);
    let total = base * n_m;
    let sig = AtomicUsize::new(0);
    // el panel de trabajo crece con k; su reserva es falible y un fallo para a todos los hilos.
    let sin_mem: std::sync::Mutex<Option<crate::memoria::SinMemoria>> = std::sync::Mutex::new(None);
    let parar = std::sync::atomic::AtomicBool::new(false);
    let obra = || {
        let mut empaq: Vec<f32> = Vec::new();
        loop {
            if parar.load(Ordering::Relaxed) {
                break;
            }
            let t = sig.fetch_add(1, Ordering::Relaxed);
            if t >= total {
                break;
            }
            let (bi, resto) = (t / (paneles * n_m), t % (paneles * n_m));
            let (p, mi) = (resto / n_m, resto % n_m);
            let (oa, ob, oc) = lote[bi];
            let (m0, m1) = (mi * mchunk, ((mi + 1) * mchunk).min(m));
            let (j0, cols) = (p * nr, nr.min(n - p * nr));
            let (parte, jl) = (j0 / dst.ancho_parte, j0 % dst.ancho_parte);
            // SAFETY: AVX-512F/AVX2+FMA confirmados por `isa()`; los rangos de A, B y C (con sus pasos) se comprobaron antes
            // de llegar aquí; cada trabajo (lote, panel, tramo de filas) escribe una región de C distinta de las demás
            // (disjuntas por `c_disjuntas`/`c_disjuntas_ld`, y los paneles no cruzan el límite entre partes).
            unsafe {
                let ap = a.as_ptr().add(oa + m0 * lda);
                let cb = dst.ptrs[parte].0.add(oc + jl);
                let cp = cb.add(m0 * dst.ldc);
                match b {
                    Fuente::Fila(bs) => {
                        let bj = if trans_b { bs.as_ptr().add(ob + j0 * ldb) } else { bs.as_ptr().add(ob + j0) };
                        if let Err(e) = trabajo(modo, mr, nr, m1 - m0, cols, k, lda, ldb, trans_b, dst.ldc, ap, bj, cp, &mut empaq) {
                            if let Ok(mut f) = sin_mem.lock() {
                                f.get_or_insert(e);
                            }
                            parar.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                    Fuente::Emp(e) if e.mitad => trabajo_emp_f16(mr, m1 - m0, cols, k, lda, dst.ldc, ap, (e.datos.como_ref().as_ptr() as *const u16).add(p * k * nr), cp),
                    Fuente::Emp(e) => trabajo_emp(modo, mr, nr, m1 - m0, cols, k, lda, dst.ldc, ap, e.datos.como_ref().as_ptr().add(p * k * nr), cp),
                }
                if let Some(epi) = epi {
                    let fila0 = if fila_oc { oc / n } else { bi * m };
                    for r in m0..m1 {
                        epi(fila0 + r, j0, std::slice::from_raw_parts_mut(cb.add(r * dst.ldc), cols));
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
    match sin_mem.into_inner() {
        Ok(Some(e)) => Err(ErrorRutinas::SinMemoria(e)),
        _ => Ok(()),
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn trabajo_emp_f16(mr: usize, mm: usize, cols: usize, k: usize, lda: usize, ldc: usize, a: *const f32, bp: *const u16, c: *mut f32) {
    let mut i = 0;
    while i < mm {
        let r = (mm - i).min(mr);
        k512h(r, k, a.add(i * lda), lda, bp, c.add(i * ldc), ldc, cols);
        i += r;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn k512h(r: usize, k: usize, a: *const f32, lda: usize, b: *const u16, c: *mut f32, ldc: usize, cols: usize) {
    match r {
        1 => k512h_n::<1>(k, a, lda, b, c, ldc, cols),
        2 => k512h_n::<2>(k, a, lda, b, c, ldc, cols),
        3 => k512h_n::<3>(k, a, lda, b, c, ldc, cols),
        4 => k512h_n::<4>(k, a, lda, b, c, ldc, cols),
        5 => k512h_n::<5>(k, a, lda, b, c, ldc, cols),
        6 => k512h_n::<6>(k, a, lda, b, c, ldc, cols),
        7 => k512h_n::<7>(k, a, lda, b, c, ldc, cols),
        _ => k512h_n::<8>(k, a, lda, b, c, ldc, cols),
    }
}

/// Igual que `k512_n` (mismo orden de acumulación) con el panel de B (`nr` = 32) en binary16, expandido al cargar.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn k512h_n<const MR: usize>(k: usize, a: *const f32, lda: usize, b: *const u16, c: *mut f32, ldc: usize, cols: usize) {
    const KC: usize = 128;
    let mut tot = [[_mm512_setzero_ps(); 2]; MR];
    let mut k0 = 0;
    while k0 < k {
        let k1 = (k0 + KC).min(k);
        let mut acc = [[_mm512_setzero_ps(); 2]; MR];
        for kk in k0..k1 {
            let bp = b.add(kk * 32) as *const __m256i;
            let (b0, b1) = (_mm512_cvtph_ps(_mm256_loadu_si256(bp)), _mm512_cvtph_ps(_mm256_loadu_si256(bp.add(1))));
            for r in 0..MR {
                let av = _mm512_set1_ps(*a.add(r * lda + kk));
                acc[r][0] = _mm512_fmadd_ps(av, b0, acc[r][0]);
                acc[r][1] = _mm512_fmadd_ps(av, b1, acc[r][1]);
            }
        }
        for r in 0..MR {
            tot[r][0] = _mm512_add_ps(tot[r][0], acc[r][0]);
            tot[r][1] = _mm512_add_ps(tot[r][1], acc[r][1]);
        }
        k0 = k1;
    }
    for r in 0..MR {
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

#[cfg(target_arch = "x86_64")]
unsafe fn trabajo_emp(modo: Isa, mr: usize, nr: usize, mm: usize, cols: usize, k: usize, lda: usize, ldc: usize, a: *const f32, bp: *const f32, c: *mut f32) {
    let mut i = 0;
    while i < mm {
        let r = (mm - i).min(mr);
        let (ai, ci) = (a.add(i * lda), c.add(i * ldc));
        if modo == Isa::Avx512 {
            k512(r, k, ai, lda, bp, nr, ci, ldc, cols);
        } else {
            k256(r, k, ai, lda, bp, nr, ci, ldc, cols);
        }
        i += r;
    }
}

/// Un panel de `cols <= nr` columnas para `mm` filas. `a` apunta a la primera fila (paso `lda`), `b` a la primera columna
/// del panel (fila de B de paso `ldb`; con `trans_b`, `b` apunta a la primera de `cols` columnas de B guardadas como filas
/// de paso `ldb` con `k` elementos) y `c` a su primer elemento (fila de paso `ldc`).
#[cfg(target_arch = "x86_64")]
unsafe fn trabajo(modo: Isa, mr: usize, nr: usize, mm: usize, cols: usize, k: usize, lda: usize, ldb: usize, trans_b: bool, ldc: usize, a: *const f32, b: *const f32, c: *mut f32, empaq: &mut Vec<f32>) -> Result<(), crate::memoria::SinMemoria> {
    let (bp, ldb): (*const f32, usize) = if !trans_b && cols == nr && mm <= mr {
        (b, ldb)
    } else {
        empaq.clear();
        crate::memoria::redimensionar(empaq, crate::prod(&[k, nr]), 0.0)?;
        if trans_b {
            for j in 0..cols {
                let col = b.add(j * ldb);
                for kk in 0..k {
                    empaq[kk * nr + j] = *col.add(kk);
                }
            }
        } else {
            for kk in 0..k {
                core::ptr::copy_nonoverlapping(b.add(kk * ldb), empaq.as_mut_ptr().add(kk * nr), cols);
            }
        }
        (empaq.as_ptr(), nr)
    };
    let mut i = 0;
    while i < mm {
        let r = (mm - i).min(mr);
        let (ai, ci) = (a.add(i * lda), c.add(i * ldc));
        if modo == Isa::Avx512 {
            k512(r, k, ai, lda, bp, ldb, ci, ldc, cols);
        } else {
            k256(r, k, ai, lda, bp, ldb, ci, ldc, cols);
        }
        i += r;
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn k512(r: usize, k: usize, a: *const f32, lda: usize, b: *const f32, ldb: usize, c: *mut f32, ldc: usize, cols: usize) {
    match r {
        1 => k512_n::<1>(k, a, lda, b, ldb, c, ldc, cols),
        2 => k512_n::<2>(k, a, lda, b, ldb, c, ldc, cols),
        3 => k512_n::<3>(k, a, lda, b, ldb, c, ldc, cols),
        4 => k512_n::<4>(k, a, lda, b, ldb, c, ldc, cols),
        5 => k512_n::<5>(k, a, lda, b, ldb, c, ldc, cols),
        6 => k512_n::<6>(k, a, lda, b, ldb, c, ldc, cols),
        7 => k512_n::<7>(k, a, lda, b, ldb, c, ldc, cols),
        _ => k512_n::<8>(k, a, lda, b, ldb, c, ldc, cols),
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn k512_n<const MR: usize>(k: usize, a: *const f32, lda: usize, b: *const f32, ldb: usize, c: *mut f32, ldc: usize, cols: usize) {
    // Se acumula por tramos de KC pasos y se suman los parciales: el error crece con KC y no con k.
    const KC: usize = 128;
    let mut tot = [[_mm512_setzero_ps(); 2]; MR];
    let mut k0 = 0;
    while k0 < k {
        let k1 = (k0 + KC).min(k);
        let mut acc = [[_mm512_setzero_ps(); 2]; MR];
        for kk in k0..k1 {
            let bp = b.add(kk * ldb);
            let (b0, b1) = (_mm512_loadu_ps(bp), _mm512_loadu_ps(bp.add(16)));
            for r in 0..MR {
                let av = _mm512_set1_ps(*a.add(r * lda + kk));
                acc[r][0] = _mm512_fmadd_ps(av, b0, acc[r][0]);
                acc[r][1] = _mm512_fmadd_ps(av, b1, acc[r][1]);
            }
        }
        for r in 0..MR {
            tot[r][0] = _mm512_add_ps(tot[r][0], acc[r][0]);
            tot[r][1] = _mm512_add_ps(tot[r][1], acc[r][1]);
        }
        k0 = k1;
    }
    let acc = tot;
    for r in 0..MR {
        let cp = c.add(r * ldc);
        if cols >= 32 {
            _mm512_storeu_ps(cp, acc[r][0]);
            _mm512_storeu_ps(cp.add(16), acc[r][1]);
        } else if cols > 16 {
            _mm512_storeu_ps(cp, acc[r][0]);
            _mm512_mask_storeu_ps(cp.add(16), ((1u32 << (cols - 16)) - 1) as u16, acc[r][1]);
        } else {
            _mm512_mask_storeu_ps(cp, ((1u32 << cols) - 1) as u16, acc[r][0]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn k256(r: usize, k: usize, a: *const f32, lda: usize, b: *const f32, ldb: usize, c: *mut f32, ldc: usize, cols: usize) {
    match r {
        1 => k256_n::<1>(k, a, lda, b, ldb, c, ldc, cols),
        2 => k256_n::<2>(k, a, lda, b, ldb, c, ldc, cols),
        3 => k256_n::<3>(k, a, lda, b, ldb, c, ldc, cols),
        4 => k256_n::<4>(k, a, lda, b, ldb, c, ldc, cols),
        5 => k256_n::<5>(k, a, lda, b, ldb, c, ldc, cols),
        _ => k256_n::<6>(k, a, lda, b, ldb, c, ldc, cols),
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn k256_n<const MR: usize>(k: usize, a: *const f32, lda: usize, b: *const f32, ldb: usize, c: *mut f32, ldc: usize, cols: usize) {
    // Se acumula por tramos de KC pasos y se suman los parciales: el error crece con KC y no con k.
    const KC: usize = 128;
    let mut tot = [[_mm256_setzero_ps(); 2]; MR];
    let mut k0 = 0;
    while k0 < k {
        let k1 = (k0 + KC).min(k);
        let mut acc = [[_mm256_setzero_ps(); 2]; MR];
        for kk in k0..k1 {
            let bp = b.add(kk * ldb);
            let (b0, b1) = (_mm256_loadu_ps(bp), _mm256_loadu_ps(bp.add(8)));
            for r in 0..MR {
                let av = _mm256_set1_ps(*a.add(r * lda + kk));
                acc[r][0] = _mm256_fmadd_ps(av, b0, acc[r][0]);
                acc[r][1] = _mm256_fmadd_ps(av, b1, acc[r][1]);
            }
        }
        for r in 0..MR {
            tot[r][0] = _mm256_add_ps(tot[r][0], acc[r][0]);
            tot[r][1] = _mm256_add_ps(tot[r][1], acc[r][1]);
        }
        k0 = k1;
    }
    let acc = tot;
    for r in 0..MR {
        let cp = c.add(r * ldc);
        if cols >= 16 {
            _mm256_storeu_ps(cp, acc[r][0]);
            _mm256_storeu_ps(cp.add(8), acc[r][1]);
        } else {
            let mut tmp = [0.0f32; 16];
            _mm256_storeu_ps(tmp.as_mut_ptr(), acc[r][0]);
            _mm256_storeu_ps(tmp.as_mut_ptr().add(8), acc[r][1]);
            core::ptr::copy_nonoverlapping(tmp.as_ptr(), cp, cols);
        }
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use crate::{con_isa, isas_disponibles};

    fn datos(n: usize, semilla: u32) -> Vec<f32> {
        let mut s = semilla;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / 16777216.0) - 0.5
            })
            .collect()
    }

    #[test]
    fn coincide_con_la_referencia_en_todas_las_isa() {
        for isa in isas_disponibles() {
            for &(m, n, k) in &[(1, 1, 1), (1, 33, 7), (3, 40, 19), (8, 32, 64), (9, 65, 31), (17, 100, 50), (50, 7, 129), (64, 96, 33), (2, 768, 300)] {
                for &hilos in &[1usize, 4] {
                    let (a, b) = (datos(2 * m * k, 1), datos(2 * k * n, 2));
                    let mut c = vec![f32::NAN; 3 * m * n];
                    let mut r = vec![0.0f32; 2 * m * n];
                    let lote = [(0, 0, 0), (m * k, k * n, 2 * m * n)];
                    con_isa(isa, || sgemm_lote(m, n, k, &lote, &a, &b, &mut c, hilos)).unwrap();
                    // con_isa solo vale en este hilo: con hilos > 1 los demás usan la ISA global, que también es correcta.
                    sgemm_ref(m, n, k, &a[..m * k], &b[..k * n], &mut r[..m * n]);
                    sgemm_ref(m, n, k, &a[m * k..], &b[k * n..], &mut r[m * n..]);
                    assert!(c[m * n..2 * m * n].iter().all(|x| x.is_nan()), "escribió fuera de su región");
                    for (i, (x, y)) in c[..m * n].iter().zip(&r[..m * n]).chain(c[2 * m * n..].iter().zip(&r[m * n..])).enumerate() {
                        assert!((x - y).abs() <= 1e-4 * (1.0 + y.abs()), "{isa:?} {m}x{n}x{k} h{hilos} i{i}: {x} vs {y}");
                    }
                }
            }
        }
    }

    /// la vista (pasos de fila propios, B traspuesta, C intercalada entre cabezas) da lo mismo, bit a bit, que
    /// materializar los operandos y llamar a `sgemm_lote`; y no escribe fuera de su región.
    #[test]
    fn vista_coincide_bit_a_bit_con_materializar() {
        for isa in isas_disponibles().into_iter().filter(|i| *i != Isa::Escalar) {
            for &(m, n, k) in &[(1usize, 2usize, 1usize), (3, 33, 7), (9, 65, 31), (17, 100, 50), (50, 7, 129), (64, 96, 33), (198, 64, 64), (7, 64, 198)] {
                for &trans_b in &[false, true] {
                    for &hilos in &[1usize, 4] {
                        let heads = 3usize;
                        let (lda, ldb_extra, ldc) = (heads * k + 5, 3usize, heads * n + 2);
                        let ldb = if trans_b { heads * k + ldb_extra } else { heads * n + ldb_extra };
                        let a = datos(m * lda + k, 11);
                        let b = datos((if trans_b { n } else { k }) * ldb + 8, 12);
                        let lote: Vec<Offsets> = (0..heads).map(|h| (h * k, if trans_b { h * k } else { h * n }, h * n)).collect();
                        let mut c = vec![f32::NAN; m * ldc + 4];
                        con_isa(isa, || sgemm_lote_vista(m, n, k, &lote, &a, lda, &b, ldb, trans_b, &mut c, ldc, hilos, None)).unwrap();
                        // materializar cada cabeza
                        for (h, &(oa, ob, oc)) in lote.iter().enumerate() {
                            let am: Vec<f32> = (0..m).flat_map(|i| a[oa + i * lda..oa + i * lda + k].to_vec()).collect();
                            let bm: Vec<f32> = (0..k).flat_map(|kk| (0..n).map(|j| if trans_b { b[ob + j * ldb + kk] } else { b[ob + kk * ldb + j] }).collect::<Vec<_>>()).collect();
                            let mut r = vec![0.0f32; m * n];
                            con_isa(isa, || sgemm_lote(m, n, k, &[(0, 0, 0)], &am, &bm, &mut r, 1)).unwrap();
                            for i in 0..m {
                                for j in 0..n {
                                    let (x, y) = (c[oc + i * ldc + j], r[i * n + j]);
                                    assert_eq!(x.to_bits(), y.to_bits(), "{isa:?} {m}x{n}x{k} tb{trans_b} h{hilos} cabeza {h} ({i},{j}): {x} vs {y}");
                                }
                            }
                        }
                        // los huecos entre cabezas y el final siguen intactos
                        let escritos: usize = (0..m).map(|_| heads * n).sum();
                        assert_eq!(c.iter().filter(|x| !x.is_nan()).count(), escritos, "{isa:?} {m}x{n}x{k}: escribió fuera de su región");
                    }
                }
            }
        }
    }

    #[test]
    fn vista_epilogo_ve_lote_y_fila() {
        let (m, n, k) = (10usize, 40usize, 6usize);
        let (a, b) = (datos(2 * m * k, 3), datos(k * n, 4));
        let mut c = vec![0.0f32; 2 * m * n];
        let lote = [(0, 0, 0), (m * k, 0, m * n)];
        let visto = std::sync::Mutex::new(Vec::new());
        let epi = |fila: usize, col: usize, d: &mut [f32]| {
            visto.lock().unwrap().push((fila, col, d.len()));
        };
        sgemm_lote_vista(m, n, k, &lote, &a, k, &b, n, false, &mut c, n, 1, Some(&epi)).unwrap();
        let v = visto.into_inner().unwrap();
        let tramos = n.div_ceil(crate::ancho_panel_actual());
        assert_eq!(v.len(), 2 * m * tramos);
        assert!(v.iter().all(|&(f, _, _)| f < 2 * m));
        assert!(v.iter().any(|&(f, _, _)| f >= m));
    }

    #[test]
    fn vista_rechaza_lo_que_no_cubre_o_no_cabe() {
        let (a, b) = (vec![1.0f32; 64], vec![1.0f32; 64]);
        let mut c = vec![0.0f32; 64];
        // C solapadas: dos elementos del lote en el mismo lugar; o entrelazadas mal (paso corto)
        assert!(sgemm_lote_vista(2, 4, 2, &[(0, 0, 0), (0, 0, 0)], &a, 2, &b, 4, false, &mut c, 4, 1, None).is_err());
        assert!(sgemm_lote_vista(2, 4, 2, &[(0, 0, 0), (0, 0, 3)], &a, 2, &b, 4, false, &mut c, 8, 1, None).is_err());
        assert!(sgemm_lote_vista(2, 4, 2, &[(0, 0, 0), (0, 0, 4)], &a, 2, &b, 4, false, &mut c, 8, 1, None).is_ok());
        // ldc < n, n = 1, k = 0
        assert!(sgemm_lote_vista(2, 4, 2, &[(0, 0, 0)], &a, 2, &b, 4, false, &mut c, 3, 1, None).is_err());
        assert!(sgemm_lote_vista(2, 1, 2, &[(0, 0, 0)], &a, 2, &b, 1, false, &mut c, 1, 1, None).is_err());
        assert!(sgemm_lote_vista(2, 4, 0, &[(0, 0, 0)], &a, 2, &b, 4, false, &mut c, 4, 1, None).is_err());
        // operandos que no caben, incluso con pasos que desbordan
        assert!(sgemm_lote_vista(2, 4, 2, &[(63, 0, 0)], &a, 2, &b, 4, false, &mut c, 4, 1, None).is_err());
        assert!(sgemm_lote_vista(2, 4, 2, &[(0, 0, 0)], &a, usize::MAX, &b, 4, false, &mut c, 4, 1, None).is_err());
        assert!(sgemm_lote_vista(2, 4, 2, &[(0, 0, 0)], &a, 2, &b, usize::MAX, true, &mut c, 4, 1, None).is_err());
        assert!(sgemm_lote_vista(2, 4, 2, &[(0, 0, 0)], &a, 2, &b, 4, false, &mut c, usize::MAX, 1, None).is_err());
        // vacío no es error
        assert!(sgemm_lote_vista(0, 4, 2, &[(0, 0, 0)], &a, 2, &b, 4, false, &mut c, 4, 1, None).is_ok());
        assert!(sgemm_lote_vista(2, 4, 2, &[], &a, 2, &b, 4, false, &mut c, 4, 1, None).is_ok());
    }

    /// C repartida en partes da lo mismo, bit a bit, que una C entera cortada por columnas.
    #[test]
    fn partes_coinciden_con_c_entera() {
        for isa in isas_disponibles().into_iter().filter(|i| *i != Isa::Escalar) {
            let nr = con_isa(isa, crate::ancho_panel_actual);
            for &(m, k, np, paneles) in &[(1usize, 5usize, 3usize, 1usize), (7, 33, 3, 2), (198, 64, 3, 2), (9, 17, 2, 1), (50, 100, 1, 3)] {
                for &hilos in &[1usize, 4] {
                    let ancho = nr * paneles;
                    let n = ancho * np;
                    let (a, b) = (datos(m * k, 21), datos(k * n, 22));
                    let Some(bp) = con_isa(isa, || empaquetar_b(k, n, &b)) else { continue };
                    let mut entera = vec![0.0f32; m * n];
                    con_isa(isa, || sgemm_lote_emp(m, &[(0, 0)], &a, &bp, &mut entera, hilos)).unwrap();
                    let mut bufs: Vec<Vec<f32>> = (0..np).map(|_| vec![f32::NAN; m * ancho]).collect();
                    {
                        let mut refs: Vec<&mut [f32]> = bufs.iter_mut().map(|v| v.as_mut_slice()).collect();
                        con_isa(isa, || sgemm_emp_partes(m, &a, &bp, &mut refs, hilos, None)).unwrap();
                    }
                    for (p, buf) in bufs.iter().enumerate() {
                        for i in 0..m {
                            for j in 0..ancho {
                                assert_eq!(buf[i * ancho + j].to_bits(), entera[i * n + p * ancho + j].to_bits(), "{isa:?} m{m} k{k} np{np} h{hilos} parte {p} ({i},{j})");
                            }
                        }
                    }
                }
            }
            // un ancho que no es múltiplo del panel, o que no se reparte, es error
            let (k, m) = (4usize, 2usize);
            let n = nr * 3 + nr / 2;
            let b = datos(k * n, 5);
            if let Some(bp) = con_isa(isa, || empaquetar_b(k, n, &b)) {
                let a = datos(m * k, 6);
                let mut v1 = vec![0.0f32; m * n];
                assert!(con_isa(isa, || sgemm_emp_partes(m, &a, &bp, &mut [v1.as_mut_slice()], 1, None)).is_ok());
                let (mut p1, mut p2) = (vec![0.0f32; m * n], vec![0.0f32; m * n]);
                assert!(con_isa(isa, || sgemm_emp_partes(m, &a, &bp, &mut [p1.as_mut_slice(), p2.as_mut_slice()], 1, None)).is_err());
            }
            // partes cortas
            let n2 = nr * 2;
            let b2 = datos(k * n2, 7);
            let bp2 = con_isa(isa, || empaquetar_b(k, n2, &b2)).unwrap();
            let a = datos(m * k, 8);
            let (mut c1, mut c2) = (vec![0.0f32; m * nr - 1], vec![0.0f32; m * nr]);
            assert!(con_isa(isa, || sgemm_emp_partes(m, &a, &bp2, &mut [c1.as_mut_slice(), c2.as_mut_slice()], 1, None)).is_err());
        }
    }

    #[test]
    fn vista_empaquetada_coincide_bit_a_bit_en_bordes() {
        for isa in crate::isas_disponibles().into_iter().filter(|i| *i != Isa::Escalar) {
            for &(m, n, k, trans) in &[(1usize, 2usize, 1usize, true), (5, 33, 7, true), (9, 31, 3, false), (17, 64, 16, false), (3, 97, 65, true), (8, 32, 5, true)] {
                let (ldb, ob) = if trans { (k + 3, 2) } else { (n + 5, 1) };
                let b = datos(ob + if trans { n * ldb } else { k * ldb } + 8, 9);
                let (lda, ldc) = (k + 2, n + 1);
                let a = datos(m * lda + 4, 5);
                crate::con_isa(isa, || {
                    let bp = empaquetar_vista(k, n, &b, ob, ldb, trans).unwrap();
                    let mut c1 = vec![f32::NAN; m * ldc];
                    let mut c2 = vec![f32::NAN; m * ldc];
                    sgemm_lote_vista(m, n, k, &[(1, ob, 0)], &a, lda, &b, ldb, trans, &mut c1, ldc, 1, None).unwrap();
                    sgemm_vista_emp(m, &[(1, 0)], &a, lda, &bp, &mut c2, ldc, 1, None).unwrap();
                    for (x, y) in c1.iter().zip(&c2) {
                        assert_eq!(x.to_bits(), y.to_bits(), "{isa:?} m={m} n={n} k={k} trans={trans}");
                    }
                    assert!(empaquetar_vista(k, n, &b[..3], ob, ldb, trans).is_err());
                    assert!(empaquetar_vista(0, n, &b, ob, ldb, trans).is_err());
                });
            }
        }
    }

    #[test]
    fn k_cero_da_ceros() {
        let mut c = vec![1.0f32; 6];
        sgemm_lote(2, 3, 0, &[(0, 0, 0)], &[], &[], &mut c, 1).unwrap();
        assert!(c.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn longitud_corta_es_error() {
        let mut c = vec![0.0f32; 4];
        assert!(sgemm_lote(2, 2, 2, &[(0, 0, 0)], &[0.0; 3], &[0.0; 4], &mut c, 1).is_err());
    }
}

#[cfg(test)]
mod banco {
    use super::*;

    /// `cargo test --release -p rutinas banco_gemm -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn banco_gemm() {
        for &(m, n, k, h) in &[(48usize, 14884usize, 192usize, 1usize), (48, 14884, 192, 8), (256, 256, 96, 1), (1, 768, 256, 1), (768, 768, 768, 1), (768, 768, 768, 8)] {
            let a = vec![0.5f32; m * k];
            let b = vec![0.25f32; k * n];
            let mut c = vec![0.0f32; m * n];
            let mut mejor = f64::MAX;
            for _ in 0..15 {
                let t = std::time::Instant::now();
                sgemm_lote(m, n, k, &[(0, 0, 0)], &a, &b, &mut c, h).unwrap();
                mejor = mejor.min(t.elapsed().as_secs_f64());
            }
            println!("{m}x{n}x{k} h{h}: {:.3} ms  {:.1} GFLOP/s", mejor * 1e3, 2.0 * (m * n * k) as f64 / mejor / 1e9);
        }
    }
}

#[cfg(test)]
mod banco_vocab {
    use super::*;
    #[test]
    #[ignore]
    fn banco_vocab() {
        let (m, n, k) = (3usize, 50000usize, 384usize);
        let a = vec![0.5f32; m * k];
        let b: Vec<f32> = (0..k * n).map(|i| (i % 13) as f32).collect();
        let mut c = vec![0.0f32; m * n];
        let bp = empaquetar_b(k, n, &b).unwrap();
        for h in [1usize, 2, 4, 8] {
            let (mut sin, mut con) = (f64::MAX, f64::MAX);
            for _ in 0..10 {
                let t = std::time::Instant::now();
                sgemm_lote(m, n, k, &[(0, 0, 0)], &a, &b, &mut c, h).unwrap();
                sin = sin.min(t.elapsed().as_secs_f64());
                let t = std::time::Instant::now();
                sgemm_lote_emp(m, &[(0, 0)], &a, &bp, &mut c, h).unwrap();
                con = con.min(t.elapsed().as_secs_f64());
            }
            println!("vocab h{h}: sin empaquetar {:.2} ms ({:.1} GB/s), empaquetada {:.2} ms ({:.1} GB/s)", sin * 1e3, (k * n * 4) as f64 / sin / 1e9, con * 1e3, (k * n * 4) as f64 / con / 1e9);
        }
    }
}

#[cfg(test)]
mod banco_conv {
    /// `cargo test --release -p rutinas banco_conversion -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn banco_conversion() {
        let (c, h, w) = (192usize, 122usize, 122usize);
        let src: Vec<f32> = (0..c * h * w).map(|i| (i % 97) as f32).collect();
        let mut dst = vec![0.0f32; crate::tam_c16(c, h, w)];
        let mut mejor = f64::MAX;
        for _ in 0..10 {
            let t = std::time::Instant::now();
            crate::nchw_a_c16(std::hint::black_box(&src), c, h, w, &mut dst).unwrap();
            std::hint::black_box(&dst);
            mejor = mejor.min(t.elapsed().as_secs_f64());
        }
        let mut mejor2 = f64::MAX;
        let mut back = vec![0.0f32; c * h * w];
        for _ in 0..10 {
            let t = std::time::Instant::now();
            crate::c16_a_nchw(std::hint::black_box(&dst), c, h, w, &mut back).unwrap();
            std::hint::black_box(&back);
            mejor2 = mejor2.min(t.elapsed().as_secs_f64());
        }
        println!("nchw->c16 {:.3} ms ; c16->nchw {:.3} ms", mejor * 1e3, mejor2 * 1e3);
    }
}

#[cfg(test)]
mod disjuntas_ld {
    use super::*;

    /// Referencia: marca celda a celda las posiciones planas que escribe cada región y mira si alguna se repite.
    fn por_celdas(m: usize, n: usize, ldc: usize, ocs: &[usize]) -> bool {
        let mut vistas = std::collections::HashSet::new();
        for &oc in ocs {
            for i in 0..m {
                for j in 0..n {
                    if !vistas.insert(oc + i * ldc + j) {
                        return false;
                    }
                }
            }
        }
        true
    }

    #[test]
    fn coincide_con_marcar_celdas_en_bordes_y_al_azar() {
        let mut x: u64 = 0x9E3779B97F4A7C15;
        let mut sig = move |tope: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % tope as u64) as usize
        };
        for _ in 0..4000 {
            let m = 1 + sig(5);
            let n = 1 + sig(6);
            let ldc = n + sig(7);
            let cuantos = sig(6);
            let ocs: Vec<usize> = (0..cuantos).map(|_| sig(60)).collect();
            let esperado = por_celdas(m, n, ldc, &ocs);
            let r = c_disjuntas_ld(m, n, ldc, ocs.iter().copied());
            assert_eq!(r.is_ok(), esperado, "m={m} n={n} ldc={ldc} ocs={ocs:?}");
        }
        // vacío, uno solo y los dos extremos del tope
        assert!(c_disjuntas_ld(4, 4, 4, std::iter::empty()).is_ok());
        assert!(c_disjuntas_ld(4, 4, 4, [7usize].into_iter()).is_ok());
        assert!(c_disjuntas_ld(4, 4, 4, std::iter::repeat(0usize).take(TOPE_LOTE_VISTA + 1)).is_err());
        // lote de ventanas de swin: 64 x 6 cabezas, C [64,64,6,30]; disjunto
        let ocs: Vec<usize> = (0..384).map(|i| (i / 6) * 64 * 180 + (i % 6) * 30).collect();
        assert!(c_disjuntas_ld(64, 30, 180, ocs.iter().copied()).is_ok());
    }

    #[test]
    fn disjuntas_no_desborda_con_dimensiones_enormes() {
        // revisión: (m-1)·ldc desbordaba i128 con una llamada directa
        let r = c_disjuntas_ld(usize::MAX, usize::MAX, usize::MAX, [0usize, 1].into_iter());
        assert!(r.is_err());
    }

    #[test]
    fn disjuntas_entrelazado_corta_por_pasos() {
        // L = 8192 regiones de 2 filas intercaladas en pares (ldc = 2): cada una pisa a las vecinas, pero el aviso llega
        // por solapamiento; con regiones que casi no se tocan (m = 1, n = 1, ldc = 2) el barrido es lineal y pasa
        let ocs: Vec<usize> = (0..8192).map(|i| i * 2).collect();
        assert!(c_disjuntas_ld(1, 1, 2, ocs.iter().copied()).is_ok());
        // entrelazado: 2 lotes cuyo alcance cubre a todos (m grande), sin solape real: debe dar Err o Ok rápido, nunca colgar
        let ocs: Vec<usize> = (0..20_000).map(|i| (i % 2) + (i / 2) * 4).collect();
        let t = std::time::Instant::now();
        let _ = c_disjuntas_ld(100_000, 2, 4, ocs.iter().copied());
        assert!(t.elapsed().as_secs_f64() < 2.0 * f64::from(entorno::saneado::HOLGURA_RELOJ));
    }
}
