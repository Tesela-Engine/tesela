//! Frente del detector (Conv.0, Conv.1, Conv.2, MaxPool.0 y Conv.3 de PP-OCRv6 tiny) vectorizado en PÍXELES.
//!
//! Los núcleos kxk del frente tienen Cin/Cout de 3, 8 o 16: el núcleo genérico vectoriza en canales y desperdicia
//! carriles. Aquí cada zmm lleva 16 píxeles consecutivos de UN canal y el peso se difunde (operando de memoria
//! `{1to16}`). Para que los píxeles de salida de paso 2 salgan contiguos, todo tensor de stride 2 se guarda con las
//! columnas desintercaladas por paridad: por fila y canal, dos planos (columnas pares e impares) de `M = W/4` valores,
//! cada plano con 16 ceros delante y detrás. Así `x-1`, `x`, `x+1` son cargas contiguas sin permutaciones.
//!
//! Entra la imagen NCHW f32 normalizada y salen las filas de `relu.3` en NCHWc16 (un bloque de 16 canales, ancho `M`).
//! El estado (anillos de filas) es de un hilo; cada banda lo reinicia y calcula su calentamiento.
#![allow(unsafe_op_in_unsafe_fn, clippy::too_many_arguments, clippy::needless_range_loop)]
use crate::{ErrorRutinas, hay_avx512};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
#[cfg(target_arch = "x86_64")]
mod avx2;

/// Origen de la imagen del frente: NCHW f32 ya normalizada, o BGR u8 HWC cruda con la normalización plegada
/// (`(v/255 - media)/desv` por canal, las mismas operaciones f32 que la tabla del preproceso).
#[derive(Clone, Copy)]
pub enum Fuente<'a> {
    F32(&'a [f32]),
    U8 { img: &'a [u8], media: [f32; 3], desv: [f32; 3] },
    /// Imagen en gris u8 (H·W bytes) que vale por los tres canales (R=G=B): cada canal se normaliza con su media y desv.
    /// Mismos bits que `U8` con los tres canales iguales, con 1/3 de los bytes de entrada.
    Gris { img: &'a [u8], media: [f32; 3], desv: [f32; 3] },
}

const PADL: usize = 16;
const HOLGURA: usize = 128;
/// Filas por anillo (ver el recorrido en `filas`).
const CAP: usize = 4;

fn plano(m: usize) -> usize {
    PADL + m.div_ceil(16) * 16 + 16
}

/// Pesos y geometría del frente. Pesos en OIHW como en el ONNX. Los campos son privados: `h`, `w`, `m` y `sp` deben
/// seguir siendo coherentes, porque los núcleos leen `4·M` floats por fila de una imagen de ancho `w`.
pub struct Frente {
    h: usize,
    w: usize,
    h2: usize,
    m: usize,
    sp: usize,
    w0: Vec<f32>,
    b0: Vec<f32>,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    w3: Vec<f32>,
    b3: Vec<f32>,
}

/// Anillos de filas de un hilo.
pub struct EstadoFrente {
    img: Vec<f32>,
    r0: Vec<f32>,
    r1: Vec<f32>,
    cat: Vec<f32>,
    cero: Vec<f32>,
    /// Fin (exclusivo) de lo ya calculado por etapa: imagen, r0, r1, cat.
    hi: [usize; 4],
    iniciado: bool,
    /// Ancho de plano del frente que creó los anillos (sus largos dependen solo de él).
    sp: usize,
    /// Segundos acumulados por etapa: staging, conv0, conv1+conv2+pool, conv3.
    pub t: [f64; 4],
}

impl EstadoFrente {
    pub fn reiniciar(&mut self) {
        self.iniciado = false;
    }
}

/// Reordena `[cout][cin][kh][kw]` a `[(ky,kx,ci)][cout]`.
fn empaca(w: &[f32], cout: usize, cin: usize, k: usize) -> Vec<f32> {
    let mut o = vec![0.0f32; k * k * cin * cout];
    for co in 0..cout {
        for ci in 0..cin {
            for ky in 0..k {
                for kx in 0..k {
                    o[((ky * k + kx) * cin + ci) * cout + co] = w[((co * cin + ci) * k + ky) * k + kx];
                }
            }
        }
    }
    o
}

impl Frente {
    /// `w0 [16][3][3][3]`, `w1 [8][16][2][2]`, `w2 [16][8][2][2]`, `w3 [16][32][3][3]` y sus sesgos.
    pub fn nuevo(h: usize, w: usize, w0: &[f32], b0: &[f32], w1: &[f32], b1: &[f32], w2: &[f32], b2: &[f32], w3: &[f32], b3: &[f32]) -> Result<Frente, ErrorRutinas> {
        if h < 8 || h % 4 != 0 || w < 8 || w % 8 != 0 {
            return Err(ErrorRutinas::Forma(format!("frente: {h}x{w} (alto múltiplo de 4 y ancho de 8)")));
        }
        for (que, esp, got) in [("w0", 16 * 27, w0.len()), ("b0", 16, b0.len()), ("w1", 8 * 64, w1.len()), ("b1", 8, b1.len()), ("w2", 16 * 32, w2.len()), ("b2", 16, b2.len()), ("w3", 16 * 288, w3.len()), ("b3", 16, b3.len())] {
            crate::chequea(que, esp, got)?;
        }
        // `3·h·w` es el largo que se exige a la imagen: si envolviera, una imagen corta pasaría el chequeo. Los índices de
        // las lecturas u8 (gather) son i32 de hasta `3·w + 3` dentro de la fila.
        if crate::prod(&[3, h, w]) == usize::MAX || w > (i32::MAX as usize - 3) / 3 {
            return Err(ErrorRutinas::Forma(format!("frente: {h}x{w} demasiado grande")));
        }
        let m = w / 4;
        Ok(Frente { h, w, h2: h / 2, m, sp: plano(m), w0: empaca(w0, 16, 3, 3), b0: b0.to_vec(), w1: empaca(w1, 8, 16, 2), b1: b1.to_vec(), w2: empaca(w2, 16, 8, 2), b2: b2.to_vec(), w3: empaca(w3, 16, 32, 3), b3: b3.to_vec() })
    }

    /// Alto de la imagen de entrada.
    pub fn alto(&self) -> usize {
        self.h
    }
    /// Ancho de la imagen de entrada.
    pub fn ancho(&self) -> usize {
        self.w
    }
    /// ¿Una imagen de `largo` bytes es gris (H·W) y no BGR (3·H·W)?
    pub fn es_gris(&self, largo: usize) -> bool {
        largo == self.h * self.w
    }
    /// Ancho en píxeles de relu.3 (= `W/4`).
    pub fn ancho_s4(&self) -> usize {
        self.m
    }

    pub fn estado(&self) -> EstadoFrente {
        self.probar_estado().unwrap_or_else(|e| panic!("frente: {e}"))
    }

    /// `estado` falible: los anillos crecen con el ancho de la entrada.
    pub fn probar_estado(&self) -> Result<EstadoFrente, crate::memoria::SinMemoria> {
        let sp = self.sp;
        Ok(EstadoFrente {
            img: crate::memoria::ceros(CAP * 12 * sp + HOLGURA)?,
            r0: crate::memoria::ceros(CAP * 32 * sp + HOLGURA)?,
            r1: crate::memoria::ceros(CAP * 16 * sp + HOLGURA)?,
            cat: crate::memoria::ceros(CAP * 64 * sp + HOLGURA)?,
            cero: crate::memoria::ceros(64 * sp + HOLGURA)?,
            hi: [0; 4],
            iniciado: false,
            sp,
            t: [0.0; 4],
        })
    }

    /// Calcula las filas `[o0, o1)` de relu.3 y las escribe en `dst` (NCHWc16, un bloque, filas contiguas de `M·16`
    /// floats; `dst[0]` es la fila `o0`). `x` es la imagen NCHW completa (3·H·W).
    pub fn filas(&self, st: &mut EstadoFrente, x: &[f32], o0: usize, o1: usize, dst: &mut [f32]) -> Result<(), ErrorRutinas> {
        self.filas_fuente(st, Fuente::F32(x), o0, o1, dst)
    }

    /// Como `filas`, con la imagen en cualquiera de las dos formas de `Fuente`.
    pub fn filas_fuente(&self, st: &mut EstadoFrente, x: Fuente<'_>, o0: usize, o1: usize, dst: &mut [f32]) -> Result<(), ErrorRutinas> {
        let largo = match x {
            Fuente::F32(v) => v.len(),
            Fuente::U8 { img, .. } | Fuente::Gris { img, .. } => img.len(),
        };
        let esperado = if matches!(x, Fuente::Gris { .. }) { self.h * self.w } else { 3 * self.h * self.w };
        crate::chequea("imagen", esperado, largo)?;
        if o1 > self.h2 / 2 || o1 < o0 {
            return Err(ErrorRutinas::Forma("frente: filas fuera de la imagen".into()));
        }
        crate::chequea("destino", crate::prod(&[o1 - o0, self.m, 16]), dst.len())?;
        if st.sp != self.sp {
            return Err(ErrorRutinas::Forma("frente: el estado es de un frente de otro ancho".into()));
        }
        if !st.iniciado {
            let cat_lo = (2 * o0).saturating_sub(1);
            st.hi = [(2 * cat_lo).saturating_sub(1), cat_lo, cat_lo, cat_lo];
            st.iniciado = true;
        }
        #[cfg(target_arch = "x86_64")]
        if hay_avx512() {
            // SAFETY: AVX-512F confirmado; imagen y destino con el largo exacto comprobado arriba (`nuevo` garantiza que
            // `3·h·w` no envuelve) y `o0 ≤ o1 ≤ H/4`; `st` es de este ancho (`st.sp`), así que sus anillos tienen CAP filas
            // de este `sp` más holgura y todas las lecturas quedan dentro de `CAP·fila + HOLGURA`; las filas fuera de la
            // imagen se leen de `cero`.
            unsafe { self.filas_avx(st, x, o0, o1, dst) };
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        if crate::hay_avx2() {
            // SAFETY: AVX2+FMA confirmados; mismos anillos y holguras que en AVX-512 (los pasos de 8 píxeles caben
            // en los planos de 16 con relleno).
            unsafe { self.filas_avx2(st, x, o0, o1, dst) };
            return Ok(());
        }
        Err(ErrorRutinas::Forma("frente: sin AVX2 ni AVX-512F".into()))
    }
}

#[cfg(target_arch = "x86_64")]
impl Frente {
    #[target_feature(enable = "avx512f")]
    unsafe fn filas_avx(&self, st: &mut EstadoFrente, x: Fuente<'_>, o0: usize, o1: usize, dst: &mut [f32]) {
        for r in o0..o1 {
            self.asegura_cat(st, x, (2 * r + 2).min(self.h2));
            let t0 = std::time::Instant::now();
            let sp = self.sp;
            let fila_cat = 64 * sp;
            let mut filas = [st.cero.as_ptr(); 3];
            for ky in 0..3 {
                let y = (2 * r + ky) as isize - 1;
                if y >= 0 && (y as usize) < self.h2 {
                    filas[ky] = st.cat.as_ptr().add((y as usize % CAP) * fila_cat);
                }
            }
            let out = dst.as_mut_ptr().add((r - o0) * self.m * 16);
            conv3(filas, sp, self.m, self.w3.as_ptr(), self.b3.as_ptr(), out);
            st.t[3] += t0.elapsed().as_secs_f64();
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn asegura_cat(&self, st: &mut EstadoFrente, x: Fuente<'_>, hasta: usize) {
        let sp = self.sp;
        while st.hi[3] < hasta {
            let y = st.hi[3];
            self.asegura_r0(st, x, (y + 3).min(self.h2));
            self.asegura_r1(st, x, (y + 2).min(self.h2));
            let t0 = std::time::Instant::now();
            let (f0, f1) = (32 * sp, 16 * sp);
            let r0a = st.r0.as_ptr().add((y % CAP) * f0);
            let r0b = if y + 1 < self.h2 { st.r0.as_ptr().add(((y + 1) % CAP) * f0) } else { st.cero.as_ptr() };
            let r1a = st.r1.as_ptr().add((y % CAP) * f1);
            let r1b = if y + 1 < self.h2 { st.r1.as_ptr().add(((y + 1) % CAP) * f1) } else { st.cero.as_ptr() };
            let cat = st.cat.as_mut_ptr().add((y % CAP) * 64 * sp);
            maxpool(r0a, r0b, sp, self.m, cat);
            if crate::sin_o6h() {
                conv2x2::<8, 16, 1>(r1a, r1b, sp, self.m, self.w2.as_ptr(), self.b2.as_ptr(), cat.add(32 * sp));
            } else {
                conv2_fusion(r1a, r1b, sp, self.m, self.w2.as_ptr(), self.b2.as_ptr(), cat.add(32 * sp));
            }
            st.t[2] += t0.elapsed().as_secs_f64();
            st.hi[3] += 1;
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn asegura_r1(&self, st: &mut EstadoFrente, x: Fuente<'_>, hasta: usize) {
        let sp = self.sp;
        while st.hi[2] < hasta {
            let z = st.hi[2];
            self.asegura_r0(st, x, (z + 2).min(self.h2));
            let t0 = std::time::Instant::now();
            let f0 = 32 * sp;
            let a = st.r0.as_ptr().add((z % CAP) * f0);
            let b = if z + 1 < self.h2 { st.r0.as_ptr().add(((z + 1) % CAP) * f0) } else { st.cero.as_ptr() };
            conv2x2::<16, 8, 3>(a, b, sp, self.m, self.w1.as_ptr(), self.b1.as_ptr(), st.r1.as_mut_ptr().add((z % CAP) * 16 * sp));
            st.t[2] += t0.elapsed().as_secs_f64();
            st.hi[2] += 1;
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn asegura_r0(&self, st: &mut EstadoFrente, x: Fuente<'_>, hasta: usize) {
        let sp = self.sp;
        while st.hi[1] < hasta {
            let z = st.hi[1];
            self.asegura_img(st, x, (2 * z + 2).min(self.h));
            let t0 = std::time::Instant::now();
            let mut filas = [st.cero.as_ptr(); 3];
            for ky in 0..3 {
                let y = (2 * z + ky) as isize - 1;
                if y >= 0 && (y as usize) < self.h {
                    filas[ky] = st.img.as_ptr().add((y as usize % CAP) * 12 * sp);
                }
            }
            if crate::sin_o6h() {
                conv0_previa(filas, sp, self.m, self.w0.as_ptr(), self.b0.as_ptr(), st.r0.as_mut_ptr().add((z % CAP) * 32 * sp));
            } else {
                conv0(filas, sp, self.m, self.w0.as_ptr(), self.b0.as_ptr(), st.r0.as_mut_ptr().add((z % CAP) * 32 * sp));
            }
            st.t[1] += t0.elapsed().as_secs_f64();
            st.hi[1] += 1;
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn asegura_img(&self, st: &mut EstadoFrente, x: Fuente<'_>, hasta: usize) {
        let sp = self.sp;
        while st.hi[0] < hasta {
            let y = st.hi[0];
            let t0 = std::time::Instant::now();
            for c in 0..3 {
                let base = st.img.as_mut_ptr().add((y % CAP) * 12 * sp + c * 4 * sp + PADL);
                match x {
                    Fuente::F32(x) => {
                        let src = &x[(c * self.h + y) * self.w..(c * self.h + y + 1) * self.w];
                        desintercala4(src.as_ptr(), self.m, sp, base);
                    }
                    Fuente::U8 { img, media, desv } => {
                        let fila = &img[y * self.w * 3..];
                        desintercala4_u8(fila, y + 1 == self.h, c, media[c], desv[c], self.m, sp, base);
                    }
                    Fuente::Gris { img, media, desv } => {
                        let fila = &img[y * self.w..];
                        desintercala4_gris(fila, y + 1 == self.h, media[c], desv[c], self.m, sp, base);
                    }
                }
            }
            st.t[0] += t0.elapsed().as_secs_f64();
            st.hi[0] += 1;
        }
    }
}

/// Igual que `desintercala4` pero desde una fila BGR u8 HWC (`fila[3·p + c]`), normalizando al vuelo:
/// `((v as f32 / 255) - media) / desv`, las mismas operaciones que la tabla del preproceso (resultado idéntico bit a bit).
/// SAFETY: `base + q·sp + m` escribible para q < 4, m < M; `fila` va del inicio de la fila hasta el final de la imagen
/// (al menos 3·W bytes, W = 4·M ≤ (2^31 - 4)/3 para que los índices i32 no envuelvan). Los grupos completos de 16 leen
/// 4 bytes por píxel (3 de más en el último píxel del grupo, ya en la fila siguiente y dentro de `fila`): por eso la
/// última fila de la imagen va por el camino escalar (`ultima`), pues nada hay detrás.
#[target_feature(enable = "avx512f")]
unsafe fn desintercala4_u8(fila: &[u8], ultima: bool, c: usize, media: f32, desv: f32, m: usize, sp: usize, base: *mut f32) {
    let (k255, mu, de) = (_mm512_set1_ps(255.0), _mm512_set1_ps(media), _mm512_set1_ps(desv));
    let mut m0 = 0;
    while m0 < m {
        let rem = m - m0;
        if rem >= 16 && !ultima {
            for q in 0..4usize {
                // píxeles 4(m0+k)+q, k < 16
                let mut idx = [0i32; 16];
                for k in 0..16 {
                    idx[k] = (((4 * (m0 + k) + q) * 3) + c) as i32;
                }
                let iv = _mm512_loadu_si512(idx.as_ptr() as *const _);
                entorno::saneado::gather4(fila.as_ptr(), &idx); // ASan no ve el `gather` de x86
                let g = _mm512_i32gather_epi32::<1>(iv, fila.as_ptr() as *const i32);
                let v = _mm512_cvtepi32_ps(_mm512_and_si512(g, _mm512_set1_epi32(0xFF)));
                let r = _mm512_div_ps(_mm512_sub_ps(_mm512_div_ps(v, k255), mu), de);
                _mm512_storeu_ps(base.add(q * sp + m0), r);
            }
            m0 += 16;
        } else {
            for k in 0..rem {
                for q in 0..4usize {
                    let v = fila[(4 * (m0 + k) + q) * 3 + c] as f32;
                    *base.add(q * sp + m0 + k) = ((v / 255.0f32) - media) / desv;
                }
            }
            m0 += rem;
        }
    }
}

/// Como `desintercala4_u8` pero desde una fila gris u8 (`fila[p]`, W bytes): el mismo canal normalizado con `media`/`desv`.
/// SAFETY: igual, con `fila` de al menos W bytes; los grupos completos leen 4 bytes por píxel (3 de más en el último del
/// grupo), por eso la última fila va escalar.
#[target_feature(enable = "avx512f")]
unsafe fn desintercala4_gris(fila: &[u8], ultima: bool, media: f32, desv: f32, m: usize, sp: usize, base: *mut f32) {
    let (k255, mu, de) = (_mm512_set1_ps(255.0), _mm512_set1_ps(media), _mm512_set1_ps(desv));
    let mut m0 = 0;
    while m0 < m {
        let rem = m - m0;
        if rem >= 16 && !ultima {
            for q in 0..4usize {
                // píxeles 4(m0+k)+q, k < 16
                let mut idx = [0i32; 16];
                for k in 0..16 {
                    idx[k] = (4 * (m0 + k) + q) as i32;
                }
                let iv = _mm512_loadu_si512(idx.as_ptr() as *const _);
                entorno::saneado::gather4(fila.as_ptr(), &idx); // ASan no ve el `gather` de x86
                let g = _mm512_i32gather_epi32::<1>(iv, fila.as_ptr() as *const i32);
                let v = _mm512_cvtepi32_ps(_mm512_and_si512(g, _mm512_set1_epi32(0xFF)));
                let r = _mm512_div_ps(_mm512_sub_ps(_mm512_div_ps(v, k255), mu), de);
                _mm512_storeu_ps(base.add(q * sp + m0), r);
            }
            m0 += 16;
        } else {
            for k in 0..rem {
                for q in 0..4usize {
                    let v = fila[4 * (m0 + k) + q] as f32;
                    *base.add(q * sp + m0 + k) = ((v / 255.0f32) - media) / desv;
                }
            }
            m0 += rem;
        }
    }
}

/// `src[4m+q]` → `base + q·sp + m`, m < M (los vectores de cola escriben solo los valores válidos).
/// SAFETY: `src` legible en `[0, 4·M)`; `base + q·sp + m` escribible para q < 4, m < M.
#[target_feature(enable = "avx512f")]
unsafe fn desintercala4(src: *const f32, m: usize, sp: usize, base: *mut f32) {
    // índices: de dos vectores (a, b) toma los elementos 4k+q de cada uno → 8 valores
    let mut idx = [_mm512_setzero_si512(); 4];
    for q in 0..4 {
        let mut v = [0i32; 16];
        for k in 0..4 {
            v[k] = (4 * k + q) as i32;
            v[4 + k] = (16 + 4 * k + q) as i32;
        }
        idx[q] = _mm512_loadu_si512(v.as_ptr() as *const _);
    }
    let mut m0 = 0;
    while m0 < m {
        let rem = m - m0;
        let p = src.add(4 * m0);
        let (a, b, c, d);
        if rem >= 16 {
            a = _mm512_loadu_ps(p);
            b = _mm512_loadu_ps(p.add(16));
            c = _mm512_loadu_ps(p.add(32));
            d = _mm512_loadu_ps(p.add(48));
        } else {
            let mut tmp = [0.0f32; 64];
            std::ptr::copy_nonoverlapping(p, tmp.as_mut_ptr(), 4 * rem);
            a = _mm512_loadu_ps(tmp.as_ptr());
            b = _mm512_loadu_ps(tmp.as_ptr().add(16));
            c = _mm512_loadu_ps(tmp.as_ptr().add(32));
            d = _mm512_loadu_ps(tmp.as_ptr().add(48));
        }
        let mask: __mmask16 = if rem >= 16 { 0xFFFF } else { ((1u32 << rem) - 1) as u16 };
        for q in 0..4 {
            let u = _mm512_permutex2var_ps(a, idx[q], b);
            let v = _mm512_permutex2var_ps(c, idx[q], d);
            // u: 8 valores en las posiciones 0..8; v igual → [u0..8, v0..8]
            let r = _mm512_shuffle_f32x4(u, v, 0x44);
            _mm512_mask_storeu_ps(base.add(q * sp + m0), mask, r);
        }
        m0 += 16;
    }
}

#[inline(always)]
unsafe fn mascara(rem: usize) -> __mmask16 {
    if rem >= 16 { 0xFFFF } else { ((1u32 << rem) - 1) as u16 }
}

/// Contrato común de los núcleos de abajo (`conv0`, `conv0_previa`, `conv2_fusion`, `conv2x2`, `maxpool`, `conv3`):
/// AVX-512F presente; `sp = plano(m)`; cada puntero de fila de entrada legible en `[0, P·sp + 32)` floats, con P los
/// planos del tensor (12 en la imagen, `2·CI` en r0/r1, 64 en cat; los últimos 32 son la holgura que leen los vectores
/// de cola y los bloques de 48 de `conv2x2::<_, _, 3>`); su relleno `[0, PADL)` y `[PADL + m, sp)` de cada plano en
/// cero para que la salida sea correcta (no para la solidez); `w`/`b` con los pesos empacados de `empaca` y sus 16 (u 8)
/// sesgos; `out` escribible en `[0, 2·CO·sp)` (planos desintercalados) o, en `conv3`, en `[0, 16·m)`.
///
/// Conv.0: 3x3 paso 2, 3→16, desde 3 filas de imagen desintercaladas `[c][q][sp]`. Las dos paridades de salida van en
/// la misma pasada (comparten cada peso difundido y 5 de las 6 cargas de entrada por fila y canal) y los 16 canales de
/// salida, en dos mitades de 8: 16 acumuladores. Búsqueda: 0.82×.
#[target_feature(enable = "avx512f")]
unsafe fn conv0(img: [*const f32; 3], sp: usize, m: usize, w: *const f32, b: *const f32, out: *mut f32) {
    let zero = _mm512_setzero_ps();
    let mut m0 = 0;
    while m0 < m {
        let mk = mascara(m - m0);
        for co0 in [0usize, 8] {
            let mut acc = [[zero; 8]; 2];
            for ky in 0..3 {
                for c in 0..3 {
                    let mut xs = [zero; 5];
                    for dl in 0..5usize {
                        let d = dl as isize - 1;
                        let (q, sh) = (d.rem_euclid(4) as usize, d.div_euclid(4));
                        xs[dl] = _mm512_loadu_ps(img[ky].offset(((c * 4 + q) * sp + PADL + m0) as isize + sh));
                    }
                    for kx in 0..3 {
                        let k = (ky * 3 + kx) * 3 + c;
                        for co in 0..8 {
                            let wv = _mm512_set1_ps(*w.add(k * 16 + co0 + co));
                            acc[0][co] = _mm512_fmadd_ps(xs[kx], wv, acc[0][co]);
                            acc[1][co] = _mm512_fmadd_ps(xs[kx + 2], wv, acc[1][co]);
                        }
                    }
                }
            }
            for po in 0..2 {
                for co in 0..8 {
                    let v = _mm512_max_ps(_mm512_add_ps(acc[po][co], _mm512_set1_ps(*b.add(co0 + co))), zero);
                    _mm512_mask_storeu_ps(out.add(((co0 + co) * 2 + po) * sp + PADL + m0), mk, v);
                }
            }
        }
        m0 += 16;
    }
}

/// Conv.2 (8→16, 2x2) con las dos paridades de salida fusionadas, 16 canales en dos mitades de 8 (16 acumuladores).
/// Búsqueda, variante f21: 0.81×. Mismo contrato que `conv2x2::<8, 16, 1>`.
#[target_feature(enable = "avx512f")]
unsafe fn conv2_fusion(r0: *const f32, r1: *const f32, sp: usize, m: usize, w: *const f32, b: *const f32, out: *mut f32) {
    let zero = _mm512_setzero_ps();
    let filas = [r0, r1];
    let mut m0 = 0;
    while m0 < m {
        let mk = mascara(m - m0);
        for co0 in [0usize, 8] {
            let mut acc = [[zero; 8]; 2];
            for ky in 0..2 {
                for ci in 0..8 {
                    let x00 = _mm512_loadu_ps(filas[ky].add(ci * 2 * sp + PADL + m0));
                    let x10 = _mm512_loadu_ps(filas[ky].add((ci * 2 + 1) * sp + PADL + m0));
                    let x01 = _mm512_loadu_ps(filas[ky].add(ci * 2 * sp + PADL + m0 + 1));
                    // kx = 0: paridad 0 lee (0,0) y paridad 1 lee (1,0); kx = 1: paridad 0 lee (1,0) y paridad 1 lee (0,1).
                    let k0 = ((ky * 2) * 8 + ci) * 16 + co0;
                    let k1 = ((ky * 2 + 1) * 8 + ci) * 16 + co0;
                    for co in 0..8 {
                        let w0 = _mm512_set1_ps(*w.add(k0 + co));
                        acc[0][co] = _mm512_fmadd_ps(x00, w0, acc[0][co]);
                        acc[1][co] = _mm512_fmadd_ps(x10, w0, acc[1][co]);
                        let w1 = _mm512_set1_ps(*w.add(k1 + co));
                        acc[0][co] = _mm512_fmadd_ps(x10, w1, acc[0][co]);
                        acc[1][co] = _mm512_fmadd_ps(x01, w1, acc[1][co]);
                    }
                }
            }
            for po in 0..2 {
                for co in 0..8 {
                    let v = _mm512_max_ps(_mm512_add_ps(acc[po][co], _mm512_set1_ps(*b.add(co0 + co))), zero);
                    _mm512_mask_storeu_ps(out.add(((co0 + co) * 2 + po) * sp + PADL + m0), mk, v);
                }
            }
        }
        m0 += 16;
    }
}

/// Conv.0 anterior (una paridad por pasada, 16 acumuladores); queda congelada como base del arnés.
#[target_feature(enable = "avx512f")]
unsafe fn conv0_previa(img: [*const f32; 3], sp: usize, m: usize, w: *const f32, b: *const f32, out: *mut f32) {
    let zero = _mm512_setzero_ps();
    for po in 0..2usize {
        let mut m0 = 0;
        while m0 < m {
            let mut acc = [zero; 16];
            for ky in 0..3 {
                for kx in 0..3usize {
                    let d = (2 * po + kx) as isize - 1;
                    let (q, sh) = (d.rem_euclid(4) as usize, d.div_euclid(4));
                    for c in 0..3 {
                        let xv = _mm512_loadu_ps(img[ky].offset(((c * 4 + q) * sp + PADL + m0) as isize + sh));
                        let k = (ky * 3 + kx) * 3 + c;
                        for co in 0..16 {
                            acc[co] = _mm512_fmadd_ps(xv, _mm512_set1_ps(*w.add(k * 16 + co)), acc[co]);
                        }
                    }
                }
            }
            let mk = mascara(m - m0);
            for co in 0..16 {
                let v = _mm512_max_ps(_mm512_add_ps(acc[co], _mm512_set1_ps(*b.add(co))), zero);
                _mm512_mask_storeu_ps(out.add((co * 2 + po) * sp + PADL + m0), mk, v);
            }
            m0 += 16;
        }
    }
}

/// Convolución 2x2 paso 1 (relleno derecha/abajo) sobre planos por paridad: `CI` canales → `CO`, `V` bloques de 16.
#[target_feature(enable = "avx512f")]
unsafe fn conv2x2<const CI: usize, const CO: usize, const V: usize>(r0: *const f32, r1: *const f32, sp: usize, m: usize, w: *const f32, b: *const f32, out: *mut f32) {
    let zero = _mm512_setzero_ps();
    let filas = [r0, r1];
    for po in 0..2usize {
        let mut m0 = 0;
        while m0 < m {
            let mut acc = [[zero; CO]; V];
            for ky in 0..2 {
                for kx in 0..2usize {
                    let (ps, off) = ((po + kx) & 1, (po + kx) >> 1);
                    for ci in 0..CI {
                        let base = filas[ky].add((ci * 2 + ps) * sp + PADL + m0 + off);
                        let k = ((ky * 2 + kx) * CI + ci) * CO;
                        let mut xs = [zero; V];
                        for v in 0..V {
                            xs[v] = _mm512_loadu_ps(base.add(16 * v));
                        }
                        for co in 0..CO {
                            let wv = _mm512_set1_ps(*w.add(k + co));
                            for v in 0..V {
                                acc[v][co] = _mm512_fmadd_ps(xs[v], wv, acc[v][co]);
                            }
                        }
                    }
                }
            }
            for v in 0..V {
                if m0 + 16 * v >= m {
                    break;
                }
                let mk = mascara(m - m0 - 16 * v);
                for co in 0..CO {
                    let r = _mm512_max_ps(_mm512_add_ps(acc[v][co], _mm512_set1_ps(*b.add(co))), zero);
                    _mm512_mask_storeu_ps(out.add((co * 2 + po) * sp + PADL + m0 + 16 * v), mk, r);
                }
            }
            m0 += 16 * V;
        }
    }
}

/// MaxPool 2x2 paso 1 de r0 (16 canales) → bloque 0 de `cat` (16 canales); lo que sobra a la derecha/abajo es cero
/// y, tras ReLU, no cambia el máximo.
#[target_feature(enable = "avx512f")]
unsafe fn maxpool(ra: *const f32, rb: *const f32, sp: usize, m: usize, out: *mut f32) {
    for c in 0..16 {
        let (pe_a, po_a) = (ra.add((c * 2) * sp + PADL), ra.add((c * 2 + 1) * sp + PADL));
        let (pe_b, po_b) = (rb.add((c * 2) * sp + PADL), rb.add((c * 2 + 1) * sp + PADL));
        let mut m0 = 0;
        while m0 < m {
            let mk = mascara(m - m0);
            let e = _mm512_max_ps(_mm512_loadu_ps(pe_a.add(m0)), _mm512_loadu_ps(pe_b.add(m0)));
            let o = _mm512_max_ps(_mm512_loadu_ps(po_a.add(m0)), _mm512_loadu_ps(po_b.add(m0)));
            let e1 = _mm512_max_ps(_mm512_loadu_ps(pe_a.add(m0 + 1)), _mm512_loadu_ps(pe_b.add(m0 + 1)));
            _mm512_mask_storeu_ps(out.add((c * 2) * sp + PADL + m0), mk, _mm512_max_ps(e, o));
            _mm512_mask_storeu_ps(out.add((c * 2 + 1) * sp + PADL + m0), mk, _mm512_max_ps(o, e1));
            m0 += 16;
        }
    }
}

/// Transposición 16x16: filas `r[i]` (lane = píxel) → `r[p]` (lane = canal).
#[target_feature(enable = "avx512f")]
unsafe fn transpone16(r: &mut [__m512; 16]) {
    let mut t = [_mm512_setzero_ps(); 16];
    for i in 0..8 {
        t[2 * i] = _mm512_unpacklo_ps(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm512_unpackhi_ps(r[2 * i], r[2 * i + 1]);
    }
    let mut u = [_mm512_setzero_ps(); 16];
    for g in 0..4 {
        let (a, b, c, d) = (t[4 * g], t[4 * g + 1], t[4 * g + 2], t[4 * g + 3]);
        u[4 * g] = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(a), _mm512_castps_pd(c)));
        u[4 * g + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(a), _mm512_castps_pd(c)));
        u[4 * g + 2] = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(b), _mm512_castps_pd(d)));
        u[4 * g + 3] = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(b), _mm512_castps_pd(d)));
    }
    for j in 0..4 {
        let v0 = _mm512_shuffle_f32x4(u[j], u[4 + j], 0x88);
        let v1 = _mm512_shuffle_f32x4(u[j], u[4 + j], 0xDD);
        let w0 = _mm512_shuffle_f32x4(u[8 + j], u[12 + j], 0x88);
        let w1 = _mm512_shuffle_f32x4(u[8 + j], u[12 + j], 0xDD);
        r[j] = _mm512_shuffle_f32x4(v0, w0, 0x88);
        r[8 + j] = _mm512_shuffle_f32x4(v0, w0, 0xDD);
        r[4 + j] = _mm512_shuffle_f32x4(v1, w1, 0x88);
        r[12 + j] = _mm512_shuffle_f32x4(v1, w1, 0xDD);
    }
}

/// Conv.3: 3x3 paso 2, 32→16, sobre 3 filas de `cat` (`[32][2][sp]`); sale NCHWc16 (pixel-mayor).
#[target_feature(enable = "avx512f")]
unsafe fn conv3(filas: [*const f32; 3], sp: usize, m: usize, w: *const f32, b: *const f32, out: *mut f32) {
    let zero = _mm512_setzero_ps();
    let mut m0 = 0;
    while m0 < m {
        let mut acc = [zero; 16];
        for ky in 0..3 {
            for kx in 0..3usize {
                // columna 2x-1+kx: kx=0 impar m-1, kx=1 par m, kx=2 impar m
                let (ps, sh): (usize, isize) = match kx {
                    0 => (1, -1),
                    1 => (0, 0),
                    _ => (1, 0),
                };
                for ci in 0..32 {
                    let xv = _mm512_loadu_ps(filas[ky].offset(((ci * 2 + ps) * sp + PADL + m0) as isize + sh));
                    let k = ((ky * 3 + kx) * 32 + ci) * 16;
                    for co in 0..16 {
                        acc[co] = _mm512_fmadd_ps(xv, _mm512_set1_ps(*w.add(k + co)), acc[co]);
                    }
                }
            }
        }
        for co in 0..16 {
            acc[co] = _mm512_max_ps(_mm512_add_ps(acc[co], _mm512_set1_ps(*b.add(co))), zero);
        }
        transpone16(&mut acc);
        let n = (m - m0).min(16);
        for p in 0..n {
            _mm512_storeu_ps(out.add((m0 + p) * 16), acc[p]);
        }
        m0 += 16;
    }
}

/// Acceso de solo lectura para el arnés de búsqueda de kernels (): las rutinas del frente tal como están,
/// para medir las variantes contra ellas. No es API estable.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub mod c1_acceso {
    use super::*;
    pub const RELLENO: usize = PADL;
    pub fn ancho_plano(m: usize) -> usize {
        plano(m)
    }
    /// # Safety
    /// AVX-512F presente (comprobado por el llamador); `sp = ancho_plano(m)`; cada `img[ky]` legible en
    /// `[0, 12·sp + 32)` floats; `w` con 27·16 pesos empacados `[(ky,kx,c)][co]` y `b` con 16; `out` escribible en
    /// `[0, 32·sp)`.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn conv0_base(img: [*const f32; 3], sp: usize, m: usize, w: *const f32, b: *const f32, out: *mut f32) {
        conv0_previa(img, sp, m, w, b, out)
    }
    /// # Safety
    /// AVX-512F presente; `sp = ancho_plano(m)`; `r0` y `r1` legibles en `[0, 32·sp + 32)` floats; `w` con 64·8 pesos
    /// empacados y `b` con 8; `out` escribible en `[0, 16·sp)`.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn conv1_base(r0: *const f32, r1: *const f32, sp: usize, m: usize, w: *const f32, b: *const f32, out: *mut f32) {
        conv2x2::<16, 8, 3>(r0, r1, sp, m, w, b, out)
    }
    /// # Safety
    /// AVX-512F presente; `sp = ancho_plano(m)`; `r0` y `r1` legibles en `[0, 16·sp + 32)` floats; `w` con 32·16
    /// pesos empacados y `b` con 16; `out` escribible en `[0, 32·sp)`.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn conv2_base(r0: *const f32, r1: *const f32, sp: usize, m: usize, w: *const f32, b: *const f32, out: *mut f32) {
        conv2x2::<8, 16, 1>(r0, r1, sp, m, w, b, out)
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use crate::{Activacion, Geom, Params, c16_a_nchw, referencia::conv_nchw};

    fn alea(n: usize, semilla: u64, escala: f32) -> Vec<f32> {
        let mut s = semilla.wrapping_mul(0x9E3779B97F4A7C15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * escala
            })
            .collect()
    }

    fn referencia(h: usize, w: usize, x: &[f32], p: &[Vec<f32>]) -> Vec<f32> {
        let par = |act, w: &Vec<f32>, b: &Vec<f32>| Params { pesos: w.clone(), sesgo: Some(b.clone()), escala: None, desplazamiento: None, activacion: act, residual_antes: false };
        let g = |cin, cout, k, s, pt, pl, pb, pr| Geom { cin, cout, kh: k, kw: k, sh: s, sw: s, pt, pl, pb, pr };
        let r0 = conv_nchw(&g(3, 16, 3, 2, 1, 1, 1, 1), 1, &par(Activacion::Relu, &p[0], &p[1]), h, w, x, None).unwrap();
        let (h2, w2) = (h / 2, w / 2);
        let r1 = conv_nchw(&g(16, 8, 2, 1, 0, 0, 1, 1), 1, &par(Activacion::Relu, &p[2], &p[3]), h2, w2, &r0, None).unwrap();
        let r2 = conv_nchw(&g(8, 16, 2, 1, 0, 0, 1, 1), 1, &par(Activacion::Relu, &p[4], &p[5]), h2, w2, &r1, None).unwrap();
        let mut cat = vec![0.0f32; 32 * h2 * w2];
        for c in 0..16 {
            for y in 0..h2 {
                for xx in 0..w2 {
                    let mut v = f32::NEG_INFINITY;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            if y + dy < h2 && xx + dx < w2 {
                                v = v.max(r0[(c * h2 + y + dy) * w2 + xx + dx]);
                            }
                        }
                    }
                    cat[(c * h2 + y) * w2 + xx] = v;
                }
            }
        }
        cat[16 * h2 * w2..].copy_from_slice(&r2);
        conv_nchw(&g(32, 16, 3, 2, 1, 1, 1, 1), 1, &par(Activacion::Relu, &p[6], &p[7]), h2, w2, &cat, None).unwrap()
    }

    #[test]
    fn frente_estado_sucio_da_los_mismos_bits() {
        if !hay_avx512() {
            return;
        }
        for (k, &(h, w)) in [(96usize, 160usize), (128, 232), (160, 288)].iter().enumerate() {
            let x = alea(3 * h * w, 70 + k as u64, 1.5);
            let otra = alea(3 * h * w, 170 + k as u64, 2.5);
            let p = vec![alea(16 * 27, 1, 0.3), alea(16, 2, 0.2), alea(8 * 64, 3, 0.15), alea(8, 4, 0.2), alea(16 * 32, 5, 0.2), alea(16, 6, 0.2), alea(16 * 288, 7, 0.08), alea(16, 8, 0.2)];
            let f = Frente::nuevo(h, w, &p[0], &p[1], &p[2], &p[3], &p[4], &p[5], &p[6], &p[7]).unwrap();
            let (h4, w4) = (h / 4, w / 4);
            let mut completo = vec![0.0f32; h4 * w4 * 16];
            f.filas(&mut f.estado(), &x, 0, h4, &mut completo).unwrap();
            let mut sucio = f.estado();
            let mut d0 = vec![0.0f32; h4 * w4 * 16];
            f.filas(&mut sucio, &otra, 0, h4, &mut d0).unwrap();
            for (a, b) in [(0usize, h4 / 3), (h4 / 3, h4), (h4 / 2, h4 - 1)] {
                sucio.reiniciar();
                let mut d = vec![0.0f32; (b - a) * w4 * 16];
                f.filas(&mut sucio, &x, a, b, &mut d).unwrap();
                assert_eq!(&d[..], &completo[a * w4 * 16..b * w4 * 16], "{h}x{w} banda {a}..{b} con estado sucio");
            }
        }
    }

    #[test]
    fn frente_igual_a_la_referencia() {
        for isa in crate::isas_disponibles().into_iter().filter(|i| *i >= crate::Isa::Avx2) {
            crate::con_isa(isa, cuerpo_frente);
        }
    }

    fn cuerpo_frente() {
        for (k, &(h, w)) in [(32usize, 64usize), (64, 96), (96, 160), (128, 232), (48, 40), (160, 288)].iter().enumerate() {
            let x = alea(3 * h * w, 7 + k as u64, 1.5);
            let p = vec![alea(16 * 27, 1, 0.3), alea(16, 2, 0.2), alea(8 * 64, 3, 0.15), alea(8, 4, 0.2), alea(16 * 32, 5, 0.2), alea(16, 6, 0.2), alea(16 * 288, 7, 0.08), alea(16, 8, 0.2)];
            let refe = referencia(h, w, &x, &p);
            let f = Frente::nuevo(h, w, &p[0], &p[1], &p[2], &p[3], &p[4], &p[5], &p[6], &p[7]).unwrap();
            let (h4, w4) = (h / 4, w / 4);
            let mut dst = vec![0.0f32; h4 * w4 * 16];
            let mut st = f.estado();
            // por trozos irregulares, como las franjas
            let mut r = 0;
            let tr = [1usize, 3, 2, 5, 7];
            let mut i = 0;
            while r < h4 {
                let r1 = (r + tr[i % tr.len()]).min(h4);
                f.filas(&mut st, &x, r, r1, &mut dst[r * w4 * 16..r1 * w4 * 16]).unwrap();
                r = r1;
                i += 1;
            }
            let mut nchw = vec![0.0f32; 16 * h4 * w4];
            c16_a_nchw(&dst, 16, h4, w4, &mut nchw).unwrap();
            let rms = (refe.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / refe.len() as f64).sqrt();
            let mut peor = 0.0f64;
            for (a, b) in refe.iter().zip(&nchw) {
                peor = peor.max((*a as f64 - *b as f64).abs() / (a.abs() as f64 + rms));
            }
            assert!(peor < 1e-5, "{h}x{w}: error relativo {peor:e}");
            // banda que arranca a mitad de imagen (calentamiento propio)
            if h4 >= 8 {
                let mut st = f.estado();
                let (a, b) = (h4 / 2, h4);
                let mut d2 = vec![0.0f32; (b - a) * w4 * 16];
                f.filas(&mut st, &x, a, b, &mut d2).unwrap();
                assert_eq!(&d2[..], &dst[a * w4 * 16..b * w4 * 16], "banda a mitad de imagen {h}x{w}");
            }
        }
    }
}
