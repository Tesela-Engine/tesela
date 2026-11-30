//! Camino AVX2+FMA del frente del det (ver `frente.rs`): misma geometría de anillos y planos desintercalados.
#![allow(unsafe_op_in_unsafe_fn, clippy::too_many_arguments, clippy::needless_range_loop)]
use super::*;

#[cfg(target_arch = "x86_64")]
impl Frente {
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn filas_avx2(&self, st: &mut EstadoFrente, x: Fuente<'_>, o0: usize, o1: usize, dst: &mut [f32]) {
        for r in o0..o1 {
            self.asegura_cat2(st, x, (2 * r + 2).min(self.h2));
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
            conv3_2(filas, sp, self.m, self.w3.as_ptr(), self.b3.as_ptr(), out);
            st.t[3] += t0.elapsed().as_secs_f64();
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn asegura_cat2(&self, st: &mut EstadoFrente, x: Fuente<'_>, hasta: usize) {
        let sp = self.sp;
        while st.hi[3] < hasta {
            let y = st.hi[3];
            self.asegura_r02(st, x, (y + 3).min(self.h2));
            self.asegura_r12(st, x, (y + 2).min(self.h2));
            let t0 = std::time::Instant::now();
            let (f0, f1) = (32 * sp, 16 * sp);
            let r0a = st.r0.as_ptr().add((y % CAP) * f0);
            let r0b = if y + 1 < self.h2 { st.r0.as_ptr().add(((y + 1) % CAP) * f0) } else { st.cero.as_ptr() };
            let r1a = st.r1.as_ptr().add((y % CAP) * f1);
            let r1b = if y + 1 < self.h2 { st.r1.as_ptr().add(((y + 1) % CAP) * f1) } else { st.cero.as_ptr() };
            let cat = st.cat.as_mut_ptr().add((y % CAP) * 64 * sp);
            maxpool_2(r0a, r0b, sp, self.m, cat);
            conv2x2_2::<8, 16>(r1a, r1b, sp, self.m, self.w2.as_ptr(), self.b2.as_ptr(), cat.add(32 * sp));
            st.t[2] += t0.elapsed().as_secs_f64();
            st.hi[3] += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn asegura_r12(&self, st: &mut EstadoFrente, x: Fuente<'_>, hasta: usize) {
        let sp = self.sp;
        while st.hi[2] < hasta {
            let z = st.hi[2];
            self.asegura_r02(st, x, (z + 2).min(self.h2));
            let t0 = std::time::Instant::now();
            let f0 = 32 * sp;
            let a = st.r0.as_ptr().add((z % CAP) * f0);
            let b = if z + 1 < self.h2 { st.r0.as_ptr().add(((z + 1) % CAP) * f0) } else { st.cero.as_ptr() };
            conv2x2_2::<16, 8>(a, b, sp, self.m, self.w1.as_ptr(), self.b1.as_ptr(), st.r1.as_mut_ptr().add((z % CAP) * 16 * sp));
            st.t[2] += t0.elapsed().as_secs_f64();
            st.hi[2] += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn asegura_r02(&self, st: &mut EstadoFrente, x: Fuente<'_>, hasta: usize) {
        let sp = self.sp;
        while st.hi[1] < hasta {
            let z = st.hi[1];
            self.asegura_img2(st, x, (2 * z + 2).min(self.h));
            let t0 = std::time::Instant::now();
            let mut filas = [st.cero.as_ptr(); 3];
            for ky in 0..3 {
                let y = (2 * z + ky) as isize - 1;
                if y >= 0 && (y as usize) < self.h {
                    filas[ky] = st.img.as_ptr().add((y as usize % CAP) * 12 * sp);
                }
            }
            conv0_2(filas, sp, self.m, self.w0.as_ptr(), self.b0.as_ptr(), st.r0.as_mut_ptr().add((z % CAP) * 32 * sp));
            st.t[1] += t0.elapsed().as_secs_f64();
            st.hi[1] += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn asegura_img2(&self, st: &mut EstadoFrente, x: Fuente<'_>, hasta: usize) {
        let sp = self.sp;
        while st.hi[0] < hasta {
            let y = st.hi[0];
            let t0 = std::time::Instant::now();
            for c in 0..3 {
                let base = st.img.as_mut_ptr().add((y % CAP) * 12 * sp + c * 4 * sp + PADL);
                match x {
                    Fuente::F32(x) => {
                        let src = &x[(c * self.h + y) * self.w..(c * self.h + y + 1) * self.w];
                        desintercala4_2(src.as_ptr(), self.m, sp, base);
                    }
                    Fuente::U8 { img, media, desv } => {
                        let fila = &img[y * self.w * 3..];
                        desintercala4_u8_2(fila, y + 1 == self.h, c, media[c], desv[c], self.m, sp, base);
                    }
                    Fuente::Gris { img, media, desv } => {
                        let fila = &img[y * self.w..];
                        desintercala4_gris_2(fila, y + 1 == self.h, media[c], desv[c], self.m, sp, base);
                    }
                }
            }
            st.t[0] += t0.elapsed().as_secs_f64();
            st.hi[0] += 1;
        }
    }
}

/// Camino AVX2+FMA del frente: los mismos planos desintercalados, con 8 píxeles por ymm y los canales de salida de 8 en 8
/// (16 ymm no alcanzan para 16 acumuladores más los datos).
/// Los núcleos de este archivo cumplen el contrato de los de `frente.rs` (ver `conv0`) con AVX2+FMA; sus vectores de 8
/// leen como mucho 9 floats más allá de `PADL + m0`, dentro del plano.
const NC: usize = 8;

#[inline(always)]
unsafe fn mask8(rem: usize) -> __m256i {
    _mm256_cmpgt_epi32(_mm256_set1_epi32(rem as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn desintercala4_u8_2(fila: &[u8], ultima: bool, c: usize, media: f32, desv: f32, m: usize, sp: usize, base: *mut f32) {
    let (k255, mu, de) = (_mm256_set1_ps(255.0), _mm256_set1_ps(media), _mm256_set1_ps(desv));
    let mut m0 = 0;
    while m0 < m {
        let rem = m - m0;
        if rem >= 8 && !ultima {
            for q in 0..4usize {
                // píxeles 4(m0+k)+q, k < 8
                let idx: [i32; 8] = core::array::from_fn(|k| (((4 * (m0 + k) + q) * 3) + c) as i32);
                let iv = _mm256_loadu_si256(idx.as_ptr() as *const __m256i);
                entorno::saneado::gather4(fila.as_ptr(), &idx); // ASan no ve el `gather` de x86
                let g = _mm256_i32gather_epi32::<1>(fila.as_ptr() as *const i32, iv);
                let v = _mm256_cvtepi32_ps(_mm256_and_si256(g, _mm256_set1_epi32(0xFF)));
                let r = _mm256_div_ps(_mm256_sub_ps(_mm256_div_ps(v, k255), mu), de);
                _mm256_storeu_ps(base.add(q * sp + m0), r);
            }
            m0 += 8;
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

#[target_feature(enable = "avx2,fma")]
unsafe fn desintercala4_gris_2(fila: &[u8], ultima: bool, media: f32, desv: f32, m: usize, sp: usize, base: *mut f32) {
    let (k255, mu, de) = (_mm256_set1_ps(255.0), _mm256_set1_ps(media), _mm256_set1_ps(desv));
    let mut m0 = 0;
    while m0 < m {
        let rem = m - m0;
        if rem >= 8 && !ultima {
            for q in 0..4usize {
                // píxeles 4(m0+k)+q, k < 8
                let idx: [i32; 8] = core::array::from_fn(|k| (4 * (m0 + k) + q) as i32);
                let iv = _mm256_loadu_si256(idx.as_ptr() as *const __m256i);
                entorno::saneado::gather4(fila.as_ptr(), &idx); // ASan no ve el `gather` de x86
                let g = _mm256_i32gather_epi32::<1>(fila.as_ptr() as *const i32, iv);
                let v = _mm256_cvtepi32_ps(_mm256_and_si256(g, _mm256_set1_epi32(0xFF)));
                let r = _mm256_div_ps(_mm256_sub_ps(_mm256_div_ps(v, k255), mu), de);
                _mm256_storeu_ps(base.add(q * sp + m0), r);
            }
            m0 += 8;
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

/// `src[4m+q]` -> `base + q·sp + m`, m < M.
#[target_feature(enable = "avx2,fma")]
unsafe fn desintercala4_2(src: *const f32, m: usize, sp: usize, base: *mut f32) {
    for k in 0..m {
        for q in 0..4 {
            *base.add(q * sp + k) = *src.add(4 * k + q);
        }
    }
}

/// Conv.0: 3x3 paso 2, 3 -> 16, desde 3 filas de imagen desintercaladas `[c][q][sp]`.
#[target_feature(enable = "avx2,fma")]
unsafe fn conv0_2(img: [*const f32; 3], sp: usize, m: usize, w: *const f32, b: *const f32, out: *mut f32) {
    let zero = _mm256_setzero_ps();
    for po in 0..2usize {
        let mut m0 = 0;
        while m0 < m {
            let mk = mask8(m - m0);
            for c0 in (0..16).step_by(NC) {
                let mut acc = [zero; NC];
                for ky in 0..3 {
                    for kx in 0..3usize {
                        let d = (2 * po + kx) as isize - 1;
                        let (q, sh) = (d.rem_euclid(4) as usize, d.div_euclid(4));
                        for c in 0..3 {
                            let xv = _mm256_loadu_ps(img[ky].offset(((c * 4 + q) * sp + PADL + m0) as isize + sh));
                            let k = (ky * 3 + kx) * 3 + c;
                            for co in 0..NC {
                                acc[co] = _mm256_fmadd_ps(xv, _mm256_set1_ps(*w.add(k * 16 + c0 + co)), acc[co]);
                            }
                        }
                    }
                }
                for co in 0..NC {
                    let v = _mm256_max_ps(_mm256_add_ps(acc[co], _mm256_set1_ps(*b.add(c0 + co))), zero);
                    _mm256_maskstore_ps(out.add(((c0 + co) * 2 + po) * sp + PADL + m0), mk, v);
                }
            }
            m0 += 8;
        }
    }
}

/// Convolución 2x2 paso 1 (relleno derecha/abajo) sobre planos por paridad: `CI` canales -> `CO`.
#[target_feature(enable = "avx2,fma")]
unsafe fn conv2x2_2<const CI: usize, const CO: usize>(r0: *const f32, r1: *const f32, sp: usize, m: usize, w: *const f32, b: *const f32, out: *mut f32) {
    let zero = _mm256_setzero_ps();
    let filas = [r0, r1];
    for po in 0..2usize {
        let mut m0 = 0;
        while m0 < m {
            let mk = mask8(m - m0);
            for c0 in (0..CO).step_by(NC) {
                let mut acc = [zero; NC];
                for ky in 0..2 {
                    for kx in 0..2usize {
                        let (ps, off) = ((po + kx) & 1, (po + kx) >> 1);
                        for ci in 0..CI {
                            let xv = _mm256_loadu_ps(filas[ky].add((ci * 2 + ps) * sp + PADL + m0 + off));
                            let k = ((ky * 2 + kx) * CI + ci) * CO + c0;
                            for co in 0..NC {
                                acc[co] = _mm256_fmadd_ps(xv, _mm256_set1_ps(*w.add(k + co)), acc[co]);
                            }
                        }
                    }
                }
                for co in 0..NC {
                    let r = _mm256_max_ps(_mm256_add_ps(acc[co], _mm256_set1_ps(*b.add(c0 + co))), zero);
                    _mm256_maskstore_ps(out.add(((c0 + co) * 2 + po) * sp + PADL + m0), mk, r);
                }
            }
            m0 += 8;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn maxpool_2(ra: *const f32, rb: *const f32, sp: usize, m: usize, out: *mut f32) {
    for c in 0..16 {
        let (pe_a, po_a) = (ra.add((c * 2) * sp + PADL), ra.add((c * 2 + 1) * sp + PADL));
        let (pe_b, po_b) = (rb.add((c * 2) * sp + PADL), rb.add((c * 2 + 1) * sp + PADL));
        let mut m0 = 0;
        while m0 < m {
            let mk = mask8(m - m0);
            let e = _mm256_max_ps(_mm256_loadu_ps(pe_a.add(m0)), _mm256_loadu_ps(pe_b.add(m0)));
            let o = _mm256_max_ps(_mm256_loadu_ps(po_a.add(m0)), _mm256_loadu_ps(po_b.add(m0)));
            let e1 = _mm256_max_ps(_mm256_loadu_ps(pe_a.add(m0 + 1)), _mm256_loadu_ps(pe_b.add(m0 + 1)));
            _mm256_maskstore_ps(out.add((c * 2) * sp + PADL + m0), mk, _mm256_max_ps(e, o));
            _mm256_maskstore_ps(out.add((c * 2 + 1) * sp + PADL + m0), mk, _mm256_max_ps(o, e1));
            m0 += 8;
        }
    }
}

/// Transposición 8x8: filas `r[i]` (carril = píxel) -> `r[p]` (carril = canal).
#[target_feature(enable = "avx2,fma")]
unsafe fn transpone8(r: &mut [__m256; 8]) {
    let t0 = _mm256_unpacklo_ps(r[0], r[1]);
    let t1 = _mm256_unpackhi_ps(r[0], r[1]);
    let t2 = _mm256_unpacklo_ps(r[2], r[3]);
    let t3 = _mm256_unpackhi_ps(r[2], r[3]);
    let t4 = _mm256_unpacklo_ps(r[4], r[5]);
    let t5 = _mm256_unpackhi_ps(r[4], r[5]);
    let t6 = _mm256_unpacklo_ps(r[6], r[7]);
    let t7 = _mm256_unpackhi_ps(r[6], r[7]);
    let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
    let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
    let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
    let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
    let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
    let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
    let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
    let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
    r[0] = _mm256_permute2f128_ps::<0x20>(u0, u4);
    r[1] = _mm256_permute2f128_ps::<0x20>(u1, u5);
    r[2] = _mm256_permute2f128_ps::<0x20>(u2, u6);
    r[3] = _mm256_permute2f128_ps::<0x20>(u3, u7);
    r[4] = _mm256_permute2f128_ps::<0x31>(u0, u4);
    r[5] = _mm256_permute2f128_ps::<0x31>(u1, u5);
    r[6] = _mm256_permute2f128_ps::<0x31>(u2, u6);
    r[7] = _mm256_permute2f128_ps::<0x31>(u3, u7);
}

/// Conv.3: 3x3 paso 2, 32 -> 16, sobre 3 filas de `cat` (`[32][2][sp]`); sale NCHWc16 (píxel-mayor).
#[target_feature(enable = "avx2,fma")]
unsafe fn conv3_2(filas: [*const f32; 3], sp: usize, m: usize, w: *const f32, b: *const f32, out: *mut f32) {
    let zero = _mm256_setzero_ps();
    let mut m0 = 0;
    while m0 < m {
        let n = (m - m0).min(8);
        for c0 in (0..16).step_by(NC) {
            let mut acc = [zero; NC];
            for ky in 0..3 {
                for kx in 0..3usize {
                    let (ps, sh): (usize, isize) = match kx {
                        0 => (1, -1),
                        1 => (0, 0),
                        _ => (1, 0),
                    };
                    for ci in 0..32 {
                        let xv = _mm256_loadu_ps(filas[ky].offset(((ci * 2 + ps) * sp + PADL + m0) as isize + sh));
                        let k = ((ky * 3 + kx) * 32 + ci) * 16 + c0;
                        for co in 0..NC {
                            acc[co] = _mm256_fmadd_ps(xv, _mm256_set1_ps(*w.add(k + co)), acc[co]);
                        }
                    }
                }
            }
            for co in 0..NC {
                acc[co] = _mm256_max_ps(_mm256_add_ps(acc[co], _mm256_set1_ps(*b.add(c0 + co))), zero);
            }
            transpone8(&mut acc);
            for p in 0..n {
                _mm256_storeu_ps(out.add((m0 + p) * 16 + c0), acc[p]);
            }
        }
        m0 += 8;
    }
}
