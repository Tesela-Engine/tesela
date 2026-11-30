//! 1x1 con 16 canales de salida (NCHWc16) por "carriles partidos". El microkernel de ConvDensa con un solo bloque de salida
//! carga un escalar difundido por cada FMA (0.67 FMA por ciclo); aquí un `shuffle_ps` difunde el canal `4g + sel` de un
//! vector de 16 canales a su grupo de 4 carriles, de modo que cada difusión sirve a CUATRO FMAs (uno por grupo de 4 canales
//! de salida `cg`). El acumulador `acc[cg]` lleva en el carril `(g, q)` la suma parcial de los canales de entrada `4g + sel`
//! para la salida `4·cg + q`; al final una transposición de bloques de 128 bits y 3 sumas reducen los 4 grupos `g`.
#![allow(unsafe_op_in_unsafe_fn)]
use crate::{BLOQUE, Buf64, ErrorRutinas, bloques, hay_avx2, hay_avx512};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

pub struct Pw16 {
    cin: usize,
    nbi: usize,
    pesos: Vec<f32>,
    wp: Buf64,
    /// Pesos `[ci][16 salidas]` para el camino AVX2.
    wp2: Buf64,
    a: Buf64,
    b: Buf64,
    relu: bool,
}

impl Pw16 {
    /// `pesos`: `[16][cin]`; epílogo `y = (acc + sesgo)·escala` y, si `relu`, `max(y, 0)`.
    pub fn nueva(cin: usize, pesos: &[f32], sesgo: Option<&[f32]>, escala: Option<&[f32]>, relu: bool) -> Result<Pw16, ErrorRutinas> {
        if pesos.len() != crate::prod(&[16, cin]) {
            return Err(ErrorRutinas::Longitud { que: "pesos", esperada: crate::prod(&[16, cin]), recibida: pesos.len() });
        }
        let nbi = bloques(cin);
        let mut wp = vec![0.0f32; nbi * 4 * 4 * BLOQUE];
        for cb in 0..nbi {
            for sel in 0..4 {
                for cg in 0..4 {
                    for g in 0..4 {
                        for q in 0..4 {
                            let ci = cb * 16 + 4 * g + sel;
                            if ci < cin {
                                wp[((cb * 4 + sel) * 4 + cg) * BLOQUE + 4 * g + q] = pesos[(4 * cg + q) * cin + ci];
                            }
                        }
                    }
                }
            }
        }
        let mut wp2 = vec![0.0f32; nbi * BLOQUE * BLOQUE];
        for ci in 0..cin {
            for co in 0..16 {
                wp2[ci * BLOQUE + co] = pesos[co * cin + ci];
            }
        }
        let (mut a, mut b) = ([1.0f32; 16], [0.0f32; 16]);
        for c in 0..16 {
            let e = escala.map_or(1.0, |v| v[c] as f64);
            let s = sesgo.map_or(0.0, |v| v[c] as f64);
            a[c] = e as f32;
            b[c] = (s * e) as f32;
        }
        Ok(Pw16 { cin, nbi, pesos: pesos.to_vec(), wp: Buf64::desde(&wp), wp2: Buf64::desde(&wp2), a: Buf64::desde(&a), b: Buf64::desde(&b), relu })
    }

    /// `n` píxeles contiguos por bloque de entrada (los bloques de entrada están a `ent_cbs` floats); la salida son `n`
    /// vectores de 16.
    pub fn ejecutar_ventana(&self, n: usize, entrada: &[f32], ent_cbs: usize, salida: &mut [f32]) -> Result<(), ErrorRutinas> {
        let plano = crate::prod(&[n, BLOQUE]);
        let necesita = crate::prod(&[self.nbi.saturating_sub(1), ent_cbs]).saturating_add(plano);
        if ent_cbs < plano || entrada.len() < necesita {
            return Err(ErrorRutinas::Longitud { que: "entrada", esperada: necesita, recibida: entrada.len() });
        }
        if salida.len() < plano {
            return Err(ErrorRutinas::Longitud { que: "salida", esperada: plano, recibida: salida.len() });
        }
        #[cfg(target_arch = "x86_64")]
        if hay_avx512() {
            // SAFETY: AVX-512F confirmado; arriba se comprobó que cada bloque de entrada tiene `n` vectores y la
            // salida admite `n` vectores de 16.
            unsafe { self.avx(n, entrada.as_ptr(), ent_cbs, salida.as_mut_ptr()) };
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        if hay_avx2() {
            // SAFETY: AVX2+FMA confirmados; mismas comprobaciones de tamaño que arriba.
            unsafe { self.avx2(n, entrada.as_ptr(), ent_cbs, salida.as_mut_ptr()) };
            return Ok(());
        }
        let (a, b) = (self.a.como_ref(), self.b.como_ref());
        for p in 0..n {
            for co in 0..16 {
                let mut acc = 0.0f64;
                for ci in 0..self.cin {
                    acc += self.pesos[co * self.cin + ci] as f64 * entrada[(ci / 16) * ent_cbs + p * BLOQUE + ci % 16] as f64;
                }
                let y = acc as f32 * a[co] + b[co];
                salida[p * BLOQUE + co] = if self.relu { y.max(0.0) } else { y };
            }
        }
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn avx(&self, n: usize, inp: *const f32, cbs: usize, out: *mut f32) {
        let mut p = 0;
        while p + 4 <= n {
            self.micro::<4>(inp.add(p * BLOQUE), cbs, out.add(p * BLOQUE));
            p += 4;
        }
        while p < n {
            self.micro::<1>(inp.add(p * BLOQUE), cbs, out.add(p * BLOQUE));
            p += 1;
        }
    }

    /// SAFETY: `inp + cb·cbs + m·16 + (0..16)` legible para cb < nbi, m < MR; `out + m·16 + (0..16)` escribible.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    #[inline(never)]
    unsafe fn micro<const MR: usize>(&self, inp: *const f32, cbs: usize, out: *mut f32) {
        let z = _mm512_setzero_ps();
        let mut acc = [[z; MR]; 4];
        let wbase = self.wp.como_ref().as_ptr();
        for cb in 0..self.nbi {
            let ib = inp.add(cb * cbs);
            macro_rules! paso {
                ($sel:expr, $imm:expr) => {{
                    let mut bc = [z; MR];
                    for m in 0..MR {
                        let v = _mm512_loadu_ps(ib.add(m * BLOQUE));
                        bc[m] = _mm512_shuffle_ps::<$imm>(v, v);
                    }
                    for cg in 0..4 {
                        let w = _mm512_loadu_ps(wbase.add(((cb * 4 + $sel) * 4 + cg) * BLOQUE));
                        for m in 0..MR {
                            acc[cg][m] = _mm512_fmadd_ps(bc[m], w, acc[cg][m]);
                        }
                    }
                }};
            }
            paso!(0, 0x00);
            paso!(1, 0x55);
            paso!(2, 0xAA);
            paso!(3, 0xFF);
        }
        let (a, b) = (_mm512_loadu_ps(self.a.como_ref().as_ptr()), _mm512_loadu_ps(self.b.como_ref().as_ptr()));
        for m in 0..MR {
            // transposición de bloques de 128 bits 4x4 y suma de los 4 grupos g
            let (a0, a1, a2, a3) = (acc[0][m], acc[1][m], acc[2][m], acc[3][m]);
            let t0 = _mm512_shuffle_f32x4::<0x44>(a0, a1);
            let t1 = _mm512_shuffle_f32x4::<0xEE>(a0, a1);
            let t2 = _mm512_shuffle_f32x4::<0x44>(a2, a3);
            let t3 = _mm512_shuffle_f32x4::<0xEE>(a2, a3);
            let r0 = _mm512_shuffle_f32x4::<0x88>(t0, t2);
            let r1 = _mm512_shuffle_f32x4::<0xDD>(t0, t2);
            let r2 = _mm512_shuffle_f32x4::<0x88>(t1, t3);
            let r3 = _mm512_shuffle_f32x4::<0xDD>(t1, t3);
            let s = _mm512_add_ps(_mm512_add_ps(r0, r1), _mm512_add_ps(r2, r3));
            let mut y = _mm512_fmadd_ps(s, a, b);
            if self.relu {
                y = _mm512_max_ps(y, z);
            }
            _mm512_storeu_ps(out.add(m * BLOQUE), y);
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl Pw16 {
    #[target_feature(enable = "avx2,fma")]
    unsafe fn avx2(&self, n: usize, inp: *const f32, cbs: usize, out: *mut f32) {
        let mut p = 0;
        while p + 6 <= n {
            self.micro2::<6>(inp.add(p * BLOQUE), cbs, out.add(p * BLOQUE));
            p += 6;
        }
        while p + 2 <= n {
            self.micro2::<2>(inp.add(p * BLOQUE), cbs, out.add(p * BLOQUE));
            p += 2;
        }
        if p < n {
            self.micro2::<1>(inp.add(p * BLOQUE), cbs, out.add(p * BLOQUE));
        }
    }

    /// Un vector de pesos (16 salidas) por canal de entrada; MR píxeles con su escalar difundido. Orden de suma: canal
    /// de entrada ascendente, un acumulador por píxel.
    /// SAFETY: como `micro`.
    #[target_feature(enable = "avx2,fma")]
    #[inline(never)]
    unsafe fn micro2<const MR: usize>(&self, inp: *const f32, cbs: usize, out: *mut f32) {
        use crate::avx2::*;
        let mut acc = [v_setzero_ps(); MR];
        let wbase = self.wp2.como_ref().as_ptr();
        for cb in 0..self.nbi {
            let ib = inp.add(cb * cbs);
            for j in 0..BLOQUE {
                let w = v_loadu_ps(wbase.add((cb * BLOQUE + j) * BLOQUE));
                for m in 0..MR {
                    acc[m] = v_fmadd_ps(v_set1_ps(*ib.add(m * BLOQUE + j)), w, acc[m]);
                }
            }
        }
        let (a, b) = (v_loadu_ps(self.a.como_ref().as_ptr()), v_loadu_ps(self.b.como_ref().as_ptr()));
        for m in 0..MR {
            let mut y = v_fmadd_ps(acc[m], a, b);
            if self.relu {
                y = v_max_ps(y, v_setzero_ps());
            }
            v_storeu_ps(out.add(m * BLOQUE), y);
        }
    }
}
