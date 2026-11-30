//! Camino AVX2+FMA de los kernels del rec (V = 2 ymm). Mismas firmas internas que los AVX-512; las máscaras de cola
//! son comparaciones de enteros y las sumas horizontales usan el mismo orden de mariposa.
#![allow(unsafe_op_in_unsafe_fn, clippy::too_many_arguments, clippy::needless_range_loop)]
use super::B;
use rutinas::avx2::*;
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn afin_avx2(buf: *mut f32, nb: usize, hw: usize, a: *const f32, bb: *const f32) {
    for b in 0..nb {
        let (av, bv) = (v_loadu_ps(a.add(b * B)), v_loadu_ps(bb.add(b * B)));
        let p0 = buf.add(b * hw * B);
        let mut p = 0;
        while p + 4 <= hw {
            let x0 = v_loadu_ps(p0.add(p * B));
            let x1 = v_loadu_ps(p0.add((p + 1) * B));
            let x2 = v_loadu_ps(p0.add((p + 2) * B));
            let x3 = v_loadu_ps(p0.add((p + 3) * B));
            v_storeu_ps(p0.add(p * B), v_fmadd_ps(x0, av, bv));
            v_storeu_ps(p0.add((p + 1) * B), v_fmadd_ps(x1, av, bv));
            v_storeu_ps(p0.add((p + 2) * B), v_fmadd_ps(x2, av, bv));
            v_storeu_ps(p0.add((p + 3) * B), v_fmadd_ps(x3, av, bv));
            p += 4;
        }
        while p < hw {
            v_storeu_ps(p0.add(p * B), v_fmadd_ps(v_loadu_ps(p0.add(p * B)), av, bv));
            p += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn swish_avx2(p: *mut f32, n: usize) {
    let uno = v_set1_ps(1.0);
    let cero = v_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let x = v_loadu_ps(p.add(i));
        let e = exp_v2(v_sub_ps(cero, x));
        v_storeu_ps(p.add(i), v_div_ps(x, v_add_ps(uno, e)));
        i += 16;
    }
    while i < n {
        let v = *p.add(i) as f64;
        *p.add(i) = (v / (1.0 + (-v).exp())) as f32;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn gap_avx2(e: *const f32, nb: usize, hw: usize, s: *mut f32) {
    let n = v_set1_ps(hw as f32);
    for b in 0..nb {
        let p0 = e.add(b * hw * B);
        let (mut a0, mut a1, mut a2, mut a3) = (v_setzero_ps(), v_setzero_ps(), v_setzero_ps(), v_setzero_ps());
        let mut p = 0;
        while p + 4 <= hw {
            a0 = v_add_ps(a0, v_loadu_ps(p0.add(p * B)));
            a1 = v_add_ps(a1, v_loadu_ps(p0.add((p + 1) * B)));
            a2 = v_add_ps(a2, v_loadu_ps(p0.add((p + 2) * B)));
            a3 = v_add_ps(a3, v_loadu_ps(p0.add((p + 3) * B)));
            p += 4;
        }
        while p < hw {
            a0 = v_add_ps(a0, v_loadu_ps(p0.add(p * B)));
            p += 1;
        }
        let t = v_add_ps(v_add_ps(a0, a1), v_add_ps(a2, a3));
        v_storeu_ps(s.add(b * B), v_div_ps(t, n));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn avgpool_avx2(e: *const f32, nb: usize, h: usize, w: usize, kh: usize, kw: usize, sh: usize, sw: usize, oh: usize, ow: usize, s: *mut f32) {
    let n = v_set1_ps((kh * kw) as f32);
    for b in 0..nb {
        for oy in 0..oh {
            for ox in 0..ow {
                let mut acc = v_setzero_ps();
                for dy in 0..kh {
                    for dx in 0..kw {
                        acc = v_add_ps(acc, v_loadu_ps(e.add(((b * h + oy * sh + dy) * w + ox * sw + dx) * B)));
                    }
                }
                v_storeu_ps(s.add(((b * oh + oy) * ow + ox) * B), v_div_ps(acc, n));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn layernorm_avx2(e: *const f32, s: *mut f32, nb: usize, t: usize, c: usize, g: *const f32, be: *const f32, eps: f32) {
    let ult = v_prefijo(c - (nb - 1) * B);
    let cn = v_set1_ps(c as f32);
    let epsv = v_set1_ps(eps);
    for tok in 0..t {
        let mut acc = v_setzero_ps();
        for b in 0..nb {
            let v = v_loadu_ps(e.add((b * t + tok) * B));
            let v = if b + 1 == nb { v_maskz(ult, v) } else { v };
            acc = v_add_ps(acc, v);
        }
        let media = v_div_ps(v_suma_h(acc), cn);
        let mut acc2 = v_setzero_ps();
        for b in 0..nb {
            let v = v_loadu_ps(e.add((b * t + tok) * B));
            let mut d = v_sub_ps(v, media);
            if b + 1 == nb {
                d = v_maskz(ult, d);
            }
            acc2 = v_fmadd_ps(d, d, acc2);
        }
        let var = v_div_ps(v_suma_h(acc2), cn);
        let den = v_sqrt_ps(v_add_ps(var, epsv));
        for b in 0..nb {
            let v = v_loadu_ps(e.add((b * t + tok) * B));
            let mut d = v_sub_ps(v, media);
            if b + 1 == nb {
                d = v_maskz(ult, d);
            }
            let y = v_fmadd_ps(v_div_ps(d, den), v_loadu_ps(g.add(b * B)), v_loadu_ps(be.add(b * B)));
            let y = if b + 1 == nb { v_maskz(ult, y) } else { y };
            v_storeu_ps(s.add((b * t + tok) * B), y);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn atencion_avx2(qkv: *const f32, sal: *mut f32, t: usize, heads: usize, dim: usize, escala: f32, aux: *mut f32) {
    let tp = t.div_ceil(B) * B;
    let nj = tp / B;
    let kt = aux;
    let sc = aux.add(16 * tp);
    let esc = v_set1_ps(escala);
    let menos_inf = v_set1_ps(f32::NEG_INFINITY);
    for h in 0..heads {
        let q = qkv.add(h * t * B);
        let k = qkv.add((heads + h) * t * B);
        let v = qkv.add((2 * heads + h) * t * B);
        // K traspuesta [16][tp], con ceros en las columnas que pasan de t
        for d in 0..B {
            for j in 0..t {
                *kt.add(d * tp + j) = if d < dim { *k.add(j * B + d) } else { 0.0 };
            }
            for j in t..tp {
                *kt.add(d * tp + j) = 0.0;
            }
        }
        let mut i0 = 0;
        while i0 < t {
            let filas = (t - i0).min(4);
            // puntuaciones de 4 filas
            for jb in 0..nj {
                let mut a = [v_setzero_ps(); 4];
                for d in 0..dim {
                    let kv = v_loadu_ps(kt.add(d * tp + jb * B));
                    for r in 0..4 {
                        let fila = i0 + r.min(filas - 1);
                        a[r] = v_fmadd_ps(v_set1_ps(*q.add(fila * B + d)), kv, a[r]);
                    }
                }
                for r in 0..4 {
                    v_storeu_ps(sc.add(r * tp + jb * B), v_mul_ps(a[r], esc));
                }
            }
            // softmax por fila
            for r in 0..filas {
                let fila = sc.add(r * tp);
                let mut m = menos_inf;
                for jb in 0..nj {
                    let mut x = v_loadu_ps(fila.add(jb * B));
                    if (jb + 1) * B > t {
                        x = v_select(v_prefijo(t - jb * B), x, menos_inf);
                    }
                    m = v_max_ps(m, x);
                }
                let m = v_max_h(m);
                let mut z = v_setzero_ps();
                for jb in 0..nj {
                    let x = v_loadu_ps(fila.add(jb * B));
                    let mut e = exp_v2(v_sub_ps(x, m));
                    if (jb + 1) * B > t {
                        e = v_maskz(v_prefijo(t - jb * B), e);
                    }
                    v_storeu_ps(fila.add(jb * B), e);
                    z = v_add_ps(z, e);
                }
                let z = v_suma_h(z);
                for jb in 0..nj {
                    v_storeu_ps(fila.add(jb * B), v_div_ps(v_loadu_ps(fila.add(jb * B)), z));
                }
            }
            // P·V: 4 filas × 2 acumuladores
            let mut a = [v_setzero_ps(); 4];
            for j in 0..t {
                let vv = v_loadu_ps(v.add(j * B));
                for r in 0..4 {
                    a[r] = v_fmadd_ps(v_set1_ps(*sc.add(r * tp + j)), vv, a[r]);
                }
            }
            for r in 0..filas {
                v_storeu_ps(sal.add((h * t + i0 + r) * B), a[r]);
            }
            i0 += 4;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn softmax_avx2(e: *const f32, s: *mut f32, nb: usize, t: usize, v: usize, tmp: *mut f32) {
    let ult = v_prefijo(v - (nb - 1) * B);
    let menos_inf = v_set1_ps(f32::NEG_INFINITY);
    for tok in 0..t {
        let mut m = menos_inf;
        for b in 0..nb {
            let mut x = v_loadu_ps(e.add((b * t + tok) * B));
            if b + 1 == nb {
                x = v_select(ult, x, menos_inf);
            }
            m = v_max_ps(m, x);
        }
        let m = v_max_h(m);
        let mut z = v_setzero_ps();
        for b in 0..nb {
            let mut ex = exp_v2(v_sub_ps(v_loadu_ps(e.add((b * t + tok) * B)), m));
            if b + 1 == nb {
                ex = v_maskz(ult, ex);
            }
            v_storeu_ps(tmp.add(b * B), ex);
            z = v_add_ps(z, ex);
        }
        let z = v_suma_h(z);
        let fila = s.add(tok * v);
        for b in 0..nb {
            let y = v_div_ps(v_loadu_ps(tmp.add(b * B)), z);
            if b + 1 == nb {
                v_maskstore(fila.add(b * B), ult, y);
            } else {
                v_storeu_ps(fila.add(b * B), y);
            }
        }
    }
}

