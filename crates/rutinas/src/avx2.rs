//! Camino AVX2+FMA: un "vector" V de 16 f32 son DOS registros ymm; el resto del crate usa V con las mismas formas que
//! las rutinas AVX-512 (copias adaptadas), pero con otros tamaños de mosaico por haber 16 registros en vez de 32.
//! Las funciones `v_*` son `inline(always)` sin `target_feature`: se incrustan en la rutina que sí lo tiene.
//! Sin reducciones horizontales del hardware: el orden de suma es fijo.
//!
//! # Safety
//! Todas las `pub unsafe fn` de este módulo exigen AVX2+FMA en la CPU: solo se llaman desde una función con
//! `#[target_feature(enable = "avx2,fma")]` y después de comprobar `isa() == Isa::Avx2` (o superior). Las que reciben
//! punteros exigen además 16 f32 legibles (`v_loadu_ps`) o escribibles (`v_storeu_ps`) desde el puntero; `v_maskstore`
//! solo los carriles activos de la máscara; `cerrar` y las macros, lo que dice su documentación.
#![allow(unsafe_op_in_unsafe_fn, clippy::missing_safety_doc)]
use core::arch::x86_64::*;
use crate::epilogo::Activacion;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct V(pub __m256, pub __m256);

#[inline(always)]
pub unsafe fn v_setzero_ps() -> V {
    V(_mm256_setzero_ps(), _mm256_setzero_ps())
}
#[inline(always)]
pub unsafe fn v_set1_ps(x: f32) -> V {
    V(_mm256_set1_ps(x), _mm256_set1_ps(x))
}
#[inline(always)]
pub unsafe fn v_loadu_ps(p: *const f32) -> V {
    V(_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8)))
}
#[inline(always)]
pub unsafe fn v_storeu_ps(p: *mut f32, v: V) {
    _mm256_storeu_ps(p, v.0);
    _mm256_storeu_ps(p.add(8), v.1);
}
#[inline(always)]
pub unsafe fn v_add_ps(a: V, b: V) -> V {
    V(_mm256_add_ps(a.0, b.0), _mm256_add_ps(a.1, b.1))
}
#[inline(always)]
pub unsafe fn v_sub_ps(a: V, b: V) -> V {
    V(_mm256_sub_ps(a.0, b.0), _mm256_sub_ps(a.1, b.1))
}
#[inline(always)]
pub unsafe fn v_mul_ps(a: V, b: V) -> V {
    V(_mm256_mul_ps(a.0, b.0), _mm256_mul_ps(a.1, b.1))
}
#[inline(always)]
pub unsafe fn v_div_ps(a: V, b: V) -> V {
    V(_mm256_div_ps(a.0, b.0), _mm256_div_ps(a.1, b.1))
}
#[inline(always)]
pub unsafe fn v_max_ps(a: V, b: V) -> V {
    V(_mm256_max_ps(a.0, b.0), _mm256_max_ps(a.1, b.1))
}
#[inline(always)]
pub unsafe fn v_min_ps(a: V, b: V) -> V {
    V(_mm256_min_ps(a.0, b.0), _mm256_min_ps(a.1, b.1))
}
/// `a*b + c`
#[inline(always)]
pub unsafe fn v_fmadd_ps(a: V, b: V, c: V) -> V {
    V(_mm256_fmadd_ps(a.0, b.0, c.0), _mm256_fmadd_ps(a.1, b.1, c.1))
}
/// `c - a*b`
#[inline(always)]
pub unsafe fn v_fnmadd_ps(a: V, b: V, c: V) -> V {
    V(_mm256_fnmadd_ps(a.0, b.0, c.0), _mm256_fnmadd_ps(a.1, b.1, c.1))
}

#[inline(always)]
pub unsafe fn v_sqrt_ps(a: V) -> V {
    V(_mm256_sqrt_ps(a.0), _mm256_sqrt_ps(a.1))
}
#[inline(always)]
pub unsafe fn v_and_ps(a: V, b: V) -> V {
    V(_mm256_and_ps(a.0, b.0), _mm256_and_ps(a.1, b.1))
}
/// Máscara de los `n` primeros carriles (0..=16): bits todos a 1 en los activos.
#[inline(always)]
pub unsafe fn v_prefijo(n: usize) -> V {
    let n = _mm256_set1_epi32(n as i32);
    let lo = _mm256_cmpgt_epi32(n, _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    let hi = _mm256_cmpgt_epi32(n, _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15));
    V(_mm256_castsi256_ps(lo), _mm256_castsi256_ps(hi))
}
/// Carriles de `a` donde la máscara está activa; ceros en los demás.
#[inline(always)]
pub unsafe fn v_maskz(m: V, a: V) -> V {
    v_and_ps(m, a)
}
/// `m` activo -> `a`; si no `b`.
#[inline(always)]
pub unsafe fn v_select(m: V, a: V, b: V) -> V {
    V(_mm256_blendv_ps(b.0, a.0, m.0), _mm256_blendv_ps(b.1, a.1, m.1))
}
/// Guarda solo los carriles activos (los inactivos no se tocan ni fallan). `p + 8` puede quedar fuera del objeto
/// cuando la mitad alta está inactiva: por eso `wrapping_add`, que no exige que el puntero esté dentro.
#[inline(always)]
pub unsafe fn v_maskstore(p: *mut f32, m: V, v: V) {
    _mm256_maskstore_ps(p, _mm256_castps_si256(m.0), v.0);
    _mm256_maskstore_ps(p.wrapping_add(8), _mm256_castps_si256(m.1), v.1);
}
/// Suma de los 16 carriles en orden fijo (mariposa 8-4-2-1); el resultado queda en todos los carriles.
#[inline(always)]
pub unsafe fn v_suma_h(v: V) -> V {
    let s = _mm256_add_ps(v.0, v.1);
    let s = _mm256_add_ps(s, _mm256_permute2f128_ps::<0x01>(s, s));
    let s = _mm256_add_ps(s, _mm256_permute_ps::<0x4E>(s));
    let s = _mm256_add_ps(s, _mm256_permute_ps::<0xB1>(s));
    V(s, s)
}
#[inline(always)]
pub unsafe fn v_max_h(v: V) -> V {
    let s = _mm256_max_ps(v.0, v.1);
    let s = _mm256_max_ps(s, _mm256_permute2f128_ps::<0x01>(s, s));
    let s = _mm256_max_ps(s, _mm256_permute_ps::<0x4E>(s));
    let s = _mm256_max_ps(s, _mm256_permute_ps::<0xB1>(s));
    V(s, s)
}

#[inline(always)]
unsafe fn exp8(x: __m256) -> __m256 {
    let x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0)), _mm256_set1_ps(88.0));
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)));
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_145_75), x);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.428_606_8e-6), r);
    let mut y = _mm256_set1_ps(1.0 / 5040.0);
    for c in [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(c));
    }
    // 2^n por los bits del exponente (n en [-126, 127] tras la cota de x)
    let e = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)));
    _mm256_mul_ps(y, _mm256_castsi256_ps(e))
}

/// exp f32 con la misma aproximación y el mismo orden de operaciones que `epilogo::exp_v` (Cody-Waite + Taylor 7);
/// la potencia de 2 se arma con los bits del exponente en vez de `scalef`.
#[inline(always)]
pub unsafe fn exp_v2(x: V) -> V {
    V(exp8(x.0), exp8(x.1))
}

#[inline(always)]
unsafe fn erf8(x: __m256) -> __m256 {
    const AL: [f32; 7] = [
        -2.726_142_2e-10, 2.770_681_4e-8, -2.101_024e-6, -5.692_506_4e-5, -7.349_906e-4, -2.954_599_8e-3, -1.609_603_3e-2,
    ];
    const BE: [f32; 5] = [-1.456_607_2e-5, -2.133_740_6e-4, -1.682_827e-3, -7.373_329e-3, -1.426_473_9e-2];
    let x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-4.0)), _mm256_set1_ps(4.0));
    let x2 = _mm256_mul_ps(x, x);
    let mut p = _mm256_set1_ps(AL[0]);
    for c in &AL[1..] {
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(*c));
    }
    let mut q = _mm256_set1_ps(BE[0]);
    for c in &BE[1..] {
        q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(*c));
    }
    _mm256_div_ps(_mm256_mul_ps(x, p), q)
}

#[inline(always)]
pub unsafe fn erf_v(x: V) -> V {
    V(erf8(x.0), erf8(x.1))
}

#[inline(always)]
pub unsafe fn swish_v(x: V) -> V {
    let e = exp_v2(v_sub_ps(v_setzero_ps(), x));
    v_div_ps(x, v_add_ps(v_set1_ps(1.0), e))
}

#[inline(always)]
unsafe fn gelu8(y: __m256) -> __m256 {
    const AP: [f32; 7] = [
        -1.505_994_981e-12, 3.061_199_350e-10, -4.642_651_064e-8, -2.515_756_250e-6, -6.496_460_264e-5, -5.223_043_845e-4, -5.690_807_011e-3,
    ];
    const BQ: [f32; 5] = [-9.103_795_264e-7, -2.667_175_795e-5, -4.207_067_541e-4, -3.686_664_393e-3, -1.426_473_912e-2];
    let yc = _mm256_min_ps(_mm256_max_ps(y, _mm256_set1_ps(-5.656_854)), _mm256_set1_ps(5.656_854));
    let t = _mm256_mul_ps(yc, yc);
    let mut p = _mm256_set1_ps(AP[0]);
    for c in &AP[1..] {
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(*c));
    }
    let mut q = _mm256_set1_ps(BQ[0]);
    for c in &BQ[1..] {
        q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(*c));
    }
    let medio_erf = _mm256_div_ps(_mm256_mul_ps(yc, p), q);
    _mm256_fmadd_ps(y, medio_erf, _mm256_mul_ps(y, _mm256_set1_ps(0.5)))
}

/// GELU exacta: mismas constantes plegadas que `epilogo::gelu_v`.
#[inline(always)]
pub unsafe fn gelu_v(y: V) -> V {
    V(gelu8(y.0), gelu8(y.1))
}

#[inline(always)]
pub unsafe fn act_v(act: Activacion, y: V) -> V {
    match act {
        Activacion::Ninguna => y,
        Activacion::Relu => v_max_ps(y, v_setzero_ps()),
        Activacion::HardSwish => {
            let t = v_fmadd_ps(y, v_set1_ps(1.0 / 6.0), v_set1_ps(0.5));
            let t = v_min_ps(v_max_ps(t, v_setzero_ps()), v_set1_ps(1.0));
            v_mul_ps(y, t)
        }
        Activacion::HardSigmoid { alfa, beta } => {
            let t = v_fmadd_ps(y, v_set1_ps(alfa), v_set1_ps(beta));
            v_min_ps(v_max_ps(t, v_setzero_ps()), v_set1_ps(1.0))
        }
        Activacion::Gelu => gelu_v(y),
        Activacion::Swish => swish_v(y),
        Activacion::Acotar { min, max } => v_min_ps(v_max_ps(y, v_set1_ps(min)), v_set1_ps(max)),
    }
}

/// Cierra un acumulador: afín, residual, activación y almacenamiento.
/// SAFETY: AVX2+FMA presentes; `dst` válido para escribir 16 f32; `res` nulo o válido para leer 16 f32.
#[inline(always)]
pub unsafe fn cerrar(acc: V, a: V, b: V, act: Activacion, res: *const f32, antes: bool, dst: *mut f32) {
    let mut y = v_fmadd_ps(acc, a, b);
    if !res.is_null() && antes {
        y = v_add_ps(y, v_loadu_ps(res));
    }
    y = act_v(act, y);
    if !res.is_null() && !antes {
        y = v_add_ps(y, v_loadu_ps(res));
    }
    v_storeu_ps(dst, y);
}

/// Cierra `$n` acumuladores de píxeles contiguos (16 f32 cada uno) con bucles diminutos que se desenrollan por
/// completo, de modo que los acumuladores vivan en registros. Es macro porque `#[target_feature]` no admite
/// `inline(always)` y una llamada real obligaba a guardar los acumuladores en la pila.
/// Uso (dentro de una función con `avx2`): `dst` admite `$n` vectores de 16 f32; `$res` nulo o igual de legible.
macro_rules! cerrar_n2 {
    ($n:expr, $acc:ident, $a:expr, $b:expr, $act:expr, $res:expr, $antes:expr, $dst:expr) => {
        cerrar_n2!($n, $acc, $a, $b, $act, $res, $antes, $dst, 0usize, core::ptr::null::<f32>(), core::ptr::null::<f32>())
    };
    ($n:expr, $acc:ident, $a:expr, $b:expr, $act:expr, $res:expr, $antes:expr, $dst:expr, $post:expr, $pa:expr, $pb:expr) => {{
        let (a, b, res, antes, dst) = ($a, $b, $res, $antes, $dst);
        for m in 0..$n {
            $acc[m] = v_fmadd_ps($acc[m], a, b);
        }
        let r = !res.is_null();
        if r && antes {
            for m in 0..$n {
                $acc[m] = v_add_ps($acc[m], v_loadu_ps(res.add(m * 16)));
            }
        }
        match $act {
            Activacion::Ninguna => {}
            Activacion::Relu => {
                let z = v_setzero_ps();
                for m in 0..$n {
                    $acc[m] = v_max_ps($acc[m], z);
                }
            }
            Activacion::HardSwish => {
                let (s, h, z, u) = (v_set1_ps(1.0 / 6.0), v_set1_ps(0.5), v_setzero_ps(), v_set1_ps(1.0));
                for m in 0..$n {
                    let t = v_min_ps(v_max_ps(v_fmadd_ps($acc[m], s, h), z), u);
                    $acc[m] = v_mul_ps($acc[m], t);
                }
            }
            Activacion::HardSigmoid { alfa, beta } => {
                let (s, h, z, u) = (v_set1_ps(alfa), v_set1_ps(beta), v_setzero_ps(), v_set1_ps(1.0));
                for m in 0..$n {
                    $acc[m] = v_min_ps(v_max_ps(v_fmadd_ps($acc[m], s, h), z), u);
                }
            }
            Activacion::Gelu => {
                for m in 0..$n {
                    $acc[m] = $crate::avx2::gelu_v($acc[m]);
                }
            }
            Activacion::Swish => {
                for m in 0..$n {
                    $acc[m] = $crate::avx2::swish_v($acc[m]);
                }
            }
            Activacion::Acotar { min, max } => {
                let (lo, hi) = (v_set1_ps(min), v_set1_ps(max));
                for m in 0..$n {
                    $acc[m] = v_min_ps(v_max_ps($acc[m], lo), hi);
                }
            }
        }
        if r && !antes {
            for m in 0..$n {
                $acc[m] = v_add_ps($acc[m], v_loadu_ps(res.add(m * 16)));
            }
        }
        let post: usize = $post;
        if post != 0 {
            let (a2, b2) = (v_loadu_ps($pa.add(post)), v_loadu_ps($pb.add(post)));
            for m in 0..$n {
                $acc[m] = v_fmadd_ps($acc[m], a2, b2);
            }
        }
        for m in 0..$n {
            v_storeu_ps(dst.add(m * 16), $acc[m]);
        }
    }};
}

/// Cola común de los microkernels (f32 y bf16): suma el parcial guardado, guarda el parcial o cierra con el epílogo.
/// Espera en el ámbito `fase`, `out`, `res`, `a`, `b`, `k`, `acc0..acc3`, `MR` y `NB`; es macro por la misma razón que `cerrar_n2!`.
macro_rules! cola_micro2 {
    ($fase:ident, $k:ident, $out:ident, $res:ident, $a:ident, $b:ident, $mr:ident, $nb:ident, $acc0:ident, $acc1:ident, $acc2:ident, $acc3:ident) => {{
    if $fase.ini {
        for m in 0..$mr {
            $acc0[m] = v_add_ps(v_loadu_ps($out[0].add(m * 16)), $acc0[m]);
            if $nb >= 2 {
                $acc1[m] = v_add_ps(v_loadu_ps($out[1].add(m * 16)), $acc1[m]);
            }
            if $nb >= 3 {
                $acc2[m] = v_add_ps(v_loadu_ps($out[2].add(m * 16)), $acc2[m]);
            }
            if $nb == 4 {
                $acc3[m] = v_add_ps(v_loadu_ps($out[3].add(m * 16)), $acc3[m]);
            }
        }
    }
    if !$fase.fin {
        for m in 0..$mr {
            v_storeu_ps($out[0].add(m * 16), $acc0[m]);
            if $nb >= 2 {
                v_storeu_ps($out[1].add(m * 16), $acc1[m]);
            }
            if $nb >= 3 {
                v_storeu_ps($out[2].add(m * 16), $acc2[m]);
            }
            if $nb == 4 {
                v_storeu_ps($out[3].add(m * 16), $acc3[m]);
            }
        }
        return;
    }
    cerrar_n2!($mr, $acc0, v_loadu_ps($a[0]), v_loadu_ps($b[0]), $k.act, $res[0], $k.antes, $out[0], $k.post, $a[0], $b[0]);
    if $nb >= 2 {
        cerrar_n2!($mr, $acc1, v_loadu_ps($a[1]), v_loadu_ps($b[1]), $k.act, $res[1], $k.antes, $out[1], $k.post, $a[1], $b[1]);
    }
    if $nb >= 3 {
        cerrar_n2!($mr, $acc2, v_loadu_ps($a[2]), v_loadu_ps($b[2]), $k.act, $res[2], $k.antes, $out[2], $k.post, $a[2], $b[2]);
    }
    if $nb == 4 {
        cerrar_n2!($mr, $acc3, v_loadu_ps($a[3]), v_loadu_ps($b[3]), $k.act, $res[3], $k.antes, $out[3], $k.post, $a[3], $b[3]);
    }
    }};
}
