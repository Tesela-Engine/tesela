//! Activaciones y piezas vectoriales del epílogo.
#![allow(unsafe_op_in_unsafe_fn)]
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activacion {
    Ninguna,
    Relu,
    /// x * clamp(x/6 + 0.5, 0, 1)
    HardSwish,
    /// clamp(alfa*x + beta, 0, 1)
    HardSigmoid { alfa: f32, beta: f32 },
    /// GELU exacta: 0.5 * x * (1 + erf(x / sqrt(2))).
    Gelu,
    /// x * sigmoid(x) = x / (1 + exp(-x)).
    Swish,
    /// min(max(x, min), max): `Clip` de ONNX con límites constantes (Relu6 de MobileNet y EfficientNet).
    Acotar { min: f32, max: f32 },
}

impl Activacion {
    /// Valores por defecto de ONNX para HardSigmoid.
    pub const HARD_SIGMOID_ONNX: Activacion = Activacion::HardSigmoid { alfa: 0.2, beta: 0.5 };
    /// Variante de PaddleOCR (1/6, 0.5).
    pub const HARD_SIGMOID_SEXTO: Activacion = Activacion::HardSigmoid { alfa: 1.0 / 6.0, beta: 0.5 };

    pub fn aplicar_f64(self, x: f64) -> f64 {
        match self {
            Activacion::Ninguna => x,
            Activacion::Relu => x.max(0.0),
            Activacion::HardSwish => x * (x / 6.0 + 0.5).clamp(0.0, 1.0),
            Activacion::HardSigmoid { alfa, beta } => (alfa as f64 * x + beta as f64).clamp(0.0, 1.0),
            Activacion::Gelu => 0.5 * x * (1.0 + erf_f64(x * std::f64::consts::FRAC_1_SQRT_2)),
            Activacion::Swish => x / (1.0 + (-x).exp()),
            Activacion::Acotar { min, max } => x.max(min as f64).min(max as f64),
        }
    }
}

/// erf en f64 (referencia): serie de Taylor hasta |x| < 3 y fracción continua de erfc después.
pub fn erf_f64(x: f64) -> f64 {
    let a = x.abs();
    let r = if a < 3.0 {
        let (mut suma, mut term) = (0.0f64, a);
        let mut n = 0u32;
        while term.abs() > 1e-18 * suma.abs().max(1e-300) || n < 3 {
            suma += term / (2 * n + 1) as f64;
            n += 1;
            term = -term * a * a / n as f64;
            if n > 200 {
                break;
            }
        }
        suma * 2.0 / std::f64::consts::PI.sqrt()
    } else if a > 6.0 {
        1.0
    } else {
        // erfc(a) = exp(-a²)/(a·sqrt(pi)) · 1/(1+ 1/(2a²)/(1+2/(2a²)/(1+...))) (Lentz simplificada, 60 niveles)
        let mut f = a;
        for k in (1..=60).rev() {
            f = a + (k as f64 / 2.0) / f;
        }
        1.0 - (-a * a).exp() / (f * std::f64::consts::PI.sqrt())
    };
    if x < 0.0 { -r } else { r }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn act_v(act: Activacion, y: __m512) -> __m512 {
    match act {
        Activacion::Ninguna => y,
        Activacion::Relu => _mm512_max_ps(y, _mm512_setzero_ps()),
        Activacion::HardSwish => {
            let t = _mm512_fmadd_ps(y, _mm512_set1_ps(1.0 / 6.0), _mm512_set1_ps(0.5));
            let t = _mm512_min_ps(_mm512_max_ps(t, _mm512_setzero_ps()), _mm512_set1_ps(1.0));
            _mm512_mul_ps(y, t)
        }
        Activacion::HardSigmoid { alfa, beta } => {
            let t = _mm512_fmadd_ps(y, _mm512_set1_ps(alfa), _mm512_set1_ps(beta));
            _mm512_min_ps(_mm512_max_ps(t, _mm512_setzero_ps()), _mm512_set1_ps(1.0))
        }
        Activacion::Gelu => gelu_v(y),
        Activacion::Swish => swish_v(y),
        Activacion::Acotar { min, max } => _mm512_min_ps(_mm512_max_ps(y, _mm512_set1_ps(min)), _mm512_set1_ps(max)),
    }
}

/// erf en f32 vectorial: racional impar de Eigen (7 coeficientes arriba, 5 abajo) con la entrada acotada a ±4.
/// Error absoluto medido ≤ 7e-8 en [-5, 5].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn erf_v(x: __m512) -> __m512 {
    const AL: [f32; 7] = [
        -2.726_142_2e-10, 2.770_681_4e-8, -2.101_024e-6, -5.692_506_4e-5, -7.349_906e-4, -2.954_599_8e-3, -1.609_603_3e-2,
    ];
    const BE: [f32; 5] = [-1.456_607_2e-5, -2.133_740_6e-4, -1.682_827e-3, -7.373_329e-3, -1.426_473_9e-2];
    let x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-4.0)), _mm512_set1_ps(4.0));
    let x2 = _mm512_mul_ps(x, x);
    let mut p = _mm512_set1_ps(AL[0]);
    for c in &AL[1..] {
        p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(*c));
    }
    let mut q = _mm512_set1_ps(BE[0]);
    for c in &BE[1..] {
        q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(*c));
    }
    _mm512_div_ps(_mm512_mul_ps(x, p), q)
}

/// exp en f32 vectorial, de orden de operaciones fijo: reducción de Cody-Waite (ln2 en dos partes, la alta con ceros
/// al final para que `n * alta` sea exacto) y Taylor de grado 7 en |r| <= ln2/2 (truncamiento 5e-9, bajo medio ulp).
/// Entrada acotada a [-87, 88]; error relativo medido <= 1.3e-7 (ver `exp_precision` en las pruebas).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub unsafe fn exp_v(x: __m512) -> __m512 {
    let x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.0)), _mm512_set1_ps(88.0));
    let n = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm512_mul_ps(x, _mm512_set1_ps(std::f32::consts::LOG2_E)));
    let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693_145_75), x);
    let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.428_606_8e-6), r);
    let mut y = _mm512_set1_ps(1.0 / 5040.0);
    for c in [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(c));
    }
    _mm512_scalef_ps(y, n)
}

/// Swish vectorial: `x / (1 + exp(-x))`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn swish_v(x: __m512) -> __m512 {
    let e = exp_v(_mm512_sub_ps(_mm512_setzero_ps(), x));
    _mm512_div_ps(x, _mm512_add_ps(_mm512_set1_ps(1.0), e))
}

/// Coeficientes de `erf` ya escalados para trabajar con `t = x²` directamente (sin el `x/√2` previo): el de la potencia
/// `t^k` lleva `2^-k` (exacto) y el numerador lleva además `0.5/√2`, de modo que `x * AP(t) / BQ(t) = 0.5 * erf(x/√2)`.
const AP: [f32; 7] = [
    -1.505_994_981e-12, 3.061_199_350e-10, -4.642_651_064e-8, -2.515_756_250e-6, -6.496_460_264e-5, -5.223_043_845e-4, -5.690_807_011e-3,
];
const BQ: [f32; 5] = [-9.103_795_264e-7, -2.667_175_795e-5, -4.207_067_541e-4, -3.686_664_393e-3, -1.426_473_912e-2];

/// GELU exacta vectorial: `0.5·x + x · (x·AP(x²)/BQ(x²))`. Mismo racional que `erf_v` con las constantes plegadas
/// (2 operaciones menos por vector: sin el producto por 1/√2 y con el `0.5·x·(1+e)` en un solo fma).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn gelu_v(y: __m512) -> __m512 {
    let yc = _mm512_min_ps(_mm512_max_ps(y, _mm512_set1_ps(-5.656_854)), _mm512_set1_ps(5.656_854));
    let t = _mm512_mul_ps(yc, yc);
    let mut p = _mm512_set1_ps(AP[0]);
    for c in &AP[1..] {
        p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(*c));
    }
    let mut q = _mm512_set1_ps(BQ[0]);
    for c in &BQ[1..] {
        q = _mm512_fmadd_ps(q, t, _mm512_set1_ps(*c));
    }
    let medio_erf = _mm512_div_ps(_mm512_mul_ps(yc, p), q);
    _mm512_fmadd_ps(y, medio_erf, _mm512_mul_ps(y, _mm512_set1_ps(0.5)))
}

/// Cierra un acumulador: afín, residual, activación y almacenamiento.
/// SAFETY: `dst` válido para escribir 16 f32; `res` nulo o válido para leer 16 f32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn cerrar(
    acc: __m512,
    a: __m512,
    b: __m512,
    act: Activacion,
    res: *const f32,
    antes: bool,
    dst: *mut f32,
) {
    let mut y = _mm512_fmadd_ps(acc, a, b);
    if !res.is_null() && antes {
        y = _mm512_add_ps(y, _mm512_loadu_ps(res));
    }
    y = act_v(act, y);
    if !res.is_null() && !antes {
        y = _mm512_add_ps(y, _mm512_loadu_ps(res));
    }
    _mm512_storeu_ps(dst, y);
}

/// Bucle de calibración del pico: `iter` × 16 FMAs de 16 carriles.
/// SAFETY: requiere AVX-512F.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn bucle_fma(iter: u64) -> f32 {
    let mut a = [_mm512_set1_ps(1.0); 16];
    let m = _mm512_set1_ps(0.999_999);
    let c = _mm512_set1_ps(1e-7);
    for _ in 0..iter / 1000 {
        for _ in 0..1000 {
            for x in a.iter_mut() {
                *x = _mm512_fmadd_ps(*x, m, c);
            }
        }
        a = std::hint::black_box(a);
    }
    let mut s = _mm512_setzero_ps();
    for x in a {
        s = _mm512_add_ps(s, x);
    }
    let mut v = [0.0f32; 16];
    _mm512_storeu_ps(v.as_mut_ptr(), s);
    v.iter().sum()
}

/// Cierra `$n` acumuladores de píxeles contiguos (16 f32 cada uno) con bucles diminutos que se desenrollan por
/// completo, de modo que los acumuladores vivan en registros. Es macro porque `#[target_feature]` no admite
/// `inline(always)` y una llamada real obligaba a guardar los acumuladores en la pila.
/// Uso (dentro de una función con `avx512f`): `dst` admite `$n` vectores de 16 f32; `$res` nulo o igual de legible.
macro_rules! cerrar_n {
    ($n:expr, $acc:ident, $a:expr, $b:expr, $act:expr, $res:expr, $antes:expr, $dst:expr) => {
        cerrar_n!($n, $acc, $a, $b, $act, $res, $antes, $dst, 0usize, core::ptr::null::<f32>(), core::ptr::null::<f32>())
    };
    ($n:expr, $acc:ident, $a:expr, $b:expr, $act:expr, $res:expr, $antes:expr, $dst:expr, $post:expr, $pa:expr, $pb:expr) => {{
        let (a, b, res, antes, dst) = ($a, $b, $res, $antes, $dst);
        for m in 0..$n {
            $acc[m] = _mm512_fmadd_ps($acc[m], a, b);
        }
        let r = !res.is_null();
        if r && antes {
            for m in 0..$n {
                $acc[m] = _mm512_add_ps($acc[m], _mm512_loadu_ps(res.add(m * 16)));
            }
        }
        match $act {
            Activacion::Ninguna => {}
            Activacion::Relu => {
                let z = _mm512_setzero_ps();
                for m in 0..$n {
                    $acc[m] = _mm512_max_ps($acc[m], z);
                }
            }
            Activacion::HardSwish => {
                let (s, h, z, u) = (_mm512_set1_ps(1.0 / 6.0), _mm512_set1_ps(0.5), _mm512_setzero_ps(), _mm512_set1_ps(1.0));
                for m in 0..$n {
                    let t = _mm512_min_ps(_mm512_max_ps(_mm512_fmadd_ps($acc[m], s, h), z), u);
                    $acc[m] = _mm512_mul_ps($acc[m], t);
                }
            }
            Activacion::HardSigmoid { alfa, beta } => {
                let (s, h, z, u) = (_mm512_set1_ps(alfa), _mm512_set1_ps(beta), _mm512_setzero_ps(), _mm512_set1_ps(1.0));
                for m in 0..$n {
                    $acc[m] = _mm512_min_ps(_mm512_max_ps(_mm512_fmadd_ps($acc[m], s, h), z), u);
                }
            }
            Activacion::Gelu => {
                for m in 0..$n {
                    $acc[m] = $crate::epilogo::gelu_v($acc[m]);
                }
            }
            Activacion::Swish => {
                for m in 0..$n {
                    $acc[m] = $crate::epilogo::swish_v($acc[m]);
                }
            }
            Activacion::Acotar { min, max } => {
                let (lo, hi) = (_mm512_set1_ps(min), _mm512_set1_ps(max));
                for m in 0..$n {
                    $acc[m] = _mm512_min_ps(_mm512_max_ps($acc[m], lo), hi);
                }
            }
        }
        if r && !antes {
            for m in 0..$n {
                $acc[m] = _mm512_add_ps($acc[m], _mm512_loadu_ps(res.add(m * 16)));
            }
        }
        let post: usize = $post;
        if post != 0 {
            let (a2, b2) = (_mm512_loadu_ps($pa.add(post)), _mm512_loadu_ps($pb.add(post)));
            for m in 0..$n {
                $acc[m] = _mm512_fmadd_ps($acc[m], a2, b2);
            }
        }
        for m in 0..$n {
            _mm512_storeu_ps(dst.add(m * 16), $acc[m]);
        }
    }};
}

/// Cola común de los microkernels (f32 y bf16): suma el parcial guardado, guarda el parcial o cierra con el epílogo.
/// Espera en el ámbito `fase`, `out`, `res`, `a`, `b`, `k`, `acc0..acc3`, `MR` y `NB`; es macro por la misma razón que `cerrar_n!`.
macro_rules! cola_micro {
    ($fase:ident, $k:ident, $out:ident, $res:ident, $a:ident, $b:ident, $mr:ident, $nb:ident, $acc0:ident, $acc1:ident, $acc2:ident, $acc3:ident) => {{
    if $fase.ini {
        for m in 0..$mr {
            $acc0[m] = _mm512_add_ps(_mm512_loadu_ps($out[0].add(m * 16)), $acc0[m]);
            if $nb >= 2 {
                $acc1[m] = _mm512_add_ps(_mm512_loadu_ps($out[1].add(m * 16)), $acc1[m]);
            }
            if $nb >= 3 {
                $acc2[m] = _mm512_add_ps(_mm512_loadu_ps($out[2].add(m * 16)), $acc2[m]);
            }
            if $nb == 4 {
                $acc3[m] = _mm512_add_ps(_mm512_loadu_ps($out[3].add(m * 16)), $acc3[m]);
            }
        }
    }
    if !$fase.fin {
        for m in 0..$mr {
            _mm512_storeu_ps($out[0].add(m * 16), $acc0[m]);
            if $nb >= 2 {
                _mm512_storeu_ps($out[1].add(m * 16), $acc1[m]);
            }
            if $nb >= 3 {
                _mm512_storeu_ps($out[2].add(m * 16), $acc2[m]);
            }
            if $nb == 4 {
                _mm512_storeu_ps($out[3].add(m * 16), $acc3[m]);
            }
        }
        return;
    }
    cerrar_n!($mr, $acc0, _mm512_loadu_ps($a[0]), _mm512_loadu_ps($b[0]), $k.act, $res[0], $k.antes, $out[0], $k.post, $a[0], $b[0]);
    if $nb >= 2 {
        cerrar_n!($mr, $acc1, _mm512_loadu_ps($a[1]), _mm512_loadu_ps($b[1]), $k.act, $res[1], $k.antes, $out[1], $k.post, $a[1], $b[1]);
    }
    if $nb >= 3 {
        cerrar_n!($mr, $acc2, _mm512_loadu_ps($a[2]), _mm512_loadu_ps($b[2]), $k.act, $res[2], $k.antes, $out[2], $k.post, $a[2], $b[2]);
    }
    if $nb == 4 {
        cerrar_n!($mr, $acc3, _mm512_loadu_ps($a[3]), _mm512_loadu_ps($b[3]), $k.act, $res[3], $k.antes, $out[3], $k.post, $a[3], $b[3]);
    }
    }};
}
