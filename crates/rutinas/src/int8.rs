//! Convolución 1x1 / MatMul con peso en INT8 real (`vpdpbusd`, AVX512-VNNI), opt-in.
//!
//! Esquema:
//! - Pesos s8 simétricos por canal de salida, cuantizados FUERA de línea (GPTQ) y entregados al constructor
//!   (`con_int8`). Se empaquetan en cuartetos de K: `[ocb][cb][4][16 canales][4 bytes]` (64 B por cuarteto y bloque).
//! - Activación u8 asimétrica con escala y punto cero POR PÍXEL, dinámicos: el rango incluye el 0,
//!   `s = max(hi - lo, EPS) / 255`, `zp = clamp(rne(-lo / s), 0, 255)`, `q = clamp(rne(x / s) + zp, 0, 255)` (todo en f32).
//!   Una pasada propia cuantiza la entrada de la capa a un búfer u8 del hilo, con el mismo diseño `[bloque][píxel][16]`:
//!   el cuarteto de canales de un píxel es un dword contiguo que se difunde con `{1to16}`.
//! - Microkernel `micro_i8<MR, NB>`: `vpdpbusd` (u8 × s8 -> s32, sin saturación) acumula en enteros; al cerrar el trozo de K,
//!   `t = (acc - zp·Σw) · s_píxel` (la suma de columnas del peso, precalculada, corrige el cero) y el epílogo f32 de siempre
//!   recibe `t` con `A' = A · escala_del_canal`. La reducción entera es exacta y no depende del orden.
//! - Solo 1x1 sin paso ni relleno en NCHWc16 (en las kxk cada toma tendría su propia escala por píxel y el producto entero
//!   no se factoriza). Sin VNNI, `con_int8` deja la capa intacta (f32). El respaldo escalar usa los mismos q (bit a bit) y
//!   multiplica en f64 con los pesos descuantizados.
#![allow(unsafe_op_in_unsafe_fn)]
#[allow(unused_imports)]
use crate::epilogo::Activacion;
use crate::densa::{ConvDensa, Fase, K, MC_PIXELES, PRESUPUESTO_PESOS, grupo_bloques};
use crate::{BLOQUE, Buf64, ErrorRutinas, Formato, bloques, chequea, hay_avx2, hay_avx512};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use std::cell::UnsafeCell;

/// Piso del rango por píxel (una columna de ceros no divide por cero).
const EPS: f32 = 1e-8;

/// ¿Hay productos enteros VNNI en la ISA activa? AVX-512: `avx512vnni` (zmm); AVX2: `avxvnni` (ymm, codificación VEX:
/// Zen 4/5 y Intel desde Alder Lake).
pub fn hay_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        (hay_avx512() && std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("avx512vnni"))
            || (hay_avx2() && std::is_x86_feature_detected!("avxvnni"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Datos INT8 de una capa.
pub(crate) struct Datos8 {
    /// Pesos s8 empaquetados (bytes dentro de un `Buf64`).
    pk: Buf64,
    /// Suma de los pesos de cada bloque de 16 canales de entrada: `[ocb][cb][16]` (i32).
    cs: Vec<i32>,
    /// Afín por canal de entrada previo a la cuantización (`x' = a·x + b`, `[ncb*16]` cada uno): el BN perezoso que, en f32, se
    /// pliega en los pesos; aquí los pesos son los de GPTQ y no se tocan.
    pub(crate) pre: Option<(Buf64, Buf64)>,
}

/// Parámetros del punto cero y escala de un píxel a partir de su mínimo y máximo (ya incluyen el 0).
#[inline]
fn params_pixel(lo: f32, hi: f32) -> (f32, i32) {
    let s = (hi - lo).max(EPS) / 255.0;
    let inv = 1.0 / s;
    let zp = ((-lo) * inv).round_ties_even() as i32;
    (inv, zp.clamp(0, 255))
}

/// Cuantiza un píxel (sus `cin` canales) con la definición de la rutina: devuelve `(q, zp, s)` con `x ≈ (q - zp) · s`.
/// Es la referencia escalar de la pasada de cuantización (la AVX-512 da los mismos bytes).
pub fn cuantiza_pixel_ref(x: &[f32]) -> (Vec<u8>, i32, f32) {
    let (mut lo, mut hi) = (0.0f32, 0.0f32);
    for &v in x {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let (inv, zp) = params_pixel(lo, hi);
    let s = (hi - lo).max(EPS) / 255.0;
    let q = x.iter().map(|&v| ((v * inv).round_ties_even() as i32 + zp).clamp(0, 255) as u8).collect();
    (q, zp, s)
}

/// Sustituye cada píxel de un tensor NCHW (`cin` planos de `hw`) por su valor cuantizado-descuantizado.
pub(crate) fn cuantiza_desc_nchw(x: &mut [f32], cin: usize, hw: usize, pre: Option<(&[f32], &[f32])>) {
    let mut px = vec![0.0f32; cin];
    for p in 0..hw {
        for c in 0..cin {
            px[c] = x[c * hw + p];
            if let Some((a, b)) = pre {
                px[c] = a[c].mul_add(px[c], b[c]);
            }
        }
        let (q, zp, s) = cuantiza_pixel_ref(&px);
        for c in 0..cin {
            x[c * hw + p] = (q[c] as i32 - zp) as f32 * s;
        }
    }
}

impl ConvDensa {
    /// Pasa la capa a INT8: `q` son los pesos s8 `[cout][cin]` y `esc` la escala por canal de salida (`w ≈ q · esc`).
    /// Solo actúa en 1x1 sin paso ni relleno, NCHWc16, con `cin >= 16`, sin bf16 y con AVX512-VNNI; si no, devuelve la
    /// capa intacta (f32, con sus pesos originales). `es_int8()` dice qué pasó. Llamar ANTES de `con_posafin` o después, da igual.
    pub fn con_int8(mut self, q: &[i8], esc: &[f32]) -> Result<Self, ErrorRutinas> {
        if self.dil != (1, 1) {
            return Err(ErrorRutinas::Forma("INT8 no admite dilatación".into()));
        }
        self.restaurar_pesos()?;
        let g = self.g;
        chequea("pesos int8", g.cout.saturating_mul(g.cin), q.len())?;
        chequea("escalas int8", g.cout, esc.len())?;
        if esc.iter().any(|e| !e.is_finite() || *e <= 0.0) {
            return Err(ErrorRutinas::Forma("escala int8 no positiva o no finita".into()));
        }
        let apto = self.fmt == Formato::Nchwc16
            && g.kh == 1
            && g.kw == 1
            && g.sh == 1
            && g.sw == 1
            && g.pt + g.pl + g.pb + g.pr == 0
            && g.cin >= BLOQUE
            && self.pkb.is_none()
            && self.q8.is_none();
        if !apto || !hay_vnni() {
            return Ok(self);
        }
        let (ncob, ncb) = (bloques(g.cout), self.cieff / BLOQUE);
        let mut pk = Buf64::probar_ceros((ncob * ncb * 256).div_ceil(4)).map_err(ErrorRutinas::SinMemoria)?;
        let bytes = pk.como_mut_bytes();
        let mut cs = vec![0i32; ncob * ncb * BLOQUE];
        for oc in 0..g.cout {
            let (ocb, j) = (oc / BLOQUE, oc % BLOQUE);
            for ci in 0..g.cin {
                let (cb, jp, t) = (ci / BLOQUE, (ci % BLOQUE) / 4, ci % 4);
                let v = q[oc * g.cin + ci];
                bytes[((ocb * ncb + cb) * 4 + jp) * 64 + j * 4 + t] = v as u8;
                cs[(ocb * ncb + cb) * BLOQUE + j] += v as i32;
            }
        }
        // Pesos descuantizados para el respaldo escalar y `params()`; escala del canal dentro de A del epílogo.
        for oc in 0..g.cout {
            for ci in 0..g.cin {
                self.p.pesos[oc * g.cin + ci] = q[oc * g.cin + ci] as f32 * esc[oc];
            }
        }
        let a = self.a16.como_mut();
        for oc in 0..g.cout {
            a[oc] *= esc[oc];
        }
        self.q8 = Some(Box::new(Datos8 { pk, cs, pre: None }));
        Ok(self)
    }

    /// Añade a una capa INT8 un afín previo por canal de entrada, `x' = a·x + b`, que se aplica al cuantizar (antes del rango
    /// por píxel). Error si la capa no es INT8 o los largos no son `cin`.
    pub fn con_preafin(mut self, a: &[f32], b: &[f32]) -> Result<Self, ErrorRutinas> {
        chequea("preafín a", self.g.cin, a.len())?;
        chequea("preafín b", self.g.cin, b.len())?;
        let n = self.cieff;
        let Some(d) = self.q8.as_mut() else { return Err(ErrorRutinas::Forma("preafín en una capa que no es INT8".into())) };
        let (mut va, mut vb) = (vec![1.0f32; n], vec![0.0f32; n]);
        va[..a.len()].copy_from_slice(a);
        vb[..b.len()].copy_from_slice(b);
        d.pre = Some((Buf64::desde(&va), Buf64::desde(&vb)));
        Ok(self)
    }

    /// ¿Corre con productos enteros INT8?
    pub fn es_int8(&self) -> bool {
        self.q8.is_some()
    }

    /// Camino INT8 completo de la capa (AVX512-VNNI): cuantiza la entrada y recorre los bloques de salida.
    /// SAFETY: como `ejecutar_avx` de `densa.rs` (entrada, salida y residual con `cbs_*` ya validados) y VNNI confirmado.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(crate) unsafe fn ejecutar_int8(&self, h: usize, w: usize, inp: *const f32, cbs_in: usize, out: *mut f32, cbs_out: usize, res: *const f32, cbs_res: usize) {
        let Some(d) = self.q8.as_deref() else { return };
        let g = &self.g;
        let (npx, ncb, ncob) = (h * w, self.cieff / BLOQUE, bloques(g.cout));
        let (qp, zp, sc) = prepara(npx, ncb);
        let pre = d.pre.as_ref().map_or((std::ptr::null(), std::ptr::null()), |(a, b)| (a.como_ref().as_ptr(), b.como_ref().as_ptr()));
        cuantiza_avx(inp, cbs_in, ncb, g.cin, npx, pre, qp, zp, sc);
        let cbs_q = npx * BLOQUE;
        let k = K { act: self.p.activacion, antes: self.p.residual_antes, ncb, nj: 16, cbs: cbs_q, cls: 1, ps: 16, post: self.posoff(), bf: false };
        let pesos = d.pk.como_ref().as_ptr() as *const i8;
        let mut ob = 0;
        while ob < ncob {
            let nb = grupo_bloques(ncob - ob);
            let wp: [*const i8; 4] = core::array::from_fn(|n| if n < nb { pesos.add((ob + n) * ncb * 256) } else { std::ptr::null() });
            let cp: [*const i32; 4] = core::array::from_fn(|n| if n < nb { d.cs.as_ptr().add((ob + n) * ncb * BLOQUE) } else { std::ptr::null() });
            let ap: [*const f32; 4] = core::array::from_fn(|n| if n < nb { self.a16.como_ref().as_ptr().add((ob + n) * BLOQUE) } else { std::ptr::null() });
            let bp: [*const f32; 4] = core::array::from_fn(|n| if n < nb { self.b16.como_ref().as_ptr().add((ob + n) * BLOQUE) } else { std::ptr::null() });
            let op = |x: usize| -> [*mut f32; 4] { core::array::from_fn(|n| if n < nb { out.add((ob + n) * cbs_out + x * BLOQUE) } else { std::ptr::null_mut() }) };
            let rp = |x: usize| -> [*const f32; 4] { core::array::from_fn(|n| if n < nb && !res.is_null() { res.add((ob + n) * cbs_res + x * BLOQUE) } else { std::ptr::null() }) };
            let cbc = (PRESUPUESTO_PESOS / (nb * 256)).clamp(1, ncb);
            let nchunks = ncb.div_ceil(cbc);
            let cbc = ncb.div_ceil(nchunks);
            let mut seg = 0;
            while seg < npx {
                let seg_fin = (seg + MC_PIXELES).min(npx);
                for c in 0..nchunks {
                    let (cb0, cb1) = (c * cbc, ((c + 1) * cbc).min(ncb));
                    let fase = Fase { cb0, cb1, ini: c > 0, fin: c + 1 == nchunks };
                    let mut x = seg;
                    while x < seg_fin {
                        let rest = seg_fin - x;
                        let (qx, zx, sx) = (qp.add(x * BLOQUE), zp.add(x), sc.add(x));
                        macro_rules! tile {
                            ($nb:literal, $($m:literal),+) => {{
                                let m = [$($m),+].into_iter().find(|&m| m <= rest).unwrap_or(1);
                                match m {
                                    $($m => micro_i8::<$m, $nb>(&k, &fase, qx, cbs_q, wp, cp, zx, sx, ap, bp, op(x), rp(x)),)+
                                    _ => micro_i8::<1, $nb>(&k, &fase, qx, cbs_q, wp, cp, zx, sx, ap, bp, op(x), rp(x)),
                                }
                                m
                            }};
                        }
                        let usado = match nb {
                            4 => tile!(4, 6, 4, 2),
                            3 => tile!(3, 8, 4, 2),
                            2 => tile!(2, 12, 8, 4, 2),
                            _ => tile!(1, 24, 16, 8, 4, 2),
                        };
                        x += usado;
                    }
                }
                seg = seg_fin;
            }
            ob += nb;
        }
    }

    /// Igual que `ejecutar_int8` con ymm y `vpdpbusd` VEX (AVX-VNNI): mismo empaquetado de pesos y mismos bytes de
    /// cuantización; un bloque de 16 canales de salida son dos ymm, mosaico de hasta 6 píxeles (12 acumuladores).
    /// SAFETY: como `ejecutar_int8`, con AVX2/FMA/AVX-VNNI confirmados.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub(crate) unsafe fn ejecutar_int8_avx2(&self, h: usize, w: usize, inp: *const f32, cbs_in: usize, out: *mut f32, cbs_out: usize, res: *const f32, cbs_res: usize) {
        let Some(d) = self.q8.as_deref() else { return };
        let g = &self.g;
        let (npx, ncb, ncob) = (h * w, self.cieff / BLOQUE, bloques(g.cout));
        let (qp, zp, sc) = prepara(npx, ncb);
        let pre = d.pre.as_ref().map_or((std::ptr::null(), std::ptr::null()), |(a, b)| (a.como_ref().as_ptr(), b.como_ref().as_ptr()));
        y::cuantiza(inp, cbs_in, ncb, g.cin, npx, pre, qp, zp, sc);
        let cbs_q = npx * BLOQUE;
        let k = K { act: self.p.activacion, antes: self.p.residual_antes, ncb, nj: 16, cbs: cbs_q, cls: 1, ps: 16, post: self.posoff(), bf: false };
        let pesos = d.pk.como_ref().as_ptr() as *const i8;
        for ob in 0..ncob {
            let wp: [*const i8; 4] = [pesos.add(ob * ncb * 256), std::ptr::null::<i8>(), std::ptr::null::<i8>(), std::ptr::null::<i8>()];
            let cp: [*const i32; 4] = [d.cs.as_ptr().add(ob * ncb * BLOQUE), std::ptr::null::<i32>(), std::ptr::null::<i32>(), std::ptr::null::<i32>()];
            let ap: [*const f32; 4] = [self.a16.como_ref().as_ptr().add(ob * BLOQUE), std::ptr::null::<f32>(), std::ptr::null::<f32>(), std::ptr::null::<f32>()];
            let bp: [*const f32; 4] = [self.b16.como_ref().as_ptr().add(ob * BLOQUE), std::ptr::null::<f32>(), std::ptr::null::<f32>(), std::ptr::null::<f32>()];
            let op = |x: usize| -> [*mut f32; 4] { [out.add(ob * cbs_out + x * BLOQUE), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()] };
            let rp = |x: usize| -> [*const f32; 4] { [if res.is_null() { std::ptr::null() } else { res.add(ob * cbs_res + x * BLOQUE) }, std::ptr::null(), std::ptr::null(), std::ptr::null()] };
            let cbc = (PRESUPUESTO_PESOS / 256).clamp(1, ncb);
            let nchunks = ncb.div_ceil(cbc);
            let cbc = ncb.div_ceil(nchunks);
            let mut seg = 0;
            while seg < npx {
                let seg_fin = (seg + MC_PIXELES).min(npx);
                for c in 0..nchunks {
                    let (cb0, cb1) = (c * cbc, ((c + 1) * cbc).min(ncb));
                    let fase = Fase { cb0, cb1, ini: c > 0, fin: c + 1 == nchunks };
                    let mut x = seg;
                    while x < seg_fin {
                        let rest = seg_fin - x;
                        let (qx, zx, sx) = (qp.add(x * BLOQUE), zp.add(x), sc.add(x));
                        let m = [6, 4, 2, 1].into_iter().find(|&m| m <= rest).unwrap_or(1);
                        match m {
                            6 => y::micro::<6>(&k, &fase, qx, cbs_q, wp, cp, zx, sx, ap, bp, op(x), rp(x)),
                            4 => y::micro::<4>(&k, &fase, qx, cbs_q, wp, cp, zx, sx, ap, bp, op(x), rp(x)),
                            2 => y::micro::<2>(&k, &fase, qx, cbs_q, wp, cp, zx, sx, ap, bp, op(x), rp(x)),
                            _ => y::micro::<1>(&k, &fase, qx, cbs_q, wp, cp, zx, sx, ap, bp, op(x), rp(x)),
                        }
                        x += m;
                    }
                }
                seg = seg_fin;
            }
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub(crate) unsafe fn ejecutar_int8_avx2(&self, _: usize, _: usize, _: *const f32, _: usize, _: *mut f32, _: usize, _: *const f32, _: usize) {
        unreachable!("INT8 solo existe en x86_64")
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub(crate) unsafe fn ejecutar_int8(&self, _: usize, _: usize, _: *const f32, _: usize, _: *mut f32, _: usize, _: *const f32, _: usize) {
        unreachable!("INT8 solo existe en x86_64")
    }
}

/// Búferes del hilo: bytes u8 de la entrada cuantizada (alineados a dword), punto cero y escala por píxel.
struct Cuant {
    q: Vec<u32>,
    zp: Vec<i32>,
    sc: Vec<f32>,
}

thread_local! {
    static CUANT: UnsafeCell<Cuant> = const { UnsafeCell::new(Cuant { q: Vec::new(), zp: Vec::new(), sc: Vec::new() }) };
}

fn largo_q(npx: usize, ncb: usize) -> Option<usize> {
    npx.checked_mul(ncb)?.checked_mul(BLOQUE)?.checked_div(4)?.checked_add(16)
}

/// hace crecer los búferes del hilo para `npx` píxeles y `ncb` bloques con reserva FALIBLE (antes `resize` dentro
/// del núcleo: aborto si el sistema no daba la memoria). Lo llaman las entradas de `ConvDensa` antes del núcleo.
pub(crate) fn asegurar_cuant(npx: usize, ncb: usize) -> Result<(), crate::memoria::SinMemoria> {
    let n = largo_q(npx, ncb).ok_or(crate::memoria::SinMemoria { bytes: usize::MAX })?;
    CUANT.with(|c| {
        // SAFETY: acceso exclusivo a los búferes de este hilo: ningún puntero suyo sigue vivo entre llamadas de una capa.
        let c = unsafe { &mut *c.get() };
        if c.q.len() < n {
            crate::memoria::redimensionar(&mut c.q, n, 0)?;
        }
        if c.zp.len() < npx {
            crate::memoria::redimensionar(&mut c.zp, npx, 0)?;
            crate::memoria::redimensionar(&mut c.sc, npx, 0.0)?;
        }
        Ok(())
    })
}

/// al salir de la capa, los búferes del hilo se sueltan si pasan de lo que este hilo puede retener
/// (`con_tope_hilo`: M/16 con un tope de memoria abierto), como el scratch bf16.
pub(crate) struct GuardaCuant;

impl Drop for GuardaCuant {
    fn drop(&mut self) {
        let tope = crate::reserva::tope_hilo();
        let _ = CUANT.try_with(|c| {
            // SAFETY: la capa terminó: nadie usa ya punteros a estos búferes.
            let c = unsafe { &mut *c.get() };
            let bytes = c.q.capacity().saturating_mul(4).saturating_add(c.zp.capacity().saturating_mul(8));
            if bytes > tope {
                *c = Cuant { q: Vec::new(), zp: Vec::new(), sc: Vec::new() };
            }
        });
    }
}

/// Reserva (si hace falta) los búferes del hilo para `npx` píxeles y `ncb` bloques; los punteros valen hasta la próxima
/// llamada en este hilo.
unsafe fn prepara(npx: usize, ncb: usize) -> (*mut u8, *mut i32, *mut f32) {
    CUANT.with(|c| {
        let c = &mut *c.get();
        let n = npx * ncb * BLOQUE / 4 + 16;
        if c.q.len() < n {
            c.q.resize(n, 0);
        }
        if c.zp.len() < npx {
            c.zp.resize(npx, 0);
            c.sc.resize(npx, 0.0);
        }
        (c.q.as_mut_ptr() as *mut u8, c.zp.as_mut_ptr(), c.sc.as_mut_ptr())
    })
}

/// Cuantiza `npx` píxeles de una entrada NCHWc16 f32 (`ncb` bloques separados `cbs_in` floats; `cin` canales reales) a u8
/// con escala y cero por píxel. Los carriles de relleno del último bloque no entran en el rango. Va de PT en PT píxeles
/// intercalados (cadenas independientes que esconden la latencia de las reducciones y de la división).
/// SAFETY: `inp` debe permitir leer `ncb` planos de `npx*16` floats con paso `cbs_in`; `dst` `ncb*npx*16` bytes, `zp` y `sc` `npx` valores.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn cuantiza_avx(inp: *const f32, cbs_in: usize, ncb: usize, cin: usize, npx: usize, pre: (*const f32, *const f32), dst: *mut u8, zp: *mut i32, sc: *mut f32) {
    let mut p = 0;
    while p + PT <= npx {
        cuantiza_tanda::<PT>(inp, cbs_in, ncb, cin, npx, p, pre, dst, zp, sc);
        p += PT;
    }
    while p < npx {
        cuantiza_tanda::<1>(inp, cbs_in, ncb, cin, npx, p, pre, dst, zp, sc);
        p += 1;
    }
}

/// Píxeles que se cuantizan intercalados.
const PT: usize = 4;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn cuantiza_tanda<const N: usize>(inp: *const f32, cbs_in: usize, ncb: usize, cin: usize, npx: usize, p0: usize, pre: (*const f32, *const f32), dst: *mut u8, zp: *mut i32, sc: *mut f32) {
    let ult = cin - (ncb - 1) * BLOQUE;
    let mascara: __mmask16 = if ult >= BLOQUE { 0xFFFF } else { ((1u32 << ult) - 1) as u16 };
    let cbs_q = npx * BLOQUE;
    let cero = _mm512_setzero_ps();
    let col = inp.add(p0 * BLOQUE);
    let con_pre = !pre.0.is_null();
    // x' = a·x + b si hay afín previo (a, b del bloque); los carriles de relleno del último bloque se anulan con la máscara
    let carga = |cb: usize, i: usize, m: __mmask16| {
        let v = _mm512_maskz_loadu_ps(m, col.add(cb * cbs_in + i * BLOQUE));
        if con_pre { _mm512_mask_fmadd_ps(v, m, _mm512_loadu_ps(pre.0.add(cb * BLOQUE)), _mm512_loadu_ps(pre.1.add(cb * BLOQUE))) } else { v }
    };
    let (mut lov, mut hiv) = ([cero; N], [cero; N]);
    for cb in 0..ncb - 1 {
        for i in 0..N {
            let v = carga(cb, i, 0xFFFF);
            lov[i] = _mm512_min_ps(lov[i], v);
            hiv[i] = _mm512_max_ps(hiv[i], v);
        }
    }
    for i in 0..N {
        let v = carga(ncb - 1, i, mascara);
        lov[i] = _mm512_min_ps(lov[i], v);
        hiv[i] = _mm512_max_ps(hiv[i], v);
    }
    let mut iv = [cero; N];
    let mut zv = [_mm512_setzero_si512(); N];
    for i in 0..N {
        let (lo, hi) = (_mm512_reduce_min_ps(lov[i]), _mm512_reduce_max_ps(hiv[i]));
        let (inv, z) = params_pixel(lo, hi);
        *zp.add(p0 + i) = z;
        *sc.add(p0 + i) = (hi - lo).max(EPS) / 255.0;
        iv[i] = _mm512_set1_ps(inv);
        zv[i] = _mm512_set1_epi32(z);
    }
    for cb in 0..ncb {
        for i in 0..N {
            let v = carga(cb, i, if cb + 1 == ncb { mascara } else { 0xFFFF });
            let r = _mm512_cvtps_epi32(_mm512_mul_ps(v, iv[i]));
            let r = _mm512_max_epi32(_mm512_add_epi32(r, zv[i]), _mm512_setzero_si512());
            _mm_storeu_si128(dst.add(cb * cbs_q + (p0 + i) * BLOQUE) as *mut __m128i, _mm512_cvtusepi32_epi8(r));
        }
    }
}

/// Microkernel INT8: MR píxeles × NB bloques de 16 canales de salida sobre el trozo de K `fase`. Un paso consume un
/// cuarteto de canales: pesos `[16][4]` s8 del bloque (una carga de 64 B) y el dword (cuarteto u8) del píxel, difundido.
/// SAFETY: `q` apunta al píxel `x` del bloque 0 (bytes, paso entre bloques `cbs_q`); `wp[n]` al panel del bloque de
/// salida n (`[cb][4][16][4]`), `cs[n]` a sus sumas `[cb][16]`; `zp`/`sc` leen MR valores; `out`/`res` admiten MR vectores
/// de 16 f32 consecutivos; se requiere AVX512-VNNI.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline(never)]
unsafe fn micro_i8<const MR: usize, const NB: usize>(
    k: &K,
    fase: &Fase,
    q: *const u8,
    cbs_q: usize,
    wp: [*const i8; 4],
    cs: [*const i32; 4],
    zp: *const i32,
    sc: *const f32,
    a: [*const f32; 4],
    b: [*const f32; 4],
    out: [*mut f32; 4],
    res: [*const f32; 4],
) {
    let z = _mm512_setzero_si512();
    let mut acc0 = [z; MR];
    let mut acc1 = [z; MR];
    let mut acc2 = [z; MR];
    let mut acc3 = [z; MR];
    let off = fase.cb0 * 256;
    let mut w0 = wp[0].add(off);
    let mut w1 = if NB >= 2 { wp[1].add(off) } else { w0 };
    let mut w2 = if NB >= 3 { wp[2].add(off) } else { w0 };
    let mut w3 = if NB == 4 { wp[3].add(off) } else { w0 };
    for cb in fase.cb0..fase.cb1 {
        let ib = q.add(cb * cbs_q) as *const i32;
        for jp in 0..4 {
            let wv0 = _mm512_loadu_si512(w0 as *const _);
            w0 = w0.add(64);
            macro_rules! bc {
                ($m:expr) => {
                    _mm512_set1_epi32(core::ptr::read_unaligned(ib.add($m * 4 + jp)))
                };
            }
            if NB == 3 {
                let wv1 = _mm512_loadu_si512(w1 as *const _);
                let wv2 = _mm512_loadu_si512(w2 as *const _);
                w1 = w1.add(64);
                w2 = w2.add(64);
                for m in 0..MR {
                    let x = bc!(m);
                    acc0[m] = _mm512_dpbusd_epi32(acc0[m], x, wv0);
                    acc1[m] = _mm512_dpbusd_epi32(acc1[m], x, wv1);
                    acc2[m] = _mm512_dpbusd_epi32(acc2[m], x, wv2);
                }
            } else if NB == 4 {
                let wv1 = _mm512_loadu_si512(w1 as *const _);
                let wv2 = _mm512_loadu_si512(w2 as *const _);
                let wv3 = _mm512_loadu_si512(w3 as *const _);
                w1 = w1.add(64);
                w2 = w2.add(64);
                w3 = w3.add(64);
                for m in 0..MR {
                    let x = bc!(m);
                    acc0[m] = _mm512_dpbusd_epi32(acc0[m], x, wv0);
                    acc1[m] = _mm512_dpbusd_epi32(acc1[m], x, wv1);
                    acc2[m] = _mm512_dpbusd_epi32(acc2[m], x, wv2);
                    acc3[m] = _mm512_dpbusd_epi32(acc3[m], x, wv3);
                }
            } else if NB == 2 {
                let wv1 = _mm512_loadu_si512(w1 as *const _);
                w1 = w1.add(64);
                for m in 0..MR {
                    let x = bc!(m);
                    acc0[m] = _mm512_dpbusd_epi32(acc0[m], x, wv0);
                    acc1[m] = _mm512_dpbusd_epi32(acc1[m], x, wv1);
                }
            } else {
                for m in 0..MR {
                    let x = bc!(m);
                    acc0[m] = _mm512_dpbusd_epi32(acc0[m], x, wv0);
                }
            }
        }
    }
    // Suma de columnas de los pesos del trozo, por bloque de salida.
    let suma = |p: *const i32| {
        let mut s = z;
        for cb in fase.cb0..fase.cb1 {
            s = _mm512_add_epi32(s, _mm512_loadu_si512(p.add(cb * BLOQUE) as *const _));
        }
        s
    };
    let cz = _mm512_setzero_ps();
    let mut f0 = [cz; MR];
    let mut f1 = [cz; MR];
    let mut f2 = [cz; MR];
    let mut f3 = [cz; MR];
    let c0 = suma(cs[0]);
    let c1 = if NB >= 2 { suma(cs[1]) } else { z };
    let c2 = if NB >= 3 { suma(cs[2]) } else { z };
    let c3 = if NB == 4 { suma(cs[3]) } else { z };
    for m in 0..MR {
        let (zv, s) = (_mm512_set1_epi32(*zp.add(m)), _mm512_set1_ps(*sc.add(m)));
        let conv = |acc: __m512i, c: __m512i| _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc, _mm512_mullo_epi32(zv, c))), s);
        f0[m] = conv(acc0[m], c0);
        if NB >= 2 {
            f1[m] = conv(acc1[m], c1);
        }
        if NB >= 3 {
            f2[m] = conv(acc2[m], c2);
        }
        if NB == 4 {
            f3[m] = conv(acc3[m], c3);
        }
    }
    cola_micro!(fase, k, out, res, a, b, MR, NB, f0, f1, f2, f3);
}

/// Parte ymm (AVX2 + AVX-VNNI): cuantización y microkernel con los mismos formatos que la parte zmm.
#[cfg(target_arch = "x86_64")]
mod y {
    use super::*;
    use crate::avx2::*;

    /// Mínimo / máximo de los 8 carriles (exactos: no dependen del orden).
    #[inline(always)]
    unsafe fn h_min(v: __m256) -> f32 {
        let s = _mm256_min_ps(v, _mm256_permute2f128_ps::<0x01>(v, v));
        let s = _mm256_min_ps(s, _mm256_permute_ps::<0x4E>(s));
        let s = _mm256_min_ps(s, _mm256_permute_ps::<0xB1>(s));
        _mm_cvtss_f32(_mm256_castps256_ps128(s))
    }
    #[inline(always)]
    unsafe fn h_max(v: __m256) -> f32 {
        let s = _mm256_max_ps(v, _mm256_permute2f128_ps::<0x01>(v, v));
        let s = _mm256_max_ps(s, _mm256_permute_ps::<0x4E>(s));
        let s = _mm256_max_ps(s, _mm256_permute_ps::<0xB1>(s));
        _mm_cvtss_f32(_mm256_castps256_ps128(s))
    }

    /// SAFETY: como `cuantiza_avx`; requiere AVX2+FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn cuantiza(inp: *const f32, cbs_in: usize, ncb: usize, cin: usize, npx: usize, pre: (*const f32, *const f32), dst: *mut u8, zp: *mut i32, sc: *mut f32) {
        let mut p = 0;
        while p + PT <= npx {
            tanda::<PT>(inp, cbs_in, ncb, cin, npx, p, pre, dst, zp, sc);
            p += PT;
        }
        while p < npx {
            tanda::<1>(inp, cbs_in, ncb, cin, npx, p, pre, dst, zp, sc);
            p += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn tanda<const N: usize>(inp: *const f32, cbs_in: usize, ncb: usize, cin: usize, npx: usize, p0: usize, pre: (*const f32, *const f32), dst: *mut u8, zp: *mut i32, sc: *mut f32) {
        let ult = cin - (ncb - 1) * BLOQUE;
        let mascara = v_prefijo(ult.min(BLOQUE));
        let todo = v_prefijo(BLOQUE);
        let cbs_q = npx * BLOQUE;
        let cero = _mm256_setzero_ps();
        let col = inp.add(p0 * BLOQUE);
        let con_pre = !pre.0.is_null();
        let carga = |cb: usize, i: usize, m: V| -> V {
            let v = v_loadu_ps(col.add(cb * cbs_in + i * BLOQUE));
            let v = if con_pre { v_fmadd_ps(v, v_loadu_ps(pre.0.add(cb * BLOQUE)), v_loadu_ps(pre.1.add(cb * BLOQUE))) } else { v };
            v_and_ps(m, v)
        };
        let (mut lov, mut hiv) = ([cero; N], [cero; N]);
        for cb in 0..ncb {
            let m = if cb + 1 == ncb { mascara } else { todo };
            for i in 0..N {
                let v = carga(cb, i, m);
                lov[i] = _mm256_min_ps(_mm256_min_ps(lov[i], v.0), v.1);
                hiv[i] = _mm256_max_ps(_mm256_max_ps(hiv[i], v.0), v.1);
            }
        }
        let mut iv = [cero; N];
        let mut zv = [_mm256_setzero_si256(); N];
        for i in 0..N {
            let (lo, hi) = (h_min(lov[i]), h_max(hiv[i]));
            let (inv, z) = params_pixel(lo, hi);
            *zp.add(p0 + i) = z;
            *sc.add(p0 + i) = (hi - lo).max(EPS) / 255.0;
            iv[i] = _mm256_set1_ps(inv);
            zv[i] = _mm256_set1_epi32(z);
        }
        for cb in 0..ncb {
            let m = if cb + 1 == ncb { mascara } else { todo };
            for i in 0..N {
                let v = carga(cb, i, m);
                let a = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v.0, iv[i])), zv[i]);
                let b = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v.1, iv[i])), zv[i]);
                // las saturaciones con signo recortan a [0, 255] igual que max(0) + cvtusepi32_epi8 (los valores son < 600)
                let w = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(a, b));
                let by = _mm256_packus_epi16(w, w);
                let r = _mm_unpacklo_epi64(_mm256_castsi256_si128(by), _mm256_extracti128_si256::<1>(by));
                _mm_storeu_si128(dst.add(cb * cbs_q + (p0 + i) * BLOQUE) as *mut __m128i, r);
            }
        }
    }

    /// Microkernel ymm: MR píxeles × 1 bloque de 16 canales de salida (2 ymm) sobre el trozo de K `fase`.
    /// SAFETY: como `micro_i8` con NB = 1 (solo se leen `wp[0]`, `cs[0]`, `a[0]`, `b[0]`, `out[0]`, `res[0]`); AVX-VNNI confirmado.
    #[target_feature(enable = "avx2,fma,avxvnni")]
    #[inline(never)]
    pub(super) unsafe fn micro<const MR: usize>(
        k: &K,
        fase: &Fase,
        q: *const u8,
        cbs_q: usize,
        wp: [*const i8; 4],
        cs: [*const i32; 4],
        zp: *const i32,
        sc: *const f32,
        a: [*const f32; 4],
        b: [*const f32; 4],
        out: [*mut f32; 4],
        res: [*const f32; 4],
    ) {
        const NB: usize = 1;
        let z = _mm256_setzero_si256();
        let mut lo = [z; MR];
        let mut hi = [z; MR];
        let mut w0 = wp[0].add(fase.cb0 * 256);
        for cb in fase.cb0..fase.cb1 {
            let ib = q.add(cb * cbs_q) as *const i32;
            for jp in 0..4 {
                let wl = _mm256_loadu_si256(w0 as *const __m256i);
                let wh = _mm256_loadu_si256(w0.add(32) as *const __m256i);
                w0 = w0.add(64);
                for m in 0..MR {
                    let x = _mm256_set1_epi32(core::ptr::read_unaligned(ib.add(m * 4 + jp)));
                    lo[m] = _mm256_dpbusd_avx_epi32(lo[m], x, wl);
                    hi[m] = _mm256_dpbusd_avx_epi32(hi[m], x, wh);
                }
            }
        }
        let (mut cl, mut ch) = (z, z);
        for cb in fase.cb0..fase.cb1 {
            cl = _mm256_add_epi32(cl, _mm256_loadu_si256(cs[0].add(cb * BLOQUE) as *const __m256i));
            ch = _mm256_add_epi32(ch, _mm256_loadu_si256(cs[0].add(cb * BLOQUE + 8) as *const __m256i));
        }
        let vz = v_setzero_ps();
        let mut acc0 = [vz; MR];
        let mut acc1 = [vz; MR];
        let mut acc2 = [vz; MR];
        let mut acc3 = [vz; MR];
        for m in 0..MR {
            let (zv, s) = (_mm256_set1_epi32(*zp.add(m)), _mm256_set1_ps(*sc.add(m)));
            let conv = |acc: __m256i, c: __m256i| _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(acc, _mm256_mullo_epi32(zv, c))), s);
            acc0[m] = V(conv(lo[m], cl), conv(hi[m], ch));
        }
        cola_micro2!(fase, k, out, res, a, b, MR, NB, acc0, acc1, acc2, acc3);
    }
}
