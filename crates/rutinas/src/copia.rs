//! copia de bytes repartida en el pool. La extensión de Python copia con el GIL tomado la entrada del det (11 MB
//! en f32 a 960x960); en un solo hilo la copia está limitada por lo que un núcleo saca de memoria.

/// Bytes mínimos por tramo repartido (por debajo, el reparto cuesta más de lo que ahorra).
const TRAMO_MIN: usize = 256 * 1024;
/// Por debajo de este tamaño se copia en el hilo que llama.
/// Más hilos que esto no ayudan (la copia es de memoria) y despertarlos cuesta.
const HILOS_MAX: usize = 4;
/// Desde este tamaño el destino sale de la caché sin leerse antes (stores no temporales): ahorra un tercio del tráfico de memoria.
const NT_MIN: usize = 4 * 1024 * 1024;
const PAR_MIN: usize = 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Modo {
    /// `copy_from_slice` en un hilo.
    Serie,
    /// `copy_from_slice` repartido en el pool.
    Paralelo,
    /// Repartido y con stores no temporales cuando el destino está alineado a 64 bytes.
    ParaleloNt,
    /// Lo que usa la extensión: serie bajo 1 MiB, repartido hasta 4 MiB y, desde ahí, repartido con stores no temporales.
    Auto,
}

struct Ptr(*mut u8, *const u8);
// SAFETY: cada tramo toca una región disjunta de destino y origen; los punteros viven hasta que `en_paralelo` vuelve.
unsafe impl Sync for Ptr {}
impl Ptr {
    fn punteros(&self) -> (*mut u8, *const u8) {
        (self.0, self.1)
    }
}

/// Como `copiar` para f32.
pub fn copiar_f32(dst: &mut [f32], src: &[f32], hilos: usize, modo: Modo) {
    assert_eq!(dst.len(), src.len(), "copiar_f32: largos distintos");
    // SAFETY: un f32 son cuatro bytes iniciados y sin relleno; el largo en bytes es el cuádruple y cada préstamo conserva el suyo.
    let (d, s) = unsafe {
        (core::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, dst.len() * 4), core::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4))
    };
    copiar(d, s, hilos, modo);
}

/// Copia `src` en `dst` (mismo largo) con hasta `hilos` hilos.
pub fn copiar(dst: &mut [u8], src: &[u8], hilos: usize, modo: Modo) {
    assert_eq!(dst.len(), src.len(), "copiar: largos distintos");
    let n = dst.len();
    let modo = if modo == Modo::Auto {
        if n >= NT_MIN { Modo::ParaleloNt } else { Modo::Paralelo }
    } else {
        modo
    };
    if modo == Modo::Serie || n < PAR_MIN {
        dst.copy_from_slice(src);
        return;
    }
    let nt = modo == Modo::ParaleloNt && crate::hay_avx512() && dst.as_ptr() as usize % 64 == 0;
    // tramos múltiplos de 64 bytes
    let tramos = (n / TRAMO_MIN).clamp(1, hilos.max(1) * 4);
    let tam = (n / tramos).div_ceil(64) * 64;
    let tramos = n.div_ceil(tam);
    let p = Ptr(dst.as_mut_ptr(), src.as_ptr());
    let p = &p;
    let sig = std::sync::atomic::AtomicUsize::new(0);
    let obra = || loop {
        let i = sig.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if i >= tramos {
            break;
        }
        let ini = i * tam;
        let fin = (ini + tam).min(n);
        // SAFETY: `ini..fin` está dentro de ambos bloques (fin <= n) y los tramos no se solapan.
        unsafe {
            let (pd, ps) = p.punteros();
            let d = pd.add(ini);
            let s = ps.add(ini);
            if nt {
                copiar_nt(d, s, fin - ini);
            } else {
                std::ptr::copy_nonoverlapping(s, d, fin - ini);
            }
        }
    };
    crate::pool::en_paralelo(hilos.min(HILOS_MAX).min(tramos), &obra);
}

/// SEGURIDAD: `d` alineado a 64 bytes (el inicio del tramo lo es: `tam` es múltiplo de 64), `d..d+n` y `s..s+n` válidos
/// y disjuntos; AVX-512F disponible (lo comprueba quien llama con `hay_avx512`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn copiar_nt_avx512(d: *mut u8, s: *const u8, n: usize) {
    use core::arch::x86_64::*;
    let bloques = n / 64;
    entorno::saneado::escritura(d, bloques * 64); // `_mm512_stream_si512` es `asm!`: ASan no lo ve
    for i in 0..bloques {
        let v = _mm512_loadu_si512(s.add(i * 64) as *const _);
        _mm512_stream_si512(d.add(i * 64) as *mut _, v);
    }
    _mm_sfence();
    let resto = n - bloques * 64;
    if resto > 0 {
        std::ptr::copy_nonoverlapping(s.add(bloques * 64), d.add(bloques * 64), resto);
    }
}

unsafe fn copiar_nt(d: *mut u8, s: *const u8, n: usize) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: solo se llega aquí con `hay_avx512()` y `d` alineado (ver `copiar`).
    unsafe {
        copiar_nt_avx512(d, s, n);
    }
    #[cfg(not(target_arch = "x86_64"))]
    std::ptr::copy_nonoverlapping(s, d, n);
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn copia_igual_en_todos_los_modos_y_bordes() {
        for &n in &[0usize, 1, 7, 63, 64, 65, 1000, PAR_MIN - 1, PAR_MIN, PAR_MIN + 1, NT_MIN - 1, NT_MIN, NT_MIN + 65, 3 * TRAMO_MIN + 17, 5_000_003] {
            let src: Vec<u8> = (0..n).map(|i| (i * 31 + 7) as u8).collect();
            for &modo in &[Modo::Serie, Modo::Paralelo, Modo::ParaleloNt, Modo::Auto] {
                for &h in &[1usize, 2, 8] {
                    // destino alineado y desalineado
                    for desfase in [0usize, 1, 3] {
                        let mut b = crate::Buf64::sin_iniciar((n + desfase + 3) / 4 + 1);
                        let d = &mut b.como_mut_bytes()[desfase..desfase + n];
                        d.fill(0xAA);
                        copiar(d, &src, h, modo);
                        assert!(d == &src[..], "n={n} modo={modo:?} h={h} desfase={desfase}");
                    }
                }
            }
        }
    }
}
