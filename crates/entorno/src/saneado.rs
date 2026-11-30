//! anotaciones para AddressSanitizer. ASan solo conoce los bloques del asignador, y Tesela pide de más
//! para alinear a 64 bytes y recicla bloques en sus reservas: sin avisarle, la sobrelectura de un registro AVX-512 cae
//! en la holgura y el uso de un búfer ya devuelto a la reserva lee un bloque «vivo». Tampoco ve lo que el compilador no
//! instrumenta (`gather` de x86 y `_mm512_stream_si512`, que es `asm!`): esos sitios lo declaran con `lectura` y
//! `escritura`.
//!
//! Solo actúa con `--cfg tesela_asan` (`herramientas/sanitizadores.sh`). Sin esa bandera son funciones vacías que el
//! compilador borra: no tocan el camino caliente ni piden `unsafe` en el binario normal.

#[cfg(tesela_asan)]
mod ffi {
    use core::ffi::c_void;
    // SAFETY: interfaz de ASan (`sanitizer/asan_interface.h`); solo tocan o consultan la sombra, así que valen para
    // cualquier dirección del proceso. Las dos últimas informan y abortan.
    unsafe extern "C" {
        pub fn __asan_poison_memory_region(p: *const c_void, n: usize);
        pub fn __asan_unpoison_memory_region(p: *const c_void, n: usize);
        pub fn __asan_region_is_poisoned(p: *mut c_void, n: usize) -> *mut c_void;
        pub fn __asan_report_load_n(p: *const c_void, n: usize);
        pub fn __asan_report_store_n(p: *const c_void, n: usize);
    }
}

/// Factor de los topes de reloj de las pruebas: un sanitizador corre de 3 a 15 veces más lento, y una prueba que falla
/// por eso no dice nada del código. En el binario normal vale 1: los topes son los mismos de siempre.
pub const HOLGURA_RELOJ: u32 = if cfg!(any(tesela_asan, tesela_msan, tesela_tsan)) { 20 } else { 1 };

/// Marca `n` elementos desde `p` como no direccionables: ASan aborta en cuanto alguien los toque.
#[inline(always)]
pub fn envenenar<T>(p: *const T, n: usize) {
    #[cfg(tesela_asan)]
    // SAFETY: ver `ffi`.
    unsafe {
        ffi::__asan_poison_memory_region(p.cast(), n * size_of::<T>())
    };
    let _ = (p, n);
}

/// Vuelve direccionables `n` elementos desde `p`.
#[inline(always)]
pub fn desenvenenar<T>(p: *const T, n: usize) {
    #[cfg(tesela_asan)]
    // SAFETY: ver `ffi`.
    unsafe {
        ffi::__asan_unpoison_memory_region(p.cast(), n * size_of::<T>())
    };
    let _ = (p, n);
}

/// Con `--cfg tesela_msan`, marca `n` elementos como sin iniciar: un búfer reciclado (`sin_iniciar`) trae valores válidos
/// pero ajenos, y sin esto MSan los daría por buenos. Leerlos antes de escribirlos filtraría datos de otra entrada.
#[inline(always)]
pub fn sin_iniciar<T>(p: *const T, n: usize) {
    #[cfg(tesela_msan)]
    // SAFETY: `__msan_poison` solo toca la sombra de esa región.
    unsafe {
        __msan_poison(p.cast(), n * size_of::<T>())
    };
    let _ = (p, n);
}

#[cfg(tesela_msan)]
unsafe extern "C" {
    fn __msan_poison(p: *const core::ffi::c_void, n: usize);
}

/// Declara una lectura de `bytes` que el compilador no instrumenta.
#[inline(always)]
pub fn lectura<T>(p: *const T, bytes: usize) {
    #[cfg(tesela_asan)]
    // SAFETY: ver `ffi`.
    unsafe {
        if !ffi::__asan_region_is_poisoned(p as *mut _, bytes).is_null() {
            ffi::__asan_report_load_n(p.cast(), bytes);
        }
    }
    let _ = (p, bytes);
}

/// Declara una escritura de `bytes` que el compilador no instrumenta.
#[inline(always)]
pub fn escritura<T>(p: *const T, bytes: usize) {
    #[cfg(tesela_asan)]
    // SAFETY: ver `ffi`.
    unsafe {
        if !ffi::__asan_region_is_poisoned(p as *mut _, bytes).is_null() {
            ffi::__asan_report_store_n(p.cast(), bytes);
        }
    }
    let _ = (p, bytes);
}

/// Declara un `gather` de 4 bytes por índice (en bytes) desde `base`.
#[inline(always)]
pub fn gather4(base: *const u8, indices: &[i32]) {
    #[cfg(tesela_asan)]
    for &i in indices {
        lectura(base.wrapping_add(i as usize), 4);
    }
    let _ = (base, indices);
}
