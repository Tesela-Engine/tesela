//! Asignador global que cuenta bytes vivos y el pico, con un tope duro: por encima del tope devuelve nulo (las
//! reservas con `try_reserve` fallan con error; las infalibles abortan el proceso, que es lo que se quiere ver).
//! Es la única pieza con `unsafe` del fuzzer: implementar `GlobalAlloc` lo exige.
#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

pub struct Contador;

static ACTUAL: AtomicUsize = AtomicUsize::new(0);
static PICO: AtomicUsize = AtomicUsize::new(0);
static TOPE: AtomicUsize = AtomicUsize::new(usize::MAX);
static NEGADO: AtomicBool = AtomicBool::new(false);

fn sumar(n: usize) -> bool {
    let previo = ACTUAL.fetch_add(n, Relaxed);
    if previo.saturating_add(n) > TOPE.load(Relaxed) {
        ACTUAL.fetch_sub(n, Relaxed);
        NEGADO.store(true, Relaxed);
        return false;
    }
    PICO.fetch_max(previo + n, Relaxed);
    true
}

// SAFETY: se delega en `System` con el mismo `Layout`; los contadores son atómicos y no reservan memoria.
unsafe impl GlobalAlloc for Contador {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if !sumar(l.size()) {
            return std::ptr::null_mut();
        }
        // SAFETY: el llamador cumple el contrato de `GlobalAlloc::alloc` y se pasa el mismo `Layout`.
        let p = unsafe { System.alloc(l) };
        if p.is_null() {
            ACTUAL.fetch_sub(l.size(), Relaxed);
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if !sumar(l.size()) {
            return std::ptr::null_mut();
        }
        // SAFETY: como en `alloc`.
        let p = unsafe { System.alloc_zeroed(l) };
        if p.is_null() {
            ACTUAL.fetch_sub(l.size(), Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: `p` salió de `System` (todas las reservas pasan por aquí) con este mismo `Layout`.
        unsafe { System.dealloc(p, l) };
        ACTUAL.fetch_sub(l.size(), Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, nuevo: usize) -> *mut u8 {
        if nuevo > l.size() && !sumar(nuevo - l.size()) {
            return std::ptr::null_mut();
        }
        // SAFETY: `p` y `l` como en `dealloc`; `nuevo` lo valida el llamador según el contrato de `realloc`.
        let q = unsafe { System.realloc(p, l, nuevo) };
        if q.is_null() {
            if nuevo > l.size() {
                ACTUAL.fetch_sub(nuevo - l.size(), Relaxed);
            }
        } else if nuevo < l.size() {
            ACTUAL.fetch_sub(l.size() - nuevo, Relaxed);
        }
        q
    }
}

/// Pone el pico en lo vivo ahora y devuelve ese valor (la base de la medición).
pub fn reiniciar_pico() -> usize {
    let a = ACTUAL.load(Relaxed);
    PICO.store(a, Relaxed);
    NEGADO.store(false, Relaxed);
    a
}
pub fn pico() -> usize {
    PICO.load(Relaxed)
}
pub fn fijar_tope(bytes: usize) {
    TOPE.store(bytes, Relaxed);
}
/// Si alguna reserva se negó por el tope desde el último `reiniciar_pico`.
pub fn negado() -> bool {
    NEGADO.load(Relaxed)
}
