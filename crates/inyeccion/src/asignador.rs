//! El asignador que inyecta fallos. Es la única pieza con `unsafe` del crate: implementar `GlobalAlloc` lo exige.
//! Apagado cuesta dos cargas atómicas y la cuenta de bytes vivos por reserva; solo existe en binarios de pruebas.
#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed, Ordering::SeqCst};

pub struct Inyector;

static ARMADO: AtomicBool = AtomicBool::new(false);
static UMBRAL: AtomicUsize = AtomicUsize::new(usize::MAX);
static K: AtomicU64 = AtomicU64::new(1);
static AZAR_PPM: AtomicU32 = AtomicU32::new(0);
static AZAR: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);
static REGISTRAR: AtomicBool = AtomicBool::new(false);
static CONTADOS: AtomicU64 = AtomicU64::new(0);
static INYECTADOS: AtomicU64 = AtomicU64::new(0);
static VIVOS: AtomicUsize = AtomicUsize::new(0);
static PICO: AtomicUsize = AtomicUsize::new(0);
static HIST: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
/// Con texto: solo cuentan (y fallan) las reservas cuya pila lo contiene (`Plan::sitio`).
static SITIO: Mutex<String> = Mutex::new(String::new());
static CON_SITIO: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// Este hilo está registrando un fallo: sus reservas internas (la pila, el texto) pasan sin contar ni fallar.
    static DENTRO: Cell<bool> = const { Cell::new(false) };
}

/// Qué reservas fallan mientras el plan está armado. Cuentan las reservas (y los `realloc` que agrandan) de al menos
/// `umbral` bytes, en todos los hilos.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub umbral: usize,
    /// Falla la k-ésima reserva contada (desde 1); 0 = fallan todas.
    pub k: u64,
    /// Si es mayor que 0, en lugar de `k` falla cada reserva contada con esta probabilidad (partes por millón).
    pub azar_ppm: u32,
    pub semilla: u64,
    /// Escribe en stderr `@@INY tam=… n=… hilo=…`, la pila y `@@FIN` por cada fallo inyectado.
    pub registrar: bool,
    /// Si no está vacío, solo cuentan las reservas de al menos `umbral` cuya pila contiene este texto (un nombre de
    /// función del motor): así una prueba hace fallar UN sitio sin depender del orden de las demás reservas. Captura
    /// y resuelve la pila de cada reserva candidata (lento: solo para pruebas).
    pub sitio: String,
}

impl Plan {
    /// El plan del entorno del hijo (`INY_UMBRAL` obligatorio; `INY_K`, `INY_AZAR_PPM`, `INY_SEMILLA`, `INY_REGISTRAR`).
    pub fn de_entorno() -> Option<Plan> {
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok());
        Some(Plan {
            umbral: num("INY_UMBRAL")? as usize,
            k: num("INY_K").unwrap_or(1),
            azar_ppm: num("INY_AZAR_PPM").unwrap_or(0) as u32,
            semilla: num("INY_SEMILLA").unwrap_or(1),
            registrar: num("INY_REGISTRAR").unwrap_or(1) != 0,
            sitio: std::env::var("INY_SITIO").unwrap_or_default(),
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cuenta {
    /// Reservas de al menos el umbral vistas con el plan armado.
    pub contados: u64,
    pub inyectados: u64,
}

pub fn armar(p: &Plan) {
    CONTADOS.store(0, SeqCst);
    INYECTADOS.store(0, SeqCst);
    for h in &HIST {
        h.store(0, Relaxed);
    }
    UMBRAL.store(p.umbral, SeqCst);
    K.store(p.k, SeqCst);
    AZAR_PPM.store(p.azar_ppm, SeqCst);
    AZAR.store(p.semilla | 1, SeqCst);
    REGISTRAR.store(p.registrar, SeqCst);
    if let Ok(mut s) = SITIO.lock() {
        s.clone_from(&p.sitio);
    }
    CON_SITIO.store(!p.sitio.is_empty(), SeqCst);
    ARMADO.store(true, SeqCst);
}

pub fn desarmar() -> Cuenta {
    ARMADO.store(false, SeqCst);
    Cuenta { contados: CONTADOS.load(SeqCst), inyectados: INYECTADOS.load(SeqCst) }
}

/// Reservas vistas con el plan armado (todas, sin mirar el umbral) por potencia de 2 del tamaño: `[i]` cuenta las de
/// `2^i <= tam < 2^(i+1)`.
pub fn histograma() -> [u64; 64] {
    std::array::from_fn(|i| HIST[i].load(Relaxed))
}

pub fn vivos() -> usize {
    VIVOS.load(Relaxed)
}

pub fn pico() -> usize {
    PICO.load(Relaxed)
}

/// Pone el pico en lo vivo ahora y devuelve ese valor.
pub fn reiniciar_pico() -> usize {
    let a = VIVOS.load(Relaxed);
    PICO.store(a, Relaxed);
    a
}

fn azar() -> u64 {
    let mut x = AZAR.load(Relaxed);
    loop {
        let mut y = x;
        y ^= y << 13;
        y ^= y >> 7;
        y ^= y << 17;
        match AZAR.compare_exchange_weak(x, y, Relaxed, Relaxed) {
            Ok(_) => return y,
            Err(z) => x = z,
        }
    }
}

/// `true` si esta reserva de `tam` bytes debe fallar.
fn fallar(tam: usize) -> bool {
    if !ARMADO.load(Relaxed) {
        return false;
    }
    if DENTRO.try_with(|d| d.get()).unwrap_or(true) {
        return false;
    }
    HIST[(usize::BITS - 1 - tam.max(1).leading_zeros()) as usize].fetch_add(1, Relaxed);
    if tam < UMBRAL.load(Relaxed) {
        return false;
    }
    if CON_SITIO.load(Relaxed) && !pila_contiene_sitio() {
        return false;
    }
    let n = CONTADOS.fetch_add(1, Relaxed) + 1;
    let ppm = AZAR_PPM.load(Relaxed);
    let falla = if ppm > 0 {
        azar() % 1_000_000 < ppm as u64
    } else {
        let k = K.load(Relaxed);
        k == 0 || n == k
    };
    if falla {
        INYECTADOS.fetch_add(1, Relaxed);
        if REGISTRAR.load(Relaxed) {
            registrar(tam, n);
        }
    }
    falla
}

/// La pila de esta reserva contiene el texto de `SITIO` (se resuelve con el hilo marcado: sus reservas no cuentan).
fn pila_contiene_sitio() -> bool {
    if DENTRO.try_with(|d| d.replace(true)).is_err() {
        return false;
    }
    let si = std::panic::catch_unwind(|| {
        // en Linux los métodos salen como `<pagina::ori::Orientacion>::clasificar` (mangling v0); en Windows, sin
        // los ángulos. Se comparan sin ellos para que el sitio sea el mismo texto en los dos
        let pila = std::backtrace::Backtrace::force_capture().to_string().replace(['<', '>'], "");
        SITIO.lock().map(|s| pila.contains(s.as_str())).unwrap_or(false)
    })
    .unwrap_or(false);
    let _ = DENTRO.try_with(|d| d.set(false));
    si
}

fn registrar(tam: usize, n: u64) {
    use std::io::Write;
    if DENTRO.try_with(|d| d.replace(true)).is_err() {
        return;
    }
    // Un pánico aquí no puede salir del asignador (sería UB): se descarta.
    let _ = std::panic::catch_unwind(|| {
        let pila = std::backtrace::Backtrace::force_capture();
        let hilo = std::thread::current();
        let mut err = std::io::stderr().lock();
        let _ = writeln!(err, "@@INY tam={tam} n={n} hilo={}\n{pila}\n@@FIN", hilo.name().unwrap_or("?"));
        let _ = err.flush();
    });
    let _ = DENTRO.try_with(|d| d.set(false));
}

fn sumar(n: usize) {
    let previo = VIVOS.fetch_add(n, Relaxed);
    PICO.fetch_max(previo + n, Relaxed);
}

// SAFETY: se delega en `System` con el mismo `Layout`; devolver nulo es una respuesta válida de `alloc` (el llamador
// la trata como falta de memoria). Los contadores son atómicos; solo `registrar` reserva, y lo hace con este mismo
// asignador marcando el hilo (`DENTRO`) para no volver a entrar en la inyección. Nada de esto desenrolla.
unsafe impl GlobalAlloc for Inyector {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if fallar(l.size()) {
            return std::ptr::null_mut();
        }
        // SAFETY: el llamador cumple el contrato de `GlobalAlloc::alloc` y se pasa el mismo `Layout`.
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            sumar(l.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if fallar(l.size()) {
            return std::ptr::null_mut();
        }
        // SAFETY: como en `alloc`.
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            sumar(l.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: `p` salió de `System` (todas las reservas pasan por aquí) con este mismo `Layout`.
        unsafe { System.dealloc(p, l) };
        VIVOS.fetch_sub(l.size(), Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, nuevo: usize) -> *mut u8 {
        if nuevo > l.size() && fallar(nuevo) {
            return std::ptr::null_mut();
        }
        // SAFETY: `p` y `l` como en `dealloc`; `nuevo` lo valida el llamador según el contrato de `realloc`.
        let q = unsafe { System.realloc(p, l, nuevo) };
        if !q.is_null() {
            if nuevo >= l.size() {
                sumar(nuevo - l.size());
            } else {
                VIVOS.fetch_sub(l.size() - nuevo, Relaxed);
            }
        }
        q
    }
}
