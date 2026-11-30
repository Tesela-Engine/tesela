//! Patrón de envenenado del banco de aislamiento. Este módulo solo existe con la característica
//! `veneno`, que ningún binario del motor activa: la activa `crates/aislamiento` con la suya, `banco`.
//!
//! Vive en el crate más bajo porque lo leen `nucleo` y `rutinas`, que no dependen uno del otro.
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU16, Ordering::Relaxed};

const APAGADO: u16 = 0x100;
static PATRON: AtomicU16 = AtomicU16::new(APAGADO);
static SABOTAJE: AtomicU8 = AtomicU8::new(0);

/// Fija el byte con que se llena lo reutilizado (`None` lo apaga).
pub fn fijar(byte: Option<u8>) {
    PATRON.store(byte.map_or(APAGADO, u16::from), Relaxed);
}

/// El byte de veneno, si está puesto.
pub fn byte() -> Option<u8> {
    let p = PATRON.load(Relaxed);
    (p != APAGADO).then_some(p as u8)
}

/// Fija la lectura indebida que el banco mete adrede para comprobar que muerde (0 = ninguna).
pub fn fijar_sabotaje(n: u8) {
    SABOTAJE.store(n, Relaxed);
}

/// La lectura indebida puesta (0 = ninguna).
pub fn sabotaje() -> u8 {
    SABOTAJE.load(Relaxed)
}

/// Llena `s` con el veneno, si está puesto.
pub fn rociar_f32(s: &mut [f32]) {
    if let Some(b) = byte() {
        s.fill(f32::from_ne_bytes([b; 4]));
    }
}

/// Llena `s` con el veneno, si está puesto.
pub fn rociar_u16(s: &mut [u16]) {
    if let Some(b) = byte() {
        s.fill(u16::from_ne_bytes([b; 2]));
    }
}

/// Familias de muestras del barrido de residuos (H4).
pub const FAM_ORIGINAL: u8 = 0;
pub const FAM_DET: u8 = 1;
pub const FAM_RECORTE: u8 = 2;
pub const FAM_TENSOR: u8 = 3;
pub const FAM_TEXTO: u8 = 4;
pub const FAM_FAMILIAS: u8 = 5;

static ANOTAR: AtomicBool = AtomicBool::new(false);
static MUESTRAS: Mutex<Vec<Muestra>> = Mutex::new(Vec::new());

/// Largo de la ventana de las muestras de píxeles: 8 bytes no identifican nada en un tensor (son dos flotantes de una tabla
/// de 256 valores, 65536 ventanas posibles: salen «hallazgos» de cualquier otra página).
pub const VENTANA: usize = 32;

/// Una ventana anotada: `filtro` es la huella de sus primeros 8 bytes y `clave` la de toda la ventana.
#[derive(Clone, Copy)]
pub struct Muestra {
    pub filtro: u64,
    pub clave: u64,
    pub familia: u8,
    pub largo: u8,
}

/// Enciende o apaga `anotar_si`.
pub fn fijar_anotar(si: bool) {
    ANOTAR.store(si, Relaxed);
}

/// Hash de una ventana de 8 bytes: la tabla de muestras no contiene los bytes que se buscan.
pub fn huella(w: u64) -> u64 {
    w.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)
}

/// Hash de una ventana de `8·k` bytes.
pub fn huella_n(d: &[u8]) -> u64 {
    d.chunks_exact(8).fold(0, |h, c| huella(h ^ u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])))
}

/// Anota ventanas de `largo` bytes (múltiplo de 8) de `d`, una cada `paso` bytes. Las de pocos valores distintos (fondo
/// liso) no identifican nada.
pub fn anotar(familia: u8, d: &[u8], paso: usize, largo: usize) {
    let mut g = MUESTRAS.lock().unwrap_or_else(|e| e.into_inner());
    for o in (0..d.len().saturating_sub(largo)).step_by(paso) {
        let w = &d[o..o + largo];
        let distintos = (0..largo).filter(|&i| !w[..i].contains(&w[i])).count();
        if distintos >= 4 {
            g.push(Muestra { filtro: huella_n(&w[..8]), clave: huella_n(w), familia, largo: largo as u8 });
        }
    }
}

/// Como `anotar`, solo mientras el banco lo tenga encendido: lo llama el motor.
pub fn anotar_si(familia: u8, d: &[u8]) {
    if ANOTAR.load(Relaxed) {
        anotar(familia, d, 64, VENTANA);
    }
}

/// Como `anotar_si`, para flotantes.
pub fn anotar_f32_si(familia: u8, d: &[f32]) {
    if ANOTAR.load(Relaxed) {
        let b: Vec<u8> = d.iter().flat_map(|x| x.to_ne_bytes()).collect();
        anotar(familia, &b, 64, VENTANA);
    }
}

/// Toma lo anotado.
pub fn muestras() -> Vec<Muestra> {
    std::mem::take(&mut *MUESTRAS.lock().unwrap_or_else(|e| e.into_inner()))
}
