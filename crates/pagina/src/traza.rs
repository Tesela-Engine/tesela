//! Traza de arranque: con `TESELA_TRAZA=1` imprime en stderr cada marca con los ms desde el primer uso.
use std::sync::OnceLock;
use std::time::Instant;

static INICIO: OnceLock<(Instant, bool)> = OnceLock::new();

fn estado() -> &'static (Instant, bool) {
    INICIO.get_or_init(|| (Instant::now(), entorno::var_os("TRAZA").is_some()))
}

/// Fija el origen de tiempos (llamar lo primero en `main`).
pub fn iniciar() {
    let _ = estado();
}

pub fn marca(nombre: &str) {
    let (t0, on) = estado();
    if *on {
        eprintln!("[traza {:8.2} ms] {nombre}", t0.elapsed().as_secs_f64() * 1e3);
    }
}
