//! Búferes de activación vivos, solo con la característica `veneno`. Un `Buf64::sin_iniciar` promete que
//! nadie lee lo que no escribió, y los del det viven entre llamadas: el veneno al reservarlos no ve lo que quedó de la
//! llamada anterior. Por eso se anotan aquí y el banco los vuelve a rociar ENTRE llamadas (con el motor quieto).
use std::collections::BTreeMap;
use std::sync::Mutex;

/// Dirección del bloque -> f32 que tiene.
static VIVOS: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

fn vivos() -> std::sync::MutexGuard<'static, BTreeMap<usize, usize>> {
    VIVOS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Bloque de activación nuevo o reciclado: se llena de veneno entero y queda anotado.
pub(crate) fn activacion(raw: &mut [f32]) {
    entorno::veneno::rociar_f32(raw);
    vivos().insert(raw.as_ptr() as usize, raw.len());
}

/// El bloque deja de ser de su dueño: va envenenado a la reserva o al asignador.
pub(crate) fn soltado(raw: &mut [f32]) {
    if !raw.is_empty() {
        vivos().remove(&(raw.as_ptr() as usize));
        entorno::veneno::rociar_f32(raw);
    }
}

/// Lo que `ceros` no pone a cero (antes de `ini` y después de `ini + n`) se llena de veneno: una rutina que se pase del
/// búfer lee veneno y no ceros.
pub(crate) fn bordes(raw: &mut [f32], ini: usize, n: usize) {
    entorno::veneno::rociar_f32(&mut raw[..ini]);
    entorno::veneno::rociar_f32(&mut raw[ini + n..]);
}

/// Vuelve a llenar de veneno todo búfer de activación vivo. Solo con el motor quieto (entre dos llamadas): otro hilo que
/// esté usando uno de estos bloques lee veneno, y eso sería una carrera del banco y no un hallazgo.
pub fn rociar_activaciones() {
    let Some(b) = entorno::veneno::byte() else { return };
    for (&p, &n) in vivos().iter() {
        // SAFETY: el bloque sigue vivo (`soltado` lo saca antes de liberarlo) y tiene `n` f32; un f32 acepta cualquier
        // patrón de bits. Quien llama garantiza que ningún hilo lo está usando.
        unsafe { std::ptr::write_bytes(p as *mut u8, b, n * 4) };
    }
}
