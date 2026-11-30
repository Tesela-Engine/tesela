//! Reserva de búferes grandes: los `Buf64` de al menos `UMBRAL` f32 no se devuelven al sistema al soltarse,
//! pasan a una lista de libres y el siguiente `Buf64::ceros` los reutiliza (con ajuste óptimo: el libre más chico que
//! alcance). Así cambiar de tamaño de entrada no pide páginas nuevas al sistema ni deja bloques huérfanos: la memoria
//! crece hasta el máximo visto y se queda ahí. Los contadores son del proceso y de solo lectura.
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

/// Desde 16 K f32 (64 KiB) un búfer entra en la reserva; los chicos van directo al asignador.
pub const UMBRAL: usize = 16 * 1024;
/// Tope de lo que la reserva retiene libre (bytes). Lo que sobra se devuelve al sistema.
static TOPE: AtomicUsize = AtomicUsize::new(1 << 30);
/// Bytes de búferes grandes vivos (en uso), bytes libres retenidos, aciertos y fallos de la reserva.
static EN_USO: AtomicUsize = AtomicUsize::new(0);
static PICO_EN_USO: AtomicUsize = AtomicUsize::new(0);
static ACIERTOS: AtomicUsize = AtomicUsize::new(0);
static FALLOS: AtomicUsize = AtomicUsize::new(0);

/// Libres por tamaño (en f32): `tomar` busca el más chico que alcance.
struct Libres {
    v: BTreeMap<usize, Vec<Vec<f32>>>,
    bytes: usize,
}

static LIBRES: Mutex<Libres> = Mutex::new(Libres { v: BTreeMap::new(), bytes: 0 });

/// Saca un bloque con al menos `total` f32 (el más chico que alcance).
pub(crate) fn tomar(total: usize) -> Option<Vec<f32>> {
    if total < UMBRAL {
        return None;
    }
    let mut g = LIBRES.lock().ok()?;
    let clave = g.v.range(total..).next().map(|(k, _)| *k);
    match clave {
        Some(k) => {
            let lista = g.v.get_mut(&k)?;
            let b = lista.pop()?;
            if lista.is_empty() {
                g.v.remove(&k);
            }
            g.bytes -= b.len() * 4;
            PICO_EN_USO.fetch_max(EN_USO.fetch_add(b.len() * 4, Relaxed) + b.len() * 4, Relaxed);
            ACIERTOS.fetch_add(1, Relaxed);
            entorno::saneado::desenvenenar(b.as_ptr(), b.len());
            Some(b)
        }
        None => {
            FALLOS.fetch_add(1, Relaxed);
            let b = total.saturating_mul(4);
            PICO_EN_USO.fetch_max(EN_USO.fetch_add(b, Relaxed).saturating_add(b), Relaxed);
            None
        }
    }
}

thread_local! {
    /// tope de lo retenido mientras este hilo corre una ejecución con tope de memoria (`con_tope_hilo`).
    static TOPE_HILO: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

/// Guarda de `con_tope_hilo`: al soltarse devuelve el tope del hilo al que tenía.
pub struct GuardaTope(usize);

impl Drop for GuardaTope {
    fn drop(&mut self) {
        let _ = TOPE_HILO.try_with(|t| t.set(self.0));
    }
}

/// Mientras viva la guarda, los búferes que suelta este hilo no hacen crecer lo retenido más allá de `bytes` (el
/// ejecutor lo abre con una fracción de `TESELA_MAX_MEMORIA`: lo retenido no cuenta en el presupuesto).
pub fn con_tope_hilo(bytes: usize) -> GuardaTope {
    GuardaTope(TOPE_HILO.with(|t| t.replace(bytes.min(t.get()))))
}

/// (los dos lo cazaron): `tomar` sin acierto ya contó `total` como en uso (quien llama reserva uno nuevo y lo
/// devuelve al soltarlo). Si esa reserva nueva falla, no habrá devolución: sin esto, cada «sin memoria» dejaba la cuenta en
/// uso inflada para siempre. Solo desde `UMBRAL`, como `tomar` (por debajo no contó nada y restar desbordaría).
pub(crate) fn no_reservado(total: usize) {
    if total >= UMBRAL {
        EN_USO.fetch_sub(total.saturating_mul(4), Relaxed);
    }
}

/// Lo que este hilo puede retener ahora (`con_tope_hilo`; sin tope, `usize::MAX`).
pub(crate) fn tope_hilo() -> usize {
    TOPE_HILO.try_with(|t| t.get()).unwrap_or(usize::MAX)
}

/// Un bloque en uso que se libera al sistema sin pasar por la reserva (`Buf64::sin_retener`).
pub(crate) fn descontar(bytes: usize) {
    EN_USO.fetch_sub(bytes, Relaxed);
}

/// Devuelve un bloque a la reserva (o al sistema si ya está llena).
pub(crate) fn devolver(b: Vec<f32>) {
    if b.len() < UMBRAL {
        return;
    }
    EN_USO.fetch_sub(b.len() * 4, Relaxed);
    let tope = TOPE.load(Relaxed).min(TOPE_HILO.try_with(|t| t.get()).unwrap_or(usize::MAX));
    if let Ok(mut g) = LIBRES.lock() {
        if g.bytes + b.len() * 4 <= tope {
            g.bytes += b.len() * 4;
            g.v.entry(b.len()).or_default().push(b);
        }
    }
}

/// Fija el tope de bytes libres retenidos (por defecto 1 GiB) y recorta lo que lo exceda.
pub fn fijar_tope_reserva(bytes: usize) {
    TOPE.store(bytes, Relaxed);
    recortar_reserva(bytes);
}

/// Devuelve al sistema los bloques libres más grandes hasta que queden a lo sumo `bytes` retenidos.
pub fn recortar_reserva(bytes: usize) {
    if let Ok(mut g) = LIBRES.lock() {
        while g.bytes > bytes {
            let Some(k) = g.v.keys().next_back().copied() else { break };
            let mut quitado = 0;
            if let Some(lista) = g.v.get_mut(&k) {
                if let Some(b) = lista.pop() {
                    quitado = b.len() * 4;
                }
                if lista.is_empty() {
                    g.v.remove(&k);
                }
            }
            g.bytes -= quitado;
        }
    }
}

/// Devuelve al sistema todos los bloques libres.
pub fn vaciar_reserva() {
    if let Ok(mut g) = LIBRES.lock() {
        g.v.clear();
        g.bytes = 0;
    }
}

/// `(bytes en uso, bytes libres retenidos, aciertos, fallos, pico de bytes en uso)` de los búferes grandes.
pub fn estado_reserva() -> (usize, usize, usize, usize, usize) {
    let libres = LIBRES.lock().map(|g| g.bytes).unwrap_or(0);
    (EN_USO.load(Relaxed), libres, ACIERTOS.load(Relaxed), FALLOS.load(Relaxed), PICO_EN_USO.load(Relaxed))
}

static VENENO: AtomicBool = AtomicBool::new(false);

/// Solo para pruebas: los `Buf64::sin_iniciar` salen llenos de NaN.
pub fn envenenar_reserva(si: bool) {
    VENENO.store(si, Relaxed);
}

pub(crate) fn envenenado() -> bool {
    VENENO.load(Relaxed)
}
