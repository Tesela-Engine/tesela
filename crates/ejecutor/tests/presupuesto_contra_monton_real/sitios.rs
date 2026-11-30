//! Asignador de prueba que cuenta los bytes vivos del montón y, si se le pide, atribuye las reservas grandes al primer
//! marco del motor de su pila: así el banco dice QUIÉN tenía la memoria en el pico, no solo cuánta era.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

pub struct Rastreador;
pub static VIVOS: AtomicUsize = AtomicUsize::new(0);
pub static PICO: AtomicUsize = AtomicUsize::new(0);
static RASTREAR: AtomicBool = AtomicBool::new(false);
/// Reservas desde este tamaño se atribuyen a su sitio.
const UMBRAL: usize = 256 << 10;

thread_local! {
    static DENTRO: Cell<bool> = const { Cell::new(false) };
}

#[derive(Default)]
struct Mapa {
    vivas: HashMap<usize, (usize, u32)>,
    por_sitio: Vec<usize>,
    nombres: Vec<String>,
    indice: HashMap<String, u32>,
    foto_total: usize,
    foto: Vec<usize>,
}

static MAPA: Mutex<Option<Mapa>> = Mutex::new(None);

/// Marcos que no dicen quién pidió la memoria (el asignador, los contenedores y los constructores genéricos).
const SALTAR: &[&str] = &[
    "std::", "core::", "alloc::", "<alloc::", "<core::", "<std::", "presupuesto_contra_monton_real::", "__rust", "nucleo::tensor::", "<nucleo::tensor",
    "rutinas::memoria", "rutinas::Buf64", "<rutinas::Buf64", "rutinas::reserva", "hashbrown", "backtrace", "RtlUserThread",
    "BaseThreadInitThunk", "invoke_main", "<unknown>", "<T as ", "<[", "<&", "Vec<", "<Vec", "<ejecutor::Plan", "ejecutor::Plan::",
];

fn sitio() -> String {
    let bt = std::backtrace::Backtrace::force_capture().to_string();
    let mut marcos = bt.lines().filter_map(|l| {
        let l = l.trim();
        let (num, resto) = l.split_once(": ")?;
        num.parse::<u32>().ok()?;
        Some(resto.trim())
    });
    let mut v = Vec::new();
    for m in marcos.by_ref() {
        if !SALTAR.iter().any(|s| m.starts_with(s) || m.contains("::{{closure}}") && m.starts_with("rutinas::pool")) {
            let corto: String = m.split("::h").next().unwrap_or(m).chars().take(90).collect();
            v.push(corto);
            if v.len() == 2 {
                break;
            }
        }
    }
    if v.is_empty() { "(sin marco del motor)".into() } else { v.join(" <- ") }
}

fn alta(p: *mut u8, tam: usize) {
    let v = VIVOS.fetch_add(tam, Relaxed) + tam;
    PICO.fetch_max(v, Relaxed);
    if tam < UMBRAL || !RASTREAR.load(Relaxed) || DENTRO.try_with(|d| d.replace(true)).unwrap_or(true) {
        return;
    }
    let s = sitio();
    if let Ok(mut g) = MAPA.lock()
        && let Some(m) = g.as_mut()
    {
        let i = match m.indice.get(&s) {
            Some(&i) => i,
            None => {
                m.nombres.push(s.clone());
                m.por_sitio.push(0);
                m.indice.insert(s, (m.nombres.len() - 1) as u32);
                (m.nombres.len() - 1) as u32
            }
        };
        m.por_sitio[i as usize] += tam;
        m.vivas.insert(p as usize, (tam, i));
        let total = VIVOS.load(Relaxed);
        if total > m.foto_total {
            m.foto_total = total;
            m.foto = m.por_sitio.clone();
        }
    }
    let _ = DENTRO.try_with(|d| d.set(false));
}

fn baja(p: *mut u8, tam: usize) {
    VIVOS.fetch_sub(tam, Relaxed);
    if tam < UMBRAL || !RASTREAR.load(Relaxed) || DENTRO.try_with(|d| d.replace(true)).unwrap_or(true) {
        return;
    }
    if let Ok(mut g) = MAPA.lock()
        && let Some(m) = g.as_mut()
        && let Some((t, i)) = m.vivas.remove(&(p as usize))
    {
        m.por_sitio[i as usize] -= t;
    }
    let _ = DENTRO.try_with(|d| d.set(false));
}

unsafe impl GlobalAlloc for Rastreador {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // SAFETY: se delega en el asignador del sistema con el mismo `Layout`.
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            alta(p, l.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        // SAFETY: ídem.
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            alta(p, l.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        baja(p, l.size());
        // SAFETY: `p` salió de este asignador con este `Layout`.
        unsafe { System.dealloc(p, l) };
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, nuevo: usize) -> *mut u8 {
        // SAFETY: `p` salió de este asignador con `l`; el sistema copia y libera.
        let q = unsafe { System.realloc(p, l, nuevo) };
        if !q.is_null() {
            baja(p, l.size());
            alta(q, nuevo);
        }
        q
    }
}

/// Empieza a atribuir (vacía lo anterior).
pub fn rastrear(si: bool) {
    let _ = DENTRO.try_with(|d| d.set(true));
    if let Ok(mut g) = MAPA.lock() {
        *g = si.then(Mapa::default);
    }
    RASTREAR.store(si, Relaxed);
    let _ = DENTRO.try_with(|d| d.set(false));
}

/// Pone el pico (y la foto) en lo vivo ahora y devuelve ese valor.
pub fn reiniciar_pico() -> usize {
    let v = VIVOS.load(Relaxed);
    PICO.store(v, Relaxed);
    let _ = DENTRO.try_with(|d| d.set(true));
    if let Ok(mut g) = MAPA.lock()
        && let Some(m) = g.as_mut()
    {
        m.foto_total = v;
        m.foto = m.por_sitio.clone();
    }
    let _ = DENTRO.try_with(|d| d.set(false));
    v
}

/// Los sitios con memoria viva en el pico (bytes), de mayor a menor.
pub fn foto() -> Vec<(String, usize)> {
    let _ = DENTRO.try_with(|d| d.set(true));
    let mut r = Vec::new();
    if let Ok(g) = MAPA.lock()
        && let Some(m) = g.as_ref()
    {
        r = m.foto.iter().enumerate().filter(|(_, b)| **b > 0).map(|(i, b)| (m.nombres[i].clone(), *b)).collect();
    }
    let _ = DENTRO.try_with(|d| d.set(false));
    r.sort_by(|a, b| b.1.cmp(&a.1));
    r
}
