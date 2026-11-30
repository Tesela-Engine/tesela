//! Una región que no consigue memoria para su equipo corre sin él: su reserva pasa por cada inferencia, así que abortar ahí
//! tumbaría el proceso por una reserva pequeña (revisión). Binario aparte: el asignador es global.
use rutinas::pool::{en_paralelo, en_region, equipo_en_este_hilo};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};

struct Asignador;
static NEGAR: AtomicBool = AtomicBool::new(false);
static NEGADAS: AtomicUsize = AtomicUsize::new(0);

// SEGURIDAD: delega en `System` con el mismo `Layout`. Niega solo los bloques alineados a 128 (los de `protocolo.rs`), y solo
// mientras dura la prueba; la reserva global ya existe entonces.
unsafe impl GlobalAlloc for Asignador {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if l.align() >= 128 && NEGAR.load(Relaxed) {
            NEGADAS.fetch_add(1, Relaxed);
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static ASIGNADOR: Asignador = Asignador;

fn suma(n: usize) -> usize {
    let sig = AtomicUsize::new(0);
    let total = AtomicUsize::new(0);
    en_paralelo(n, &|| {
        loop {
            let i = sig.fetch_add(1, Relaxed);
            if i >= 100 {
                break;
            }
            total.fetch_add(i, Relaxed);
        }
    });
    total.load(Relaxed)
}

#[test]
fn sin_memoria_la_region_corre_sin_equipo() {
    assert_eq!(en_region(4, || suma(4)), 4950);
    NEGAR.store(true, Relaxed);
    let v = en_region(4, || {
        assert!(!equipo_en_este_hilo());
        suma(4)
    });
    NEGAR.store(false, Relaxed);
    assert_eq!(v, 4950);
    if rutinas::pool::foto().ayudantes > 0 {
        assert!(
            NEGADAS.load(Relaxed) > 0,
            "la región no pidió memoria: la prueba no probó nada"
        );
    }
    assert_eq!(en_region(4, || suma(4)), 4950);
}
