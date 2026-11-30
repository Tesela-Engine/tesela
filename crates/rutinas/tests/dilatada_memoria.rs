//! lo que reserva una llamada de Conv dilatada (f32 y bf16) no pasa de lo que declara `bytes_trabajo`.
use rutinas::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
struct Cuenta;
static VIVO: AtomicUsize = AtomicUsize::new(0);
static PICO: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Cuenta {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            PICO.fetch_max(VIVO.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        VIVO.fetch_sub(l.size(), Relaxed);
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static A: Cuenta = Cuenta;

fn pico_contra_contado(bf: bool, pl: usize, pr: usize) {
    if bf && !hay_bf16() {
        return;
    }
    let g = Geom { cin: 16, cout: 16, kh: 1, kw: 257, sh: 1, sw: 1, pt: 0, pl, pb: 0, pr };
    let p = Params { pesos: vec![0.25; g.cout * g.cin * g.kh * g.kw], sesgo: None, escala: None, desplazamiento: None, activacion: Activacion::Ninguna, residual_antes: false };
    let c = ConvDensa::nueva(g, Formato::Nchwc16, p).unwrap().con_dilatacion(1, 64).unwrap();
    let c = if bf { c.con_bf16().unwrap() } else { c };
    let (h, w) = (1, 16385);
    let e = vec![0.5f32; c.tam_entrada(h, w)];
    let mut s = vec![0.0f32; c.tam_salida(h, w).unwrap()];
    c.ejecutar(h, w, &e, &mut s, None).unwrap();
    let ini = VIVO.load(Relaxed);
    PICO.store(ini, Relaxed);
    c.ejecutar(h, w, &e, &mut s, None).unwrap();
    let pico = PICO.load(Relaxed) - ini;
    let contado = c.bytes_trabajo(h, w);
    assert!(pico <= 2 * contado + (64 << 10), "reservó {pico} B y declaró {contado} B");
}

/// Las tomas de borde se generan por píxel: el pico no crece con K·min(w, K·d). Un solo `#[test]`: el contador de
/// reservas es global y dos pruebas en paralelo se sumarían.
#[test]
fn dilatada_no_reserva_mas_que_lo_contado() {
    pico_contra_contado(true, 8192, 8192);
    pico_contra_contado(false, 0, 16384);
    pico_contra_contado(false, 8192, 8192);
}
