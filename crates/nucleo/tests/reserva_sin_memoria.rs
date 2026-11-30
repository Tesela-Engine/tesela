//! La reserva de tensores: sin memoria para su contabilidad no aborta, y contra varios hilos no descuadra su cuenta,
//! no pasa de su tope ni entrega un búfer reciclado como ceros sin limpiar. Binario propio: el asignador y el tope son del proceso.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

use nucleo::Tensor;

thread_local! {
    /// Solo falla el hilo de la prueba: el arnés sigue pidiendo memoria en los suyos.
    static FALLAR: Cell<bool> = const { Cell::new(false) };
}

struct Asignador;

fn fallar() -> bool {
    FALLAR.try_with(Cell::get).unwrap_or(false)
}

// SEGURIDAD: cada método delega en `System` con los mismos argumentos que recibió, y devolver null es una respuesta válida de
// `alloc`, `alloc_zeroed` y `realloc`.
unsafe impl GlobalAlloc for Asignador {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if fallar() { std::ptr::null_mut() } else { unsafe { System.alloc(l) } }
    }

    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if fallar() { std::ptr::null_mut() } else { unsafe { System.alloc_zeroed(l) } }
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }

    unsafe fn realloc(&self, p: *mut u8, l: Layout, nuevo: usize) -> *mut u8 {
        if fallar() { std::ptr::null_mut() } else { unsafe { System.realloc(p, l, nuevo) } }
    }
}

#[global_allocator]
static ASIGNADOR: Asignador = Asignador;

fn candado() -> MutexGuard<'static, ()> {
    static L: Mutex<()> = Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn devolver_sin_memoria_para_la_contabilidad_suelta_el_bufer_y_no_aborta() {
    let _g = candado();
    nucleo::presupuesto::max_memoria(); // lee el entorno y lo guarda: fuera del tramo que falla
    nucleo::fijar_tope_reserva_tensores(1 << 30);
    nucleo::vaciar_reserva_tensores();
    for (f32_, i64_) in [(true, false), (false, true)] {
        let a = f32_.then(|| Tensor::ceros_f32(&[9000]).unwrap());
        let b = i64_.then(|| Tensor::ceros_i64(&[9000]).unwrap());
        FALLAR.with(|f| f.set(true));
        // Primer búfer de su clase: hay que insertar la clase en el mapa y crecer su lista. Infalibles, abortaban el proceso.
        drop(a);
        drop(b);
        FALLAR.with(|f| f.set(false));
        assert_eq!(nucleo::bytes_reserva_tensores(), 0, "sin sitio en la contabilidad el búfer se suelta y no se cuenta");
    }
    // Pasada la falta de memoria, la reserva sigue sana.
    drop(Tensor::ceros_f32(&[9000]).unwrap());
    assert_eq!(nucleo::bytes_reserva_tensores(), 10240 * 4);
    nucleo::vaciar_reserva_tensores();
}

#[test]
fn varios_hilos_no_descuadran_la_cuenta_ni_pasan_el_tope_ni_dan_ceros_sucios() {
    let _g = candado();
    const TOPE: usize = 8 << 20;
    nucleo::fijar_tope_reserva_tensores(TOPE);
    nucleo::vaciar_reserva_tensores();
    let hecho = AtomicBool::new(false);
    std::thread::scope(|s| {
        let obreros: Vec<_> = (0..8usize)
            .map(|h| {
                s.spawn(move || {
                    for i in 0..3000usize {
                        // Recorre las clases finas y cruza a las gruesas (64 K), en f32 e i64.
                        let n = 8180 + (i * 97 + h * 1031) % 70_000;
                        {
                            let mut t = Tensor::sin_iniciar_f32(&[n]).unwrap();
                            t.f32s_mut().fill(7.0);
                            let mut u = Tensor::sin_iniciar_i64(&[n]).unwrap();
                            u.i64s_mut().fill(7);
                        }
                        let t = Tensor::ceros_f32(&[n]).unwrap();
                        assert!(t.f32s().iter().all(|&v| v.to_bits() == 0), "ceros_f32 n={n}");
                        let u = Tensor::ceros_i64(&[n]).unwrap();
                        assert!(u.i64s().iter().all(|&v| v == 0), "ceros_i64 n={n}");
                    }
                })
            })
            .collect();
        let vigia = s.spawn(|| {
            let mut mayor = 0;
            while !hecho.load(Ordering::Relaxed) {
                mayor = mayor.max(nucleo::bytes_reserva_tensores());
                std::thread::yield_now();
            }
            mayor
        });
        for o in obreros {
            o.join().unwrap();
        }
        hecho.store(true, Ordering::Relaxed);
        let mayor = vigia.join().unwrap();
        assert!(mayor <= TOPE, "retuvo {mayor} con tope {TOPE}");
        assert!(mayor > 0, "la prueba no pasó por la reserva");
    });
    // Conservación: soltar búfer por búfer descuenta exactamente lo que se contó.
    assert!(nucleo::bytes_reserva_tensores() > 0);
    nucleo::recortar_reserva_tensores(0);
    assert_eq!(nucleo::bytes_reserva_tensores(), 0);
    nucleo::fijar_tope_reserva_tensores(1 << 30);
}
