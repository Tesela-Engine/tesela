//! despertar del pool. Va en su propio binario (proceso aparte): en `pool_concurrencia` las demás pruebas, que corren
//! a la vez, despiertan a los ayudantes con sus propios avisos y taparían un aviso perdido de esta.
use rutinas::pool::en_paralelo;
use std::sync::atomic::{AtomicBool, Ordering::*};

fn es_ayudante() -> bool {
    std::thread::current().name() == Some("motor-reserva")
}

/// Con los ayudantes ya dormidos (tras la espera activa), un trabajo nuevo debe despertarlos: si un aviso se perdiera,
/// quien llama haría todo solo para siempre (sin UB, pero el pool dejaría de servir).
#[test]
fn despierta_a_los_dormidos() {
    let rondas = if cfg!(miri) { 2 } else { 30 };
    for _ in 0..rondas {
        std::thread::sleep(std::time::Duration::from_millis(if cfg!(miri) { 5 } else { 30 }));
        let entro = AtomicBool::new(false);
        en_paralelo(4, &|| {
            if es_ayudante() {
                entro.store(true, Release);
                return;
            }
            // quien llama espera (con plazo) a que entre un ayudante
            let t = std::time::Instant::now();
            while !entro.load(Acquire) && t.elapsed() < std::time::Duration::from_secs(5) {
                std::thread::yield_now();
            }
        });
        assert!(entro.load(Acquire), "ningún ayudante despertó para un trabajo nuevo");
    }
}

/// Un pánico de un ayudante cuya carga entra en pánico al soltarse: si el ayudante suelta la carga fuera de
/// `catch_unwind`, muere todavía contado en `activos` y quien llama lo espera para siempre. Va aquí (proceso aparte)
/// porque antes de la corrección dejaba un hilo girando.
#[test]
fn carga_de_panico_que_explota_al_soltarse_no_cuelga() {
    struct Bomba;
    impl Drop for Bomba {
        fn drop(&mut self) {
            panic!("inyectado: la carga explota al soltarse");
        }
    }
    let previo = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut propagados = 0;
        for _ in 0..if cfg!(miri) { 2 } else { 20 } {
            let entro = AtomicBool::new(false);
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                en_paralelo(4, &|| {
                    if es_ayudante() {
                        entro.store(true, Release);
                        std::panic::panic_any(Bomba);
                    }
                    let t = std::time::Instant::now();
                    while !entro.load(Acquire) && t.elapsed() < std::time::Duration::from_secs(2) {
                        std::thread::yield_now();
                    }
                })
            }));
            propagados += r.is_err() as usize;
        }
        let _ = tx.send(propagados);
    });
    let r = rx.recv_timeout(std::time::Duration::from_secs(if cfg!(miri) { 600 } else { 60 }));
    std::panic::set_hook(previo);
    let propagados = r.expect("en_paralelo se colgó esperando a un ayudante muerto");
    assert!(propagados > 0, "ningún pánico de ayudante llegó a quien llama");
}
