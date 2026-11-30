//! Estrés de `pool::en_paralelo`: llamadas con `n` y tareas al azar, pánicos inyectados (en quien llama o en un
//! ayudante), llamadas anidadas y varios dueños a la vez. Tras cada llamada: nadie sigue dentro, toda tarea quedó hecha y
//! visible (si no hubo pánico), el pánico inyectado siempre llega a quien llama y nunca entran más de `n` participantes.
//! Por omisión ~40 mil llamadas; `TESELA_POOL_ESTRES=k` hace k llamadas en total (se probó con 10^6 y más).
use rutinas::pool::en_paralelo;
use std::cell::UnsafeCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::time::Duration;

const MAX_TAREAS: usize = 48;

struct Celdas([UnsafeCell<u32>; MAX_TAREAS]);
// SAFETY: la celda `i` la escribe solo quien toma la tarea `i` (índice atómico) y se lee al volver de `en_paralelo`.
unsafe impl Sync for Celdas {}

impl Celdas {
    /// Por método, para que el cierre capture `Celdas` entero (que es `Sync`) y no el arreglo de celdas.
    fn poner(&self, i: usize) {
        // SAFETY: la tarea `i` la toma un solo participante (índice atómico).
        unsafe { *self.0[i].get() = i as u32 + 1 };
    }
}

struct Azar(u64);
impl Azar {
    fn sig(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn hasta(&mut self, k: u64) -> usize {
        (self.sig() % k) as usize
    }
}

static LLAMADAS: AtomicUsize = AtomicUsize::new(0);

fn silenciar() {
    static UNA: std::sync::Once = std::sync::Once::new();
    UNA.call_once(|| {
        let previo = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let p = info.payload();
            let m = p.downcast_ref::<&str>().copied().or_else(|| p.downcast_ref::<String>().map(|s| s.as_str())).unwrap_or("");
            if !m.starts_with("inyectado") && !m.contains("hilo de la reserva") {
                previo(info);
            }
        }));
    });
}

/// Una llamada con su estado en esta pila. `panico`: tarea que entra en pánico (si existe). `prof`: anidamiento que queda.
fn llamada(az: &mut Azar, prof: usize) -> Result<(), ()> {
    LLAMADAS.fetch_add(1, Relaxed);
    let n = 1 + az.hasta(12);
    let tareas = az.hasta(MAX_TAREAS as u64 + 1);
    let panico = if az.hasta(16) == 0 { Some(az.hasta(MAX_TAREAS as u64)) } else { None };
    let anidar = prof > 0 && az.hasta(8) == 0;
    let semilla = az.sig();
    let sig = AtomicUsize::new(0);
    let dentro = AtomicUsize::new(0);
    let participantes = AtomicUsize::new(0);
    let celdas = Celdas(std::array::from_fn(|_| UnsafeCell::new(0)));
    let r = catch_unwind(AssertUnwindSafe(|| {
        en_paralelo(n, &|| {
            dentro.fetch_add(1, AcqRel);
            participantes.fetch_add(1, Relaxed);
            struct Sal<'a>(&'a AtomicUsize);
            impl Drop for Sal<'_> {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, AcqRel);
                }
            }
            let _sal = Sal(&dentro);
            loop {
                let i = sig.fetch_add(1, Relaxed);
                if i >= tareas {
                    break;
                }
                if Some(i) == panico {
                    panic!("inyectado: tarea {i}");
                }
                if anidar && i == 0 {
                    let mut az2 = Azar(semilla | 1);
                    // el pánico de adentro se repite afuera (lo cuenta la tarea 0)
                    if llamada(&mut az2, prof - 1).is_err() {
                        panic!("inyectado: anidado");
                    }
                }
                celdas.poner(i);
            }
        });
    }));
    assert_eq!(dentro.load(Acquire), 0, "en_paralelo volvió con participantes dentro (n={n})");
    let p = participantes.load(Relaxed);
    assert!(p <= n, "{p} participantes con n={n}");
    let inyectado = panico.is_some_and(|k| k < tareas);
    match r {
        Ok(()) => {
            assert!(!inyectado, "se perdió un pánico inyectado (n={n}, tareas={tareas}, pánico={panico:?})");
            for (i, c) in celdas.0.iter().enumerate().take(tareas) {
                // SAFETY: nadie sigue dentro (comprobado arriba).
                assert_eq!(unsafe { *c.get() }, i as u32 + 1, "tarea {i} sin hacer o no visible al volver (n={n})");
            }
            Ok(())
        }
        Err(_) => {
            assert!(inyectado || anidar, "pánico sin inyectar (n={n})");
            Err(())
        }
    }
}

#[test]
fn estres_al_azar_varios_duenos() {
    silenciar();
    let total: usize = entorno::var("POOL_ESTRES").ok().and_then(|v| v.parse().ok()).unwrap_or(40_000);
    let hilos = 6usize;
    let (tx, rx) = std::sync::mpsc::channel();
    for h in 0..hilos {
        let tx = tx.clone();
        std::thread::spawn(move || {
            let mut az = Azar(0x9E37_79B9_7F4A_7C15 ^ (h as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03));
            let mut pan = 0usize;
            while LLAMADAS.load(Relaxed) < total {
                // a ratos, una pausa para que los ayudantes lleguen a dormirse
                if az.hasta(512) == 0 {
                    std::thread::sleep(Duration::from_micros(300 + az.hasta(1000) as u64));
                }
                pan += llamada(&mut az, 2).is_err() as usize;
            }
            let _ = tx.send(pan);
        });
    }
    drop(tx);
    let plazo = Duration::from_secs(60 + total as u64 / 2_000);
    let mut panicos = 0;
    for _ in 0..hilos {
        panicos += rx.recv_timeout(plazo).expect("el estrés se colgó o un hilo murió");
    }
    eprintln!("llamadas {} (incluidas anidadas), pánicos propagados {panicos}", LLAMADAS.load(Relaxed));
    assert!(panicos > 0);
}
