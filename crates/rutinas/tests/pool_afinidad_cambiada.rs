//! la máscara de afinidad del proceso cambiada en caliente. La reserva cuenta sus ayudantes UNA vez, con
//! la máscara del arranque; si después el proceso queda en un solo procesador, todos los ayudantes y quien
//! llama comparten ese procesador. Esta prueba (binario aparte: cambia la máscara de todo el proceso) comprueba que
//! entonces el pool sigue correcto y no se cuelga, e imprime el costo por llamada.
#![cfg(windows)]
use rutinas::pool::en_paralelo;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};
use std::time::{Duration, Instant};

unsafe extern "system" {
    fn GetCurrentProcess() -> isize;
    fn GetProcessAffinityMask(proceso: isize, mascara_proceso: *mut usize, mascara_sistema: *mut usize) -> i32;
    fn SetProcessAffinityMask(proceso: isize, mascara: usize) -> i32;
    fn GetProcessTimes(proceso: isize, creacion: *mut u64, salida: *mut u64, nucleo: *mut u64, usuario: *mut u64) -> i32;
}

/// Segundos de CPU (usuario + núcleo) del proceso.
fn cpu() -> f64 {
    let (mut a, mut b, mut k, mut u) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: pseudo-manejador del proceso actual y cuatro variables locales vivas (FILETIME = 2 x u32 = u64).
    assert!(unsafe { GetProcessTimes(GetCurrentProcess(), &mut a, &mut b, &mut k, &mut u) } != 0);
    (k + u) as f64 * 100e-9
}

fn mascara() -> usize {
    let (mut p, mut s) = (0usize, 0usize);
    // SAFETY: pseudo-manejador del proceso actual y dos variables locales vivas.
    assert!(unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut p, &mut s) } != 0);
    p
}

fn poner(m: usize) {
    // SAFETY: pseudo-manejador del proceso actual; `m` es un subconjunto no vacío de la máscara del proceso.
    assert!(unsafe { SetProcessAffinityMask(GetCurrentProcess(), m) } != 0, "SetProcessAffinityMask falló");
}

const TAREAS: usize = 64;

/// `llamadas` llamadas de 64 tareas de ~2 us; devuelve us por llamada y comprueba que cada tarea se hizo una vez.
fn medir(llamadas: usize) -> f64 {
    let t0 = Instant::now();
    for _ in 0..llamadas {
        let sig = AtomicUsize::new(0);
        let suma = AtomicU64::new(0);
        en_paralelo(8, &|| loop {
            let i = sig.fetch_add(1, Relaxed);
            if i >= TAREAS {
                break;
            }
            let mut x = i as u64 + 1;
            for _ in 0..2000 {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            }
            std::hint::black_box(x);
            suma.fetch_add(i as u64 + 1, Relaxed);
        });
        assert_eq!(suma.load(Relaxed), (TAREAS * (TAREAS + 1) / 2) as u64);
    }
    t0.elapsed().as_secs_f64() * 1e6 / llamadas as f64
}

#[test]
fn mascara_reducida_a_un_procesador_en_caliente() {
    let original = mascara();
    // arranca la reserva con la máscara completa
    en_paralelo(8, &|| {});
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let llamadas: usize = entorno::var("POOL_AFINIDAD_LLAMADAS").ok().and_then(|v| v.parse().ok()).unwrap_or(2000);
        let (c0, t0) = (cpu(), Instant::now());
        let base = medir(llamadas);
        let nucleos = (cpu() - c0) / t0.elapsed().as_secs_f64();
        let uno = original & original.wrapping_neg();
        poner(uno);
        let reducida = medir(llamadas);
        // y el motor ocioso un rato con la máscara reducida: los ayudantes se duermen y vuelven a servir
        std::thread::sleep(Duration::from_millis(50));
        let tras_ocio = medir(llamadas / 4);
        poner(original);
        let _ = tx.send((base, reducida, tras_ocio, nucleos));
    });
    let r = rx.recv_timeout(Duration::from_secs(300));
    poner(original);
    let (base, reducida, tras_ocio, nucleos) = r.expect("con la máscara reducida a un procesador el pool se colgó (o murió el hilo)");
    // con un procesador el piso es la suma de las tareas (64 x ~2 us de un núcleo): lo que se mide es lo que el pool
    // añade encima cuando los ayudantes no tienen dónde correr
    let serie = {
        let t0 = Instant::now();
        for _ in 0..200 {
            let sig = AtomicUsize::new(0);
            en_paralelo(1, &|| loop {
                let i = sig.fetch_add(1, Relaxed);
                if i >= TAREAS {
                    break;
                }
                let mut x = i as u64 + 1;
                for _ in 0..2000 {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                }
                std::hint::black_box(x);
            });
        }
        t0.elapsed().as_secs_f64() * 1e6 / 200.0
    };
    eprintln!(
        "afinidad: máscara {original:#x}; us/llamada: completa {base:.1} ({nucleos:.1} núcleos ocupados para 8 participantes), un procesador {reducida:.1} (serie {serie:.1}, {:.2}x), tras ocio {tras_ocio:.1}",
        reducida / serie
    );
    // sin tope de tiempo aquí (el procesador que queda lo comparten otros procesos de la máquina): la prueba exige que
    // termine y que cada llamada haga todas sus tareas
    // costo de una vuelta de la espera de quien cierra cuando ya cede el procesador (para el plazo del contador)
    let t0 = Instant::now();
    for _ in 0..1_000_000 {
        std::thread::yield_now();
    }
    let ns = t0.elapsed().as_secs_f64() * 1e3;
    eprintln!("yield_now: {ns:.0} ns por vuelta; 2^32 vueltas = {:.0} s", ns * 4294967296.0 / 1e9);
}
