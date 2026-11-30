//! `fork` en Linux con la reserva de hilos arrancando o arrancada.
//!
//! El hijo de un `fork` hereda la memoria de la reserva pero no sus ayudantes. Si el `fork` cae mientras otro hilo del
//! padre está dentro del `get_or_init` de la reserva (lanzando los ayudantes), el `OnceLock` queda «en curso» para
//! siempre en el hijo y su primer `en_paralelo` espera para siempre. Cada intento corre en un proceso nuevo (este mismo
//! binario, `POOL_FORK_INTERMEDIO=retardo_us`): un hilo hace el PRIMER `en_paralelo` del proceso (con 31 ayudantes, para
//! que el arranque dure lo bastante) y el hilo principal hace `fork` tras un retardo. El nieto llama a `en_paralelo` y
//! sale; el intermediario lo espera 5 s y lo mata si sigue vivo. Pasa si ningún nieto se cuelga y todos suman bien.
#![cfg(target_os = "linux")]
#![allow(unsafe_code)]

use rutinas::pool::en_paralelo;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::time::{Duration, Instant};

unsafe extern "C" {
    fn fork() -> i32;
    fn waitpid(pid: i32, estado: *mut i32, opciones: i32) -> i32;
    fn kill(pid: i32, senal: i32) -> i32;
    fn _exit(codigo: i32) -> !;
}

const WNOHANG: i32 = 1;
const SIGKILL: i32 = 9;
const AYUDANTES: &str = "31";

/// Suma 0..n repartida en `en_paralelo`: la comprobación de que el trabajo se hizo entero (en serie o en paralelo).
fn suma(n: usize) -> usize {
    let siguiente = AtomicUsize::new(0);
    let total = AtomicUsize::new(0);
    en_paralelo(8, &|| {
        loop {
            let i = siguiente.fetch_add(64, Relaxed);
            if i >= n {
                break;
            }
            total.fetch_add((i..(i + 64).min(n)).sum::<usize>(), Relaxed);
        }
    });
    total.load(Relaxed)
}

/// El proceso intermediario: códigos 0 = el nieto terminó bien, 2 = colgado (se mató), 3 = el nieto sumó mal o murió.
fn intermedio(retardo_us: u64) -> ! {
    let primero = std::thread::spawn(|| suma(100_000));
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_micros(retardo_us) {
        std::hint::spin_loop();
    }
    // SAFETY: en el hijo solo se llama a `suma` (atómicos y, con la reserva, `en_paralelo`) y a `_exit`
    let pid = unsafe { fork() };
    if pid == 0 {
        let ok = suma(10_000) == (0..10_000usize).sum::<usize>();
        unsafe { _exit(if ok { 0 } else { 3 }) }
    }
    let mut estado = 0i32;
    let t1 = Instant::now();
    let codigo = loop {
        // SAFETY: `pid` es el hijo de este proceso y `estado` es un i32 vivo
        let r = unsafe { waitpid(pid, &mut estado, WNOHANG) };
        if r == pid {
            // WIFEXITED y WEXITSTATUS de glibc
            break if estado & 0x7f == 0 && (estado >> 8) & 0xff == 0 { 0 } else { 3 };
        }
        if t1.elapsed() > Duration::from_secs(5) {
            unsafe {
                kill(pid, SIGKILL);
                waitpid(pid, &mut estado, 0);
            }
            break 2;
        }
        std::thread::sleep(Duration::from_millis(2));
    };
    let _ = primero.join();
    unsafe { _exit(codigo) }
}

#[test]
fn fork_con_la_reserva_arrancando_no_cuelga_al_hijo() {
    if let Ok(v) = std::env::var("POOL_FORK_INTERMEDIO") {
        intermedio(v.parse().unwrap_or(0));
    }
    let exe = std::env::current_exe().unwrap();
    let rondas: u64 = std::env::var("POOL_FORK_RONDAS").ok().and_then(|v| v.parse().ok()).unwrap_or(48);
    let (mut colgados, mut mal) = (0, 0);
    for k in 0..rondas {
        // retardos de 0 a ~2.4 ms: el arranque de 31 ayudantes cae en esa ventana
        let retardo = (k * 50) % 2400;
        let st = std::process::Command::new(&exe)
            .args(["--exact", "fork_con_la_reserva_arrancando_no_cuelga_al_hijo", "--test-threads=1", "--nocapture"])
            .env("POOL_FORK_INTERMEDIO", retardo.to_string())
            .env("TESELA_POOL_AYUDANTES", AYUDANTES)
            .stdout(std::process::Stdio::null())
            .status()
            .unwrap();
        match st.code() {
            Some(0) => {}
            Some(2) => colgados += 1,
            _ => mal += 1,
        }
    }
    assert_eq!((colgados, mal), (0, 0), "de {rondas} hijos: {colgados} colgados, {mal} con error");
}

/// Tras un `fork` con la reserva ya arrancada (y ayudantes trabajando en el padre en otro hilo), el hijo hace el trabajo
/// entero y no espera a ayudantes que en él no existen.
#[test]
fn fork_con_la_reserva_trabajando_el_hijo_termina() {
    if std::env::var("POOL_FORK_INTERMEDIO").is_ok() {
        return;
    }
    assert_eq!(suma(100_000), (0..100_000usize).sum::<usize>());
    let parar = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let p = parar.clone();
    let ocupado = std::thread::spawn(move || {
        while !p.load(Relaxed) {
            suma(200_000);
        }
    });
    let mut fallos = 0;
    for _ in 0..16 {
        std::thread::sleep(Duration::from_millis(3));
        // SAFETY: en el hijo solo `suma` y `_exit`
        let pid = unsafe { fork() };
        if pid == 0 {
            let ok = (0..20).all(|_| suma(50_000) == (0..50_000usize).sum::<usize>());
            unsafe { _exit(if ok { 0 } else { 3 }) }
        }
        let mut estado = 0i32;
        let t0 = Instant::now();
        loop {
            let r = unsafe { waitpid(pid, &mut estado, WNOHANG) };
            if r == pid {
                if !(estado & 0x7f == 0 && (estado >> 8) & 0xff == 0) {
                    fallos += 1;
                }
                break;
            }
            if t0.elapsed() > Duration::from_secs(5) {
                unsafe {
                    kill(pid, SIGKILL);
                    waitpid(pid, &mut estado, 0);
                }
                fallos += 1;
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    parar.store(true, Relaxed);
    ocupado.join().unwrap();
    assert_eq!(fallos, 0, "{fallos} de 16 hijos colgados o con la suma mal");
}
