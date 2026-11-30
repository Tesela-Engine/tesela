//! `fork` con una región abierta (solo Linux; revisión). El hijo hereda la memoria pero solo el hilo que
//! llamó a `fork`: la ranura de la región de otro hilo queda ocupada para siempre y sus miembros no existen. El hilo que hace
//! `fork` no hereda ningún equipo (`EQUIPO` es por hilo), así que debe poder abrir regiones y correr solo.
#![cfg(target_os = "linux")]
use rutinas::pool::{en_paralelo, en_region, equipo_en_este_hilo};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::time::{Duration, Instant};

unsafe extern "C" {
    fn fork() -> i32;
    fn waitpid(pid: i32, estado: *mut i32, opciones: i32) -> i32;
    fn kill(pid: i32, senal: i32) -> i32;
    fn alarm(segundos: u32) -> u32;
    fn _exit(codigo: i32) -> !;
}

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

/// Espera al hijo con plazo. Devuelve su código, o `None` si no acabó (cuelgue) o murió por una señal.
fn esperar(pid: i32, plazo: Duration) -> Option<i32> {
    let t = Instant::now();
    while t.elapsed() < plazo {
        let mut e = 0;
        // SEGURIDAD: `e` es un entero válido; WNOHANG = 1.
        let r = unsafe { waitpid(pid, &mut e, 1) };
        if r == pid {
            return if e & 0x7f == 0 {
                Some((e >> 8) & 0xff)
            } else {
                None
            };
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    // SEGURIDAD: `pid` es un hijo nuestro; 9 = SIGKILL.
    unsafe {
        kill(pid, 9);
        waitpid(pid, std::ptr::null_mut(), 0);
    }
    None
}

/// Otro hilo está dentro de una región (con miembros y llamadas en curso) mientras este hace `fork`: el hijo corre regiones y
/// llamadas solo y acaba. Se repite porque el instante del `fork` cae en puntos distintos de la región.
#[test]
fn fork_con_la_region_de_otro_hilo() {
    let soltar = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            while !soltar.load(Relaxed) {
                en_region(4, || {
                    for _ in 0..50 {
                        assert_eq!(suma(4), 4950);
                    }
                });
            }
        });
        std::thread::sleep(Duration::from_millis(20));
        for _ in 0..40 {
            // SEGURIDAD: el hijo solo usa el pool, cuyo estado es memoria heredada, y sale con `_exit`.
            let pid = unsafe { fork() };
            assert!(pid >= 0);
            if pid == 0 {
                unsafe { alarm(20) };
                let ok = !equipo_en_este_hilo()
                    && en_region(4, || suma(4) + suma(4)) == 9900
                    && suma(4) == 4950;
                unsafe { _exit(if ok { 0 } else { 3 }) };
            }
            assert_eq!(
                esperar(pid, Duration::from_secs(30)),
                Some(0),
                "el hijo se colgó o falló con una región ajena abierta"
            );
        }
        soltar.store(true, Relaxed);
    });
}

/// `fork` DESDE `cuerpo`, con miembros dentro: el hijo hereda el puntero al equipo y los contadores de activos de hilos que no
/// existen. Hoy eso no es alcanzable desde Python (nada de Python corre dentro de `cuerpo`) y equivale a `fork` dentro de `f`
/// en `main`. La prueba documenta el comportamiento: el hijo acaba por `_exit` sin cerrar la región, que es lo único seguro.
#[test]
fn fork_desde_el_cuerpo_y_salir_sin_cerrar() {
    en_region(4, || {
        assert_eq!(suma(4), 4950);
        // SEGURIDAD: el hijo solo llama a `_exit`.
        let pid = unsafe { fork() };
        assert!(pid >= 0);
        if pid == 0 {
            unsafe { _exit(0) };
        }
        assert_eq!(esperar(pid, Duration::from_secs(30)), Some(0));
        assert_eq!(suma(4), 4950);
    });
}

/// El caso que NO tiene salida: el hijo intenta CERRAR una región heredada con miembros dentro y se queda esperando a hilos que
/// no existen. Ignorada a propósito: documenta el límite conocido; correr con `--ignored` para verlo.
#[test]
#[ignore = "documenta un cuelgue conocido del hijo: solo alcanzable con fork dentro de cuerpo"]
fn fork_desde_el_cuerpo_y_cerrar_se_cuelga_en_el_hijo() {
    let mut hijo = 0;
    en_region(4, || {
        let t = Instant::now();
        // el equipo debe tener un miembro dentro cuando se hace el fork
        while rutinas::pool::foto().activos == 0 && t.elapsed() < Duration::from_secs(5) {
            suma(4);
        }
        // SEGURIDAD: el hijo solo sigue con la región heredada y sale con `_exit` si llega a cerrarla.
        hijo = unsafe { fork() };
        assert!(hijo >= 0);
    });
    if hijo == 0 {
        unsafe { _exit(0) };
    }
    assert_eq!(
        esperar(hijo, Duration::from_secs(3)),
        None,
        "el hijo cerró la región: el límite documentado ya no existe"
    );
}
