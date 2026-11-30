//! Carreras de la región paralela (revisión). Cada prueba apunta a una carrera con nombre. Corren en
//! nativo y bajo Miri (`cfg!(miri)` reduce las vueltas), que detecta carreras de datos con memoria débil y accesos a pilas
//! ya soltadas: en Windows no hay TSan. Las celdas se escriben SIN atómicos: si faltara el Release/Acquire de `salir` y del
//! cierre, Miri lo reporta aquí; y cada tarea debe correr exactamente una vez (ni trabajo perdido ni doble ejecución).
use rutinas::pool::{en_paralelo, en_region, equipo_en_este_hilo};
use std::cell::UnsafeCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::time::Instant;

/// Sin ayudantes (`TESELA_POOL_AYUDANTES=0`) `en_region` no abre equipo: es el contrato, no un fallo.
fn esperado() -> bool {
    rutinas::pool::foto().ayudantes > 0
}

/// `en_region` es solo una optimización: si otra prueba está creando la reserva u ocupa las ranuras, `cuerpo` corre sin equipo y
/// eso no es un fallo. Reintenta hasta abrirlo, para que estas pruebas miren el equipo y no pasen en vacío.
fn con_equipo(n: usize, mut cuerpo: impl FnMut()) {
    let t0 = Instant::now();
    loop {
        let mut hecho = false;
        en_region(n, || {
            if equipo_en_este_hilo() == esperado() {
                cuerpo();
                hecho = true;
            }
        });
        if hecho {
            return;
        }
        assert!(t0.elapsed().as_secs() < 60, "la región no abrió equipo en 60 s");
        std::thread::yield_now();
    }
}

fn veces(nativo: usize, miri: usize) -> usize {
    if cfg!(miri) { miri } else { nativo }
}

struct Celdas(Vec<UnsafeCell<u32>>);
// SEGURIDAD: cada índice sale una sola vez de la cola atómica y quien llama las lee cuando ya no queda nadie dentro.
unsafe impl Sync for Celdas {}
impl Celdas {
    fn suma(&self, i: usize) {
        // SEGURIDAD: ver arriba: nadie más tiene el índice `i`.
        unsafe { *self.0[i].get() += 1 };
    }
}

fn cada_tarea_una_vez(n: usize, tareas: usize) {
    let sig = AtomicUsize::new(0);
    let celdas = Celdas((0..tareas).map(|_| UnsafeCell::new(0)).collect());
    en_paralelo(n, &|| {
        loop {
            let i = sig.fetch_add(1, Relaxed);
            if i >= tareas {
                break;
            }
            celdas.suma(i);
        }
    });
    for (i, c) in celdas.0.iter().enumerate() {
        // SEGURIDAD: `en_paralelo` ya volvió: ningún participante sigue dentro.
        assert_eq!(unsafe { *c.get() }, 1, "tarea {i} de {tareas}");
    }
}

/// Gira `ms` sin soltar el hilo, para caer alrededor del umbral de disolución (~1 ms); bajo Miri, `ms` cuenta cesiones.
fn hueco(ms: f64) {
    if cfg!(miri) {
        for _ in 0..(ms * 20.0) as usize {
            std::thread::yield_now();
        }
    } else {
        let t = Instant::now();
        while t.elapsed().as_secs_f64() * 1e3 < ms {
            std::hint::spin_loop();
        }
    }
}

/// CARRERA: el dueño cierra mientras un miembro todavía entra a `bucle` (rezagado del aviso). Regiones vacías y cortas, muchas
/// y de varios dueños: un miembro que tocara `eq` o `t` tras el cierre leería una pila soltada.
#[test]
fn regiones_cortas_con_rezagados() {
    std::thread::scope(|s| {
        for k in 0..veces(3, 2) {
            s.spawn(move || {
                for r in 0..veces(20_000, 6) {
                    en_region(2 + (k + r) % 7, || {
                        if r % 3 == 0 {
                            cada_tarea_una_vez(3, 4);
                        }
                    });
                    assert!(!equipo_en_este_hilo());
                }
            });
        }
    });
}

/// CARRERA: un miembro disuelve por hueco justo cuando el dueño publica en el equipo: la llamada debe acabar con quien entró
/// o con el dueño solo, sin perder tareas. Los huecos caen alrededor del umbral; tras disolver, las llamadas van a la global.
#[test]
fn disolucion_contra_publicacion() {
    for r in 0..veces(150, 3) {
        en_region(4, || {
            for k in 0..veces(8, 3) {
                cada_tarea_una_vez(4, 16);
                hueco(0.4 + 0.2 * ((r + k) % 7) as f64);
            }
        });
        assert!(!equipo_en_este_hilo());
    }
}

/// CARRERA: dos dueños se disuelven el equipo el uno al otro mientras cada uno publica y cierra.
#[test]
fn dos_duenos_se_disuelven() {
    std::thread::scope(|s| {
        for k in 0..2usize {
            s.spawn(move || {
                for r in 0..veces(1500, 3) {
                    en_region(4, || {
                        cada_tarea_una_vez(3 + k, 8);
                        cada_tarea_una_vez(2, 2);
                    });
                    if r % 5 == 0 {
                        cada_tarea_una_vez(4, 4);
                    }
                }
            });
        }
    });
}

/// Un hilo de la reserva abre una región desde `f`: es dueño de un equipo mientras sigue contado como ayudante de afuera.
#[test]
fn region_en_un_hilo_de_la_reserva() {
    for _ in 0..veces(300, 2) {
        let sig = AtomicUsize::new(0);
        en_paralelo(4, &|| {
            while sig.fetch_add(1, Relaxed) < 8 {
                en_region(3, || cada_tarea_una_vez(3, 6));
                assert!(!equipo_en_este_hilo());
            }
        });
    }
}

/// Un miembro abre su propia región dentro de una llamada del equipo, y el dueño anida otra (que no hace nada): la de adentro
/// publica en la global, disuelve la de afuera y nadie espera a nadie en círculo.
#[test]
fn region_dentro_de_un_miembro() {
    con_equipo(4, || {
        for _ in 0..veces(300, 2) {
            let sig = AtomicUsize::new(0);
            en_paralelo(4, &|| {
                while sig.fetch_add(1, Relaxed) < 6 {
                    en_region(3, || cada_tarea_una_vez(3, 4));
                }
            });
        }
        assert_eq!(
            equipo_en_este_hilo(),
            esperado(),
            "el dueño perdió su equipo: solo debe cerrarlo su guardia"
        );
    });
    assert!(!equipo_en_este_hilo());
}

/// `EQUIPO` es por hilo: un hilo lanzado desde `cuerpo` no lo hereda y puede abrir su propia región.
#[test]
fn un_hilo_nuevo_no_hereda_el_equipo() {
    con_equipo(3, || {
        std::thread::scope(|s| {
            s.spawn(|| {
                assert!(!equipo_en_este_hilo());
                con_equipo(3, || cada_tarea_una_vez(3, 8));
                assert!(!equipo_en_este_hilo());
            });
        });
        cada_tarea_una_vez(3, 8);
    });
}

/// CARRERA: `cuerpo` entra en pánico con el equipo girando. La guardia debe borrar `EQUIPO` (si no, la llamada siguiente lee
/// una pila soltada: en silencio salvo bajo Miri, por eso se mira el puntero) y esperar a los miembros.
#[test]
fn panico_del_cuerpo_con_el_equipo_girando() {
    for r in 0..veces(2000, 4) {
        let v = catch_unwind(AssertUnwindSafe(|| {
            en_region(4, || {
                cada_tarea_una_vez(4, 4);
                if r % 2 == 0 {
                    hueco(0.01);
                }
                panic!("cuerpo");
            })
        }));
        assert!(v.is_err());
        assert!(
            !equipo_en_este_hilo(),
            "el pánico dejó el puntero al equipo colgando"
        );
        cada_tarea_una_vez(4, 4);
    }
}

/// Región anidada en el mismo hilo: al salir la de adentro (que no hace nada) el equipo de afuera sigue.
#[test]
fn la_anidada_no_borra_el_equipo_de_afuera() {
    con_equipo(3, || {
        en_region(3, || cada_tarea_una_vez(3, 4));
        assert_eq!(equipo_en_este_hilo(), esperado());
        cada_tarea_una_vez(3, 4);
    });
    assert!(!equipo_en_este_hilo());
}

/// Tamaños sin sentido: más que la reserva y más que cualquier tope del protocolo. No deben entrar en pánico al reservar.
#[test]
fn tamanos_enormes() {
    for n in [65usize, 1000, usize::MAX] {
        assert_eq!(en_region(n, || 5), 5);
        en_region(n, || cada_tarea_una_vez(n, 8));
    }
}
