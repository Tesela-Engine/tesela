//! Región paralela: dentro de `en_region`, los `en_paralelo` del hilo que la abrió usan un equipo de ayudantes que no
//! vuelve a la reserva entre llamadas. El contrato no cambia: `f` corre en quien llama y en los ayudantes que lleguen, nadie
//! usa `f` tras volver, un pánico se repite en quien llama y la región nunca espera a un ayudante que no llegó.
use rutinas::pool::{en_paralelo, en_region};
use std::collections::HashSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::time::{Duration, Instant};

fn suma_hasta(n: usize, total: usize) -> usize {
    let sig = AtomicUsize::new(0);
    let suma = AtomicUsize::new(0);
    en_paralelo(n, &|| loop {
        let i = sig.fetch_add(1, Relaxed);
        if i >= total {
            break;
        }
        suma.fetch_add(i, Relaxed);
    });
    suma.load(Relaxed)
}

/// Bordes: tamaños de equipo 0, 1, 2, impares y más que la reserva; capas con menos y más participantes que el equipo.
#[test]
fn reparte_y_suma_con_todos_los_tamanos() {
    for n in [0usize, 1, 2, 3, 7, 8, 9, 64] {
        en_region(n, || {
            for m in [0usize, 1, 2, 3, 8, 64] {
                for _ in 0..if cfg!(miri) { 2 } else { 200 } {
                    assert_eq!(suma_hasta(m, 1000), 1000 * 999 / 2, "región {n}, llamada {m}");
                }
            }
        });
    }
}

#[test]
fn devuelve_el_valor_del_cuerpo() {
    assert_eq!(en_region(4, || suma_hasta(4, 10)), 45);
    assert_eq!(en_region(1, || 7), 7);
}

/// Una región dentro de otra no abre un segundo equipo: corre en el primero.
#[test]
fn anidada_en_el_mismo_hilo() {
    let v = en_region(4, || en_region(4, || suma_hasta(4, 100)) + suma_hasta(4, 100));
    assert_eq!(v, 2 * 4950);
}

/// Un `en_paralelo` dentro de `f`, en el dueño o en un ayudante del equipo, corre (solo o con quien haya) y acaba.
#[test]
fn llamada_anidada_dentro_de_f() {
    en_region(4, || {
        for _ in 0..if cfg!(miri) { 2 } else { 200 } {
            let total = AtomicUsize::new(0);
            let sig = AtomicUsize::new(0);
            en_paralelo(4, &|| {
                while sig.fetch_add(1, Relaxed) < 8 {
                    total.fetch_add(suma_hasta(3, 10), Relaxed);
                }
            });
            assert_eq!(total.load(Relaxed), 8 * 45);
        }
    });
}

fn hay_ayudante() -> bool {
    let dueno = std::thread::current().id();
    let visto = AtomicBool::new(false);
    let t = Instant::now();
    while !visto.load(Relaxed) && t.elapsed() < Duration::from_secs(5) {
        en_paralelo(2, &|| {
            if std::thread::current().id() != dueno {
                visto.store(true, Relaxed);
            }
            std::hint::spin_loop();
        });
    }
    visto.load(Relaxed)
}

/// El pánico de un ayudante se repite en la llamada, dentro de la región, y el equipo sigue sirviendo.
#[test]
fn panico_de_un_ayudante() {
    let dueno = std::thread::current().id();
    en_region(4, || {
        let mut repetidos = 0;
        let t = Instant::now();
        while repetidos < 50 && t.elapsed() < Duration::from_secs(20) {
            let sig = AtomicUsize::new(0);
            let r = catch_unwind(AssertUnwindSafe(|| {
                en_paralelo(4, &|| {
                    while sig.fetch_add(1, Relaxed) < 64 {
                        if std::thread::current().id() != dueno {
                            panic!("ayudante");
                        }
                        std::thread::yield_now();
                    }
                })
            }));
            repetidos += r.is_err() as usize;
            assert_eq!(suma_hasta(4, 100), 4950);
        }
        assert!(repetidos > 0, "ningún ayudante entró en 20 s");
    });
}

/// El pánico de quien llama sale de la región; la guardia suelta al equipo y la reserva sigue sirviendo.
#[test]
fn panico_del_dueno_sale_de_la_region() {
    for _ in 0..if cfg!(miri) { 3 } else { 100 } {
        let r = catch_unwind(|| {
            en_region(4, || {
                suma_hasta(4, 100);
                en_paralelo(4, &|| panic!("dueño o ayudante"));
            })
        });
        assert!(r.is_err());
        assert_eq!(suma_hasta(4, 100), 4950);
    }
    assert!(hay_ayudante());
}

/// Tras una espera más larga que el giro el equipo se disuelve: las llamadas siguientes siguen teniendo ayudantes.
#[test]
fn tras_un_hueco_largo_sigue_habiendo_ayudantes() {
    en_region(3, || {
        assert!(hay_ayudante());
        for _ in 0..5 {
            std::thread::sleep(Duration::from_millis(20));
            assert!(hay_ayudante(), "nadie volvió tras dormir");
        }
    });
}

/// Si la reserva está ocupada por otro dueño la región no espera: quien llama hace el trabajo y vuelve.
#[test]
fn sin_ayudantes_libres_no_espera() {
    let soltar = AtomicBool::new(false);
    let dentro = AtomicUsize::new(0);
    let plazas = 64;
    std::thread::scope(|s| {
        s.spawn(|| {
            // ocupa a toda la reserva dentro de una región hasta que el otro hilo termine
            en_region(plazas, || {
                en_paralelo(plazas, &|| {
                    dentro.fetch_add(1, Relaxed);
                    while !soltar.load(Relaxed) {
                        std::thread::yield_now();
                    }
                })
            })
        });
        let t = Instant::now();
        while dentro.load(Relaxed) < 2 && t.elapsed() < Duration::from_secs(5) {
            std::thread::yield_now();
        }
        let t = Instant::now();
        en_region(4, || {
            for _ in 0..if cfg!(miri) { 3 } else { 100 } {
                assert_eq!(suma_hasta(4, 100), 4950);
            }
        });
        assert!(t.elapsed() < Duration::from_secs(4), "la región esperó a ayudantes ocupados");
        soltar.store(true, Relaxed);
    });
}

/// Un segundo dueño no se queda sin ayudantes: al publicar en la reserva disuelve el equipo de la región abierta.
#[test]
fn otro_dueno_recupera_a_los_ayudantes() {
    let soltar = AtomicBool::new(false);
    let listo = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            en_region(64, || {
                let hubo = hay_ayudante();
                listo.store(true, Relaxed);
                while !soltar.load(Relaxed) {
                    assert_eq!(suma_hasta(3, 100), 4950);
                }
                assert!(hubo);
            })
        });
        while !listo.load(Relaxed) {
            std::thread::yield_now();
        }
        let hubo = hay_ayudante();
        soltar.store(true, Relaxed);
        assert!(hubo, "el segundo dueño se quedó sin ayudantes");
    });
}

/// Varios dueños abren regiones a la vez, con llamadas de tamaños distintos: nadie pierde trabajo ni se queda colgado.
#[test]
fn varias_regiones_a_la_vez() {
    std::thread::scope(|s| {
        for k in 0..6usize {
            s.spawn(move || {
                for r in 0..50 {
                    en_region(2 + (k + r) % 7, || {
                        for m in 1..6 {
                            assert_eq!(suma_hasta(m, 500), 500 * 499 / 2);
                        }
                    });
                }
            });
        }
    });
}

/// Nadie sigue dentro de `f` al volver, ni siquiera un miembro que llega tarde al equipo.
#[test]
fn nadie_dentro_al_volver() {
    en_region(8, || {
        for _ in 0..if cfg!(miri) { 4 } else { 2000 } {
            let dentro = AtomicUsize::new(0);
            en_paralelo(8, &|| {
                dentro.fetch_add(1, SeqCst);
                std::hint::spin_loop();
                dentro.fetch_sub(1, SeqCst);
            });
            assert_eq!(dentro.load(SeqCst), 0);
        }
    });
}

/// Con un equipo estable, varios hilos distintos reparten las tareas (la región no deja a quien llama solo).
#[test]
fn participan_varios_hilos() {
    let vistos = Mutex::new(HashSet::new());
    let t = Instant::now();
    en_region(3, || {
        while vistos.lock().unwrap().len() < 2 && t.elapsed() < Duration::from_secs(5) {
            en_paralelo(3, &|| {
                vistos.lock().unwrap().insert(std::thread::current().id());
                std::thread::sleep(Duration::from_micros(200));
            });
        }
    });
    assert!(vistos.lock().unwrap().len() >= 2);
}
