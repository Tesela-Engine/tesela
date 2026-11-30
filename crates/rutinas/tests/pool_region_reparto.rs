//! Reparto de la reserva entre regiones y latencia del cierre (revisión). Binario aparte y en serie
//! (`TURNO`): cualquier otra prueba que publique en la global disolvería el equipo y taparía lo que estas miran, y es lo que
//! dejaba vivos a los mutantes M08, M14, M15, M16 y M20 cuando vivían junto a las carreras.
use rutinas::pool::{en_paralelo, en_region, equipo_en_este_hilo, foto};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::time::{Duration, Instant};

static TURNO: Mutex<()> = Mutex::new(());

/// Lo que dependa del hueco tarda al menos el giro completo, ~1 ms (`VUELTAS_EQUIPO`), con cualquier carga.
const SIN_ESPERAR_EL_HUECO: Duration = Duration::from_micros(400);

fn esperar(que: &str, c: impl Fn() -> bool) {
    let t = Instant::now();
    while !c() {
        assert!(t.elapsed() < Duration::from_secs(30), "no llegó: {que}");
        std::thread::yield_now();
    }
}

/// Primer cuartil de muchas rondas. La carga solo sube los tiempos, pero el mínimo no sirve: con la máquina ocupada un hipo del
/// dueño disuelve el equipo antes de tiempo y esa ronda sale barata sin haber medido nada, y dejaba vivos a M08, M16 y M20.
fn cuartil(mut v: Vec<Duration>) -> Duration {
    v.sort();
    let (c, m) = (v[v.len() / 4], v[v.len() / 2]);
    println!(
        "mín {:?}, cuartil {c:?}, mediana {m:?}, máx {:?}",
        v[0],
        v[v.len() - 1]
    );
    c
}

/// Con más hilos girando que núcleos el cuartil ya no dice nada: compiten por el procesador.
fn hay_nucleos(ayudantes: usize) -> bool {
    std::thread::available_parallelism().is_ok_and(|c| ayudantes + 3 <= c.get())
}

/// Dos regiones abiertas con todos los ayudantes ocupados: al soltarlos, entran a la de la ranura más baja. Las llamadas de la
/// segunda van a su equipo y no a la global, así que si los miembros solo vieran lo publicado DESPUÉS de entrar nada los
/// avisaría: la segunda correría sola mientras la primera tuviera trabajo, sin hueco que la disuelva. Devuelve lo que tardó en
/// llegar la ayuda desde que se soltaron, o `None` si en 4 s no llegó.
fn ronda_de_reparto(ayudantes: usize) -> Option<Duration> {
    let (soltar, fin) = (AtomicBool::new(false), AtomicBool::new(false));
    let (dentro, abiertas) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let hubo_ayuda = AtomicBool::new(false);
    let demora = Mutex::new(None);
    std::thread::scope(|s| {
        s.spawn(|| {
            en_paralelo(1 + ayudantes, &|| {
                dentro.fetch_add(1, SeqCst);
                while !soltar.load(Relaxed) {
                    std::thread::yield_now();
                }
            })
        });
        esperar("ayudantes ocupados", || {
            dentro.load(SeqCst) == 1 + ayudantes
        });
        s.spawn(|| {
            en_region(64, || {
                abiertas.fetch_add(1, SeqCst);
                let sig = AtomicUsize::new(0);
                while !fin.load(Relaxed) {
                    sig.store(0, Relaxed);
                    en_paralelo(64, &|| while sig.fetch_add(1, Relaxed) < 256 {});
                }
            })
        });
        esperar("primera región abierta", || abiertas.load(SeqCst) == 1);
        s.spawn(|| {
            en_region(64, || {
                abiertas.fetch_add(1, SeqCst);
                while !soltar.load(Relaxed) {
                    std::thread::yield_now();
                }
                let dueno = std::thread::current().id();
                let t = Instant::now();
                while !hubo_ayuda.load(Relaxed) && t.elapsed() < Duration::from_secs(4) {
                    en_paralelo(2, &|| {
                        if std::thread::current().id() != dueno {
                            hubo_ayuda.store(true, Relaxed);
                        }
                        std::hint::spin_loop();
                    });
                }
                if hubo_ayuda.load(Relaxed) {
                    *demora.lock().unwrap() = Some(t.elapsed());
                }
                fin.store(true, Relaxed);
            })
        });
        esperar("segunda región abierta", || abiertas.load(SeqCst) == 2);
        soltar.store(true, Relaxed);
    });
    demora.into_inner().unwrap()
}

/// Corre en un proceso hijo con 2 ayudantes. Con los de la máquina (`logicos - 1`) todos giran a la vez, el hueco salta por hipos
/// y la prueba no discrimina: M08 sobrevivía. Con 2 sí: ~5 µs con el código bueno, milisegundos con M08 o M20.
#[test]
#[cfg_attr(miri, ignore)]
fn la_segunda_region_recupera_ayudantes_sin_esperar_el_hueco() {
    let estado = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "reparto_con_una_reserva_chica",
            "--ignored",
            "--test-threads=1",
            "--nocapture",
        ])
        .env("TESELA_POOL_AYUDANTES", "2")
        .status()
        .unwrap();
    assert!(estado.success(), "el hijo terminó con {estado}");
}

#[test]
#[ignore = "la lanza la_segunda_region_recupera_ayudantes_sin_esperar_el_hueco, con 2 ayudantes"]
fn reparto_con_una_reserva_chica() {
    let ayudantes = foto().ayudantes;
    assert_eq!(ayudantes, 2);
    let mut demoras = Vec::new();
    for _ in 0..40 {
        let d = ronda_de_reparto(ayudantes);
        demoras.push(d.expect(
            "la segunda región corrió sola 4 s con los ayudantes retenidos por la primera",
        ));
    }
    let c = cuartil(demoras);
    if hay_nucleos(ayudantes) {
        assert!(
            c < SIN_ESPERAR_EL_HUECO,
            "la ayuda tardó {c:?}: esperó el hueco"
        );
    }
}

/// Costo, no seguridad: cerrar no debe esperar el giro de los miembros. `disolver` los avisa por `fin` (el apagado no mueve el
/// anuncio del equipo, así que sin `fin` no se enterarían) y debe ir antes de cerrar. Solo cuentan los cierres con un miembro
/// dentro, y sin otro dueño, que los soltaría por la global.
#[test]
#[cfg_attr(miri, ignore)]
fn cerrar_no_espera_el_giro_del_equipo() {
    let _turno = TURNO.lock().unwrap_or_else(|e| e.into_inner());
    let mut cierres = Vec::new();
    for _ in 0..300 {
        let mut fin_del_cuerpo = None;
        en_region(3, || {
            let dueno = std::thread::current().id();
            let visto = AtomicBool::new(false);
            for _ in 0..2000 {
                en_paralelo(3, &|| {
                    if std::thread::current().id() != dueno {
                        visto.store(true, Relaxed);
                    }
                });
                if visto.load(Relaxed) {
                    fin_del_cuerpo = Some(Instant::now());
                    break;
                }
            }
        });
        cierres.extend(fin_del_cuerpo.map(|t| t.elapsed()));
    }
    if foto().ayudantes > 0 {
        assert!(
            cierres.len() >= 100,
            "solo {} de 300 regiones tuvieron un miembro",
            cierres.len()
        );
        let c = cuartil(cierres);
        if hay_nucleos(2) {
            assert!(
                c < SIN_ESPERAR_EL_HUECO,
                "cerrar tardó {c:?}: esperó el giro del equipo"
            );
        }
    }
}

/// Más regiones abiertas que ranuras: las de sobra corren sin equipo, sin puntero y sin esperar a nadie.
#[test]
#[cfg_attr(miri, ignore)]
fn mas_regiones_que_ranuras() {
    let _turno = TURNO.lock().unwrap_or_else(|e| e.into_inner());
    let soltar = AtomicBool::new(false);
    let dentro = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..70 {
            s.spawn(|| {
                en_region(2, || {
                    dentro.fetch_add(1, SeqCst);
                    while !soltar.load(Relaxed) {
                        std::thread::sleep(Duration::from_micros(200));
                    }
                    let sig = AtomicUsize::new(0);
                    en_paralelo(2, &|| while sig.fetch_add(1, Relaxed) < 8 {});
                });
                assert!(!equipo_en_este_hilo());
            });
        }
        let t = Instant::now();
        while dentro.load(SeqCst) < 70 {
            assert!(
                t.elapsed() < Duration::from_secs(30),
                "una región esperó a tener ranura: {} dentro",
                dentro.load(SeqCst)
            );
            std::thread::yield_now();
        }
        soltar.store(true, Relaxed);
    });
}
