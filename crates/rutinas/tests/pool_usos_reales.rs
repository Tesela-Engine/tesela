//! usos reales del pool sin cerrojo que `pool_estres` no cubre:
//! - la barrera de `densa.rs` (cada participante reclama tareas de conversión y espera a que TODAS terminen antes de su
//!   parte) con varios dueños a la vez, anidadas, pánicos dentro de la conversión y ayudantes que se duermen;
//! - más dueños a la vez que ranuras (64): los que no caben corren solos y, al terminar, ninguna ranura queda tomada;
//! - anidadas en cadena desde un solo hilo más hondas que las ranuras, con un pánico en el fondo que cruza todas las
//!   guardias.
//!
//! `TESELA_POOL_REPETICIONES=k` multiplica las rondas (corridas largas). Cada prueba corre en hilos propios y el hilo de la prueba
//! espera con plazo: un cuelgue es un fallo, no una prueba que no termina.
use rutinas::pool::en_paralelo;
use std::cell::UnsafeCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::time::{Duration, Instant};

const MAX: usize = 48;

struct Celdas([UnsafeCell<u32>; MAX]);
// SAFETY: la celda `i` la escribe solo quien toma la tarea `i` (índice atómico) y se lee tras una barrera o al volver.
unsafe impl Sync for Celdas {}
impl Celdas {
    fn nuevas() -> Self {
        Celdas(std::array::from_fn(|_| UnsafeCell::new(0)))
    }
    fn poner(&self, i: usize) {
        // SAFETY: ver `Sync`.
        unsafe { *self.0[i].get() = i as u32 + 1 };
    }
    fn ver(&self, i: usize) -> u32 {
        // SAFETY: ver `Sync`; quien lee pasó la barrera (Acquire) o `en_paralelo` volvió.
        unsafe { *self.0[i].get() }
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

fn factor() -> usize {
    entorno::var("POOL_REPETICIONES").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).max(1)
}

fn es_ayudante() -> bool {
    std::thread::current().name() == Some("motor-reserva")
}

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

/// Corre `f` en un hilo aparte y falla si no termina en `plazo` (en vez de colgar la suite).
fn con_plazo<R: Send + 'static>(plazo: Duration, que: &str, f: impl FnOnce() -> R + Send + 'static) -> R {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(plazo).unwrap_or_else(|_| panic!("{que}: se colgó (o murió el hilo)"))
}

static BARRERA_LLAMADAS: AtomicUsize = AtomicUsize::new(0);

/// Una llamada con la forma de `densa.rs` (conversión bf16 + barrera + trabajo principal). `Err` si entró en pánico.
fn llamada_barrera(az: &mut Azar, prof: usize) -> Result<(), ()> {
    BARRERA_LLAMADAS.fetch_add(1, Relaxed);
    let n = 2 + az.hasta(11);
    let conv = az.hasta(MAX as u64 + 1);
    let principales = az.hasta(MAX as u64 + 1);
    let panico = if conv > 0 && az.hasta(24) == 0 { Some(az.hasta(conv as u64)) } else { None };
    let anidar = prof > 0 && az.hasta(6) == 0;
    let lento = az.hasta(8) == 0;
    let semilla = az.sig();
    let (sigc, hechas, sig) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let (fase1, fase2) = (Celdas::nuevas(), Celdas::nuevas());
    let mal_visto = AtomicBool::new(false);
    let r = catch_unwind(AssertUnwindSafe(|| {
        en_paralelo(n, &|| {
            loop {
                let t = sigc.fetch_add(1, Relaxed);
                if t >= conv {
                    break;
                }
                // como `Cuenta` en densa.rs: la tarea cuenta aunque entre en pánico, así la barrera nunca espera de más
                struct Cuenta<'a>(&'a AtomicUsize);
                impl Drop for Cuenta<'_> {
                    fn drop(&mut self) {
                        self.0.fetch_add(1, Release);
                    }
                }
                let _c = Cuenta(&hechas);
                if Some(t) == panico {
                    panic!("inyectado: conversión {t}");
                }
                if lento && t == 0 {
                    // un participante tarda en su tarea: los demás esperan en la barrera (y pueden quedarse sin CPU)
                    let t0 = Instant::now();
                    while t0.elapsed() < Duration::from_micros(200) {
                        std::hint::spin_loop();
                    }
                }
                fase1.poner(t);
            }
            let mut giros = 0u32;
            while hechas.load(Acquire) < conv {
                if giros < 4096 {
                    giros += 1;
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
            loop {
                let i = sig.fetch_add(1, Relaxed);
                if i >= principales {
                    break;
                }
                // tras la barrera, todo lo convertido (menos la tarea que entró en pánico) se ve
                if (0..conv).any(|k| Some(k) != panico && fase1.ver(k) != k as u32 + 1) {
                    mal_visto.store(true, Relaxed);
                }
                if anidar && i == 0 {
                    let mut az2 = Azar(semilla | 1);
                    if llamada_barrera(&mut az2, prof - 1).is_err() {
                        panic!("inyectado: anidada");
                    }
                }
                fase2.poner(i);
            }
        });
    }));
    assert!(!mal_visto.load(Relaxed), "un participante pasó la barrera sin ver la conversión completa (n={n}, conv={conv})");
    match r {
        Ok(()) => {
            // con pánico, quien lo tuvo deja de reclamar y, si nadie más quedaba dentro, el resto no se convierte (la
            // llamada falla igual); sin pánico, todas
            assert_eq!(hechas.load(Relaxed), conv, "la barrera dejó tareas de conversión sin hacer");
            assert!(panico.is_none(), "se perdió un pánico inyectado en la conversión");
            for i in 0..principales {
                assert_eq!(fase2.ver(i), i as u32 + 1, "tarea {i} sin hacer o no visible al volver");
            }
            Ok(())
        }
        Err(_) => {
            assert!(panico.is_some() || anidar, "pánico sin inyectar");
            Err(())
        }
    }
}

/// La barrera de la conversión bf16 (`densa.rs`) encima del pool nuevo: 8 dueños a la vez, anidadas de hasta 2
/// niveles, pánicos en la conversión, participantes lentos y pausas para que los ayudantes se duerman.
#[test]
fn barrera_de_densa_con_varios_duenos() {
    silenciar();
    let total = if cfg!(miri) { 24 } else { 20_000 * factor() };
    let hilos = if cfg!(miri) { 3 } else { 8usize };
    let panicos = con_plazo(Duration::from_secs(120 + total as u64 / 1000), "barrera", move || {
        std::thread::scope(|sc| {
            let hs: Vec<_> = (0..hilos)
                .map(|h| {
                    sc.spawn(move || {
                        let mut az = Azar(0xA076_1D64_78BD_642F ^ (h as u64 + 1).wrapping_mul(0xE703_7ED1_A0B4_28DB));
                        let mut pan = 0usize;
                        while BARRERA_LLAMADAS.load(Relaxed) < total {
                            if !cfg!(miri) && az.hasta(256) == 0 {
                                std::thread::sleep(Duration::from_micros(300 + az.hasta(700) as u64));
                            }
                            pan += llamada_barrera(&mut az, 2).is_err() as usize;
                        }
                        pan
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().expect("un dueño murió")).sum::<usize>()
        })
    });
    eprintln!("barrera: {} llamadas (con anidadas), {panicos} pánicos propagados", BARRERA_LLAMADAS.load(Relaxed));
    assert!(panicos > 0);
}

/// Una llamada de `un_ayudante_entra`: `Ok(true)` si entró un ayudante; `Ok(false)` si la llamada no prueba nada (no halló
/// ranura, o todos los ayudantes estaban ocupados en trabajos de otras pruebas); `Err` con la foto si publicó, había
/// plazas sin reclamar y ayudantes dormidos durante 5 s: un aviso perdido.
fn intento_de_ayuda() -> Result<bool, String> {
    let entro = AtomicBool::new(false);
    let antes = rutinas::pool::sin_ranura_en_este_hilo();
    let fotos = std::sync::Mutex::new(None);
    en_paralelo(4, &|| {
        if es_ayudante() {
            entro.store(true, Release);
            return;
        }
        let t = Instant::now();
        while !entro.load(Acquire) && t.elapsed() < Duration::from_secs(5) {
            std::thread::yield_now();
        }
        if !entro.load(Acquire) {
            // dos fotos separadas: la foto no es atómica y un ayudante puede estar justo entre marcar su bit y ver plazas
            let a = rutinas::pool::foto();
            std::thread::sleep(Duration::from_millis(20));
            *fotos.lock().unwrap() = Some((a, rutinas::pool::foto()));
        }
    });
    if entro.load(Acquire) || cfg!(miri) {
        return Ok(true);
    }
    if rutinas::pool::sin_ranura_en_este_hilo() != antes {
        return Ok(false);
    }
    match *fotos.lock().unwrap() {
        Some((a, b)) if a.dormidos > 0 && a.con_plazas > 0 && b.dormidos > 0 && b.con_plazas > 0 && !entro.load(Acquire) => {
            Err(format!("aviso perdido: publicó, nadie entró en 5 s y había ayudantes dormidos con plazas libres ({a:?}, {b:?})"))
        }
        _ => Ok(false),
    }
}

/// Espera (con plazo) a que un ayudante entre a un trabajo nuevo: si alguna ranura quedara tomada para siempre, o los
/// avisos se perdieran, quien llama correría solo. Las otras pruebas de este binario corren a la vez y llenan las 64
/// ranuras a propósito (o tienen a todos los ayudantes ocupados): una llamada que corre sola por eso no dice nada de la
/// reserva y se repite.: sin esto, el estrés largo (`TESELA_POOL_REPETICIONES=10/20`) fallaba aquí en los
/// primeros 5 s con una reserva sana.
fn un_ayudante_entra() -> Result<(), String> {
    let t = Instant::now();
    let mut intentos = 0usize;
    loop {
        intentos += 1;
        if intento_de_ayuda()? {
            return Ok(());
        }
        if t.elapsed() > Duration::from_secs(60) {
            return Err(format!(
                "en 60 s y {intentos} llamadas ningún ayudante entró: alguna ranura quedó tomada para siempre ({:?})",
                rutinas::pool::foto()
            ));
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// 96 dueños a la vez (más que las 64 ranuras): todos dentro de `f` al mismo tiempo, así que al menos 32 corren solos.
/// Todos terminan con su trabajo completo y, después, la reserva sigue ayudando (ninguna ranura quedó tomada).
#[test]
#[cfg_attr(miri, ignore = "96 hilos: demasiado para Miri")]
fn mas_duenos_que_ranuras() {
    let rondas = 3 * factor();
    con_plazo(Duration::from_secs(60 * rondas as u64), "ranuras llenas", move || {
        for _ in 0..rondas {
            let duenos = 96usize;
            let juntos = std::sync::Barrier::new(duenos);
            let dentro = AtomicUsize::new(0);
            let todos_dentro = std::thread::scope(|sc| {
                let hs: Vec<_> = (0..duenos)
                    .map(|_| {
                        let (juntos, dentro) = (&juntos, &dentro);
                        sc.spawn(move || {
                            juntos.wait();
                            let sig = AtomicUsize::new(0);
                            let celdas = Celdas::nuevas();
                            let vio = AtomicBool::new(false);
                            let antes = rutinas::pool::sin_ranura_en_este_hilo();
                            en_paralelo(8, &|| {
                                if !es_ayudante() {
                                    // el dueño no suelta su ranura hasta que todos los dueños estén dentro (o 5 s)
                                    dentro.fetch_add(1, AcqRel);
                                    let t = Instant::now();
                                    while dentro.load(Acquire) < duenos && t.elapsed() < Duration::from_secs(5) {
                                        std::thread::yield_now();
                                    }
                                    vio.store(dentro.load(Acquire) >= duenos, Relaxed);
                                }
                                loop {
                                    let i = sig.fetch_add(1, Relaxed);
                                    if i >= MAX {
                                        break;
                                    }
                                    celdas.poner(i);
                                }
                            });
                            for i in 0..MAX {
                                assert_eq!(celdas.ver(i), i as u32 + 1, "tarea {i} sin hacer");
                            }
                            (vio.load(Relaxed), rutinas::pool::sin_ranura_en_este_hilo() - antes)
                        })
                    })
                    .collect();
                let r: Vec<_> = hs.into_iter().map(|h| h.join().expect("un dueño murió")).collect();
                (r.iter().all(|v| v.0), r.iter().map(|v| v.1).sum::<u64>())
            });
            let (todos_dentro, solos) = todos_dentro;
            assert!(todos_dentro, "los 96 dueños no llegaron a estar dentro a la vez (la prueba no llenó las ranuras)");
            // con los 96 dentro a la vez, al menos 96 - 64 no hallaron ranura (el contador por hilo lo ve)
            assert!(rutinas::pool::foto().ayudantes == 0 || solos >= (duenos - 64) as u64, "solo {solos} de {duenos} dueños corrieron sin ranura con 64 ranuras");
            if let Err(e) = un_ayudante_entra() {
                panic!("tras llenar las ranuras: {e}");
            }
        }
    });
}

/// Anidadas en cadena desde un solo hilo, 80 niveles (más que las 64 ranuras): cada nivel es dueño de una ranura y el
/// dueño baja al siguiente dentro de su `f`; desde el 65 corren solos. Con y sin pánico en el fondo: el pánico cruza las
/// 80 guardias, cada una espera a sus ayudantes, y al final la reserva sigue ayudando.
#[test]
fn anidadas_mas_hondas_que_las_ranuras() {
    silenciar();
    fn nivel(k: usize, panico: bool, hechas: &AtomicUsize) {
        let bajo = AtomicBool::new(false);
        let sig = AtomicUsize::new(0);
        en_paralelo(3, &|| {
            if k > 0 && !es_ayudante() && !bajo.swap(true, Relaxed) {
                nivel(k - 1, panico, hechas);
            } else if k == 0 && panico && !es_ayudante() {
                panic!("inyectado: fondo");
            }
            while sig.fetch_add(1, Relaxed) < 8 {
                hechas.fetch_add(1, Relaxed);
            }
        });
    }
    let rondas = if cfg!(miri) { 2 } else { 20 * factor() };
    con_plazo(Duration::from_secs(60 + 2 * rondas as u64), "anidadas hondas", move || {
        // hilo con pila holgada: 80 niveles de `en_paralelo` con sus marcos
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(move || {
                for r in 0..rondas {
                    let panico = r % 2 == 1;
                    let hechas = AtomicUsize::new(0);
                    let res = catch_unwind(AssertUnwindSafe(|| nivel(80, panico, &hechas)));
                    assert_eq!(res.is_err(), panico, "ronda {r}: el pánico del fondo no llegó arriba (o apareció uno)");
                    if !panico {
                        assert_eq!(hechas.load(Relaxed), 81 * 8, "ronda {r}: faltan tareas");
                    }
                    if let Err(e) = un_ayudante_entra() {
                        panic!("ronda {r}, tras 80 anidadas: {e}");
                    }
                }
            })
            .unwrap()
            .join()
            .expect("el hilo de las anidadas murió");
    });
}
