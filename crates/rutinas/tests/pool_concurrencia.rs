//! Concurrencia de `pool::en_paralelo`: pánicos inyectados, retornos tempranos, llamadas anidadas y varios dueños a
//! la vez. La invariante de seguridad es que `en_paralelo` no vuelve (ni normalmente ni por pánico) mientras algún
//! participante siga dentro de `f`: cada ronda guarda sus contadores en la pila de una función que termina al volver,
//! así que un ayudante tardío tocaría memoria muerta (Miri lo reporta; en nativo lo delata `dentro != 0`). Además, a un
//! trabajo nunca entran más de `n` participantes (si un ayudante corriera el `f` de otro trabajo sin inscribirse, sobraría).
//! Con Miri: `cargo +nightly miri test -p rutinas --test pool_concurrencia` con `-Zmiri-many-seeds` y varios núcleos.
use rutinas::pool::en_paralelo;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};

/// Celdas de la pila de una ronda que los participantes escriben sin atómicos (una por tarea).
struct Celdas([UnsafeCell<usize>; 64]);
// SAFETY: cada celda la escribe un solo participante (la tarea `i` se toma una vez) y se lee al volver de `en_paralelo`.
unsafe impl Sync for Celdas {}

impl Celdas {
    /// SAFETY: nadie más escribe ni lee la celda `i` a la vez.
    unsafe fn poner(&self, i: usize) {
        unsafe { *self.0[i].get() = i + 1 };
    }
}

/// Rondas por prueba; `TESELA_POOL_RONDAS=k` las multiplica por k (corridas de estrés).
fn rondas(nativo: usize) -> usize {
    if cfg!(miri) {
        return 3;
    }
    nativo * entorno::var("POOL_RONDAS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).max(1)
}

fn es_ayudante() -> bool {
    std::thread::current().name() == Some("motor-reserva")
}

/// Pánicos de prueba sin ensuciar la salida.
fn silenciar() {
    static UNA: std::sync::Once = std::sync::Once::new();
    UNA.call_once(|| {
        let previo = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let m = info.payload().downcast_ref::<&str>().copied().unwrap_or("");
            if !m.starts_with("inyectado") && !m.contains("hilo de la reserva") {
                previo(info);
            }
        }));
    });
}

/// Espera corta que deja ventana a las carreras (sin `sleep`: con Miri cuenta pasos, no tiempo).
fn demora(k: usize) {
    for _ in 0..k {
        std::hint::spin_loop();
    }
    std::thread::yield_now();
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Modo {
    Normal,
    /// Quien llama vuelve de `f` en seguida, sin trabajar: solo trabajan los ayudantes.
    DuenoSeVa,
    /// Quien llama entra en pánico al empezar.
    PanicoDueno,
    /// Un ayudante entra en pánico a mitad.
    PanicoAyudante,
    /// Todos los participantes entran en pánico.
    PanicoTodos,
}

/// Una ronda con su estado en esta pila. Devuelve (participantes, suma, hubo_ayudante) o el pánico.
fn ronda(n: usize, modo: Modo, tareas: usize) -> std::thread::Result<(usize, usize, bool)> {
    let sig = AtomicUsize::new(0);
    let suma = AtomicUsize::new(0);
    let dentro = AtomicUsize::new(0);
    let participantes = AtomicUsize::new(0);
    let ayudo = AtomicBool::new(false);
    let celdas = Celdas(std::array::from_fn(|_| UnsafeCell::new(0)));
    let r = catch_unwind(AssertUnwindSafe(|| {
        en_paralelo(n, &|| {
            dentro.fetch_add(1, AcqRel);
            participantes.fetch_add(1, AcqRel);
            let ayudante = es_ayudante();
            if ayudante {
                ayudo.store(true, Release);
            }
            struct Sal<'a>(&'a AtomicUsize);
            impl Drop for Sal<'_> {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, AcqRel);
                }
            }
            let _sal = Sal(&dentro);
            match modo {
                Modo::DuenoSeVa | Modo::PanicoDueno if !ayudante => {
                    // espera a que entre algún ayudante para salir justo con ellos dentro
                    for _ in 0..if cfg!(miri) { 50 } else { 200_000 } {
                        if participantes.load(Acquire) > 1 {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    if modo == Modo::PanicoDueno {
                        panic!("inyectado: dueño");
                    }
                    return;
                }
                Modo::PanicoTodos => panic!("inyectado: todos"),
                _ => {}
            }
            loop {
                let i = sig.fetch_add(1, Relaxed);
                if i >= tareas {
                    break;
                }
                if modo == Modo::PanicoAyudante && ayudante && i % 3 == 1 {
                    panic!("inyectado: ayudante");
                }
                demora(if cfg!(miri) { 2 } else { 200 });
                // SAFETY: cada `i < 64` lo toma un solo participante (índice atómico): escrituras no atómicas disjuntas, que
                // quien llama lee después de volver; sin la sincronización del pool, Miri lo reporta como carrera.
                unsafe { celdas.poner(i) };
                suma.fetch_add(i, Relaxed);
            }
        });
    }));
    // al volver (bien o por pánico) nadie puede seguir dentro
    assert_eq!(dentro.load(Acquire), 0, "en_paralelo volvió con participantes dentro ({modo:?}, n={n})");
    let p = participantes.load(Acquire);
    assert!(p <= n.max(1), "{p} participantes en un trabajo de n={n}: alguien corrió un trabajo ajeno");
    // SAFETY: nadie sigue dentro (comprobado arriba): lectura no atómica tras la sincronización del pool.
    let hechas: usize = celdas.0.iter().map(|c| unsafe { *c.get() }).filter(|&v| v != 0).count();
    let s = suma.load(Acquire);
    r.map(|_| {
        if s == esperado(tareas) {
            assert_eq!(hechas, tareas, "tareas hechas que no se ven al volver");
        }
        (p, s, ayudo.load(Acquire))
    })
}

fn esperado(t: usize) -> usize {
    t * t.saturating_sub(1) / 2
}

#[test]
fn normal_reparte_todo_y_no_pasa_de_n() {
    for _ in 0..rondas(300) {
        for n in [2usize, 3, 8, 64] {
            let (_, s, _) = ronda(n, Modo::Normal, 50).expect("sin pánicos");
            assert_eq!(s, esperado(50));
        }
    }
}

#[test]
fn dueno_que_vuelve_temprano_espera_a_los_ayudantes() {
    let mut con_ayuda = 0;
    for _ in 0..rondas(400) {
        let (_, s, ayudo) = ronda(4, Modo::DuenoSeVa, 40).expect("sin pánicos");
        // si ningún ayudante llegó, el trabajo queda sin hacer (contrato: `f` consume una cola); si llegó, lo terminó
        if ayudo {
            con_ayuda += 1;
            assert_eq!(s, esperado(40));
        }
    }
    eprintln!("rondas con ayuda: {con_ayuda}");
}

#[test]
fn panico_del_dueno_espera_a_los_ayudantes() {
    silenciar();
    for _ in 0..rondas(400) {
        let r = ronda(4, Modo::PanicoDueno, 40);
        assert!(r.is_err(), "el pánico de quien llama se pierde");
    }
}

#[test]
fn hay_ayudantes_dentro_cuando_el_dueno_sale() {
    // la prueba anterior solo vale si de verdad hubo ayudantes dentro al salir: se cuenta aquí
    let mut con_ayuda = 0;
    for _ in 0..rondas(200) {
        if let Ok((p, _, true)) = ronda(4, Modo::DuenoSeVa, 40) {
            assert!(p >= 2);
            con_ayuda += 1;
        }
    }
    eprintln!("rondas con ayudantes dentro al salir el dueño: {con_ayuda}");
    assert!(cfg!(miri) || con_ayuda > 0);
}

#[test]
fn panico_de_ayudante_se_propaga_y_la_reserva_sigue() {
    silenciar();
    let mut propagados = 0;
    for _ in 0..rondas(400) {
        match ronda(4, Modo::PanicoAyudante, 40) {
            Err(_) => propagados += 1,
            Ok((_, s, ayudo)) => {
                // sin pánico solo si ningún ayudante tomó una tarea con i % 3 == 1
                if ayudo {
                    assert!(s <= esperado(40));
                }
            }
        }
        for _ in 0..rondas(3) {
            ronda(4, Modo::PanicoTodos, 8).expect_err("todos en pánico");
        }
    }
    // la reserva sigue viva: tarde o temprano un ayudante vuelve a entrar
    let mut vivo = false;
    for _ in 0..rondas(2000) {
        let (_, s, ayudo) = ronda(4, Modo::Normal, 64).expect("sin pánicos");
        assert_eq!(s, esperado(64));
        if ayudo {
            vivo = true;
            break;
        }
    }
    eprintln!("pánicos de ayudante propagados: {propagados}");
    assert!(cfg!(miri) || vivo, "ningún ayudante volvió a entrar tras los pánicos");
}

/// Anidado: cada tarea del trabajo de afuera abre otro `en_paralelo`, a veces con pánicos adentro.
fn anidada(n: usize, panico: bool) -> std::thread::Result<usize> {
    let sig = AtomicUsize::new(0);
    let total = AtomicUsize::new(0);
    let dentro = AtomicUsize::new(0);
    let r = catch_unwind(AssertUnwindSafe(|| {
        en_paralelo(n, &|| {
            dentro.fetch_add(1, AcqRel);
            struct Sal<'a>(&'a AtomicUsize);
            impl Drop for Sal<'_> {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, AcqRel);
                }
            }
            let _sal = Sal(&dentro);
            loop {
                let i = sig.fetch_add(1, Relaxed);
                if i >= 6 {
                    break;
                }
                let modo = if panico && i == 4 { Modo::PanicoTodos } else { Modo::Normal };
                if let Ok((_, s, _)) = ronda(3, modo, 10) {
                    total.fetch_add(s, Relaxed);
                } else {
                    panic!("inyectado: anidado");
                }
            }
        });
    }));
    assert_eq!(dentro.load(Acquire), 0, "el trabajo de afuera volvió con participantes dentro");
    r.map(|_| total.load(Acquire))
}

#[test]
fn anidado_con_y_sin_panicos() {
    silenciar();
    for k in 0..rondas(200) {
        let panico = k % 2 == 1;
        let r = anidada(4, panico);
        if panico {
            assert!(r.is_err());
        } else {
            assert_eq!(r.expect("sin pánicos"), 6 * esperado(10));
        }
    }
}

#[test]
fn varios_duenos_a_la_vez_con_panicos() {
    silenciar();
    let hilos = if cfg!(miri) { 3 } else { 8 };
    std::thread::scope(|sc| {
        for h in 0..hilos {
            sc.spawn(move || {
                for k in 0..rondas(300) {
                    let modo = match (h + k) % 5 {
                        0 => Modo::PanicoAyudante,
                        1 => Modo::DuenoSeVa,
                        2 => Modo::PanicoDueno,
                        3 => Modo::PanicoTodos,
                        _ => Modo::Normal,
                    };
                    let n = 2 + (h + k) % 7;
                    match (modo, ronda(n, modo, 30)) {
                        (Modo::Normal, r) => assert_eq!(r.expect("sin pánicos").1, esperado(30)),
                        (Modo::PanicoDueno | Modo::PanicoTodos, r) => assert!(r.is_err()),
                        _ => {}
                    }
                    if k % 7 == 0 {
                        let _ = anidada(3, k % 2 == 0);
                    }
                }
            });
        }
    });
}

/// Quien espera a sus ayudantes no corre trabajos ajenos mientras tanto. Lo exige el búfer por hilo de la conversión a
/// bf16 (`bf16::convierte_entrada_par` devuelve un puntero al búfer del hilo que llama y los ayudantes lo leen): si el
/// dueño corriera otra capa mientras espera, podría redimensionar ese búfer bajo los pies de sus ayudantes.
#[test]
fn quien_espera_no_corre_trabajos_ajenos() {
    let mut con_ayudante = 0usize;
    for _ in 0..rondas(100) {
        // este hilo es dueño de un trabajo (2) y espera a su ayudante; otro hilo publica un trabajo (8) mientras tanto
        let principal = std::thread::current().id();
        let liberar = AtomicBool::new(false);
        let dentro_b = AtomicBool::new(false);
        let robado = AtomicBool::new(false);
        std::thread::scope(|sc| {
            sc.spawn(|| {
                let t = std::time::Instant::now();
                while !dentro_b.load(Acquire) && t.elapsed() < std::time::Duration::from_secs(2) {
                    std::thread::yield_now();
                }
                en_paralelo(8, &|| {
                    if std::thread::current().id() == principal {
                        robado.store(true, Release);
                    }
                    while !liberar.load(Acquire) && es_ayudante() {
                        std::thread::yield_now();
                    }
                });
            });
            en_paralelo(2, &|| {
                if es_ayudante() {
                    dentro_b.store(true, Release);
                    let t = std::time::Instant::now();
                    while t.elapsed() < std::time::Duration::from_millis(if cfg!(miri) { 1 } else { 5 }) {
                        std::thread::yield_now();
                    }
                } else {
                    // el dueño no cierra A hasta que entre su ayudante (con plazo). Si cerrara antes, nadie entra a A, el
                    // otro hilo agota sus 2 s y la ronda no prueba nada: con los ayudantes dormidos (giro 0) pasaba casi
                    // siempre y la prueba tardaba 2 s por ronda
                    let t = std::time::Instant::now();
                    while !dentro_b.load(Acquire) && t.elapsed() < std::time::Duration::from_secs(2) {
                        std::thread::yield_now();
                    }
                }
            });
            liberar.store(true, Release);
        });
        con_ayudante += dentro_b.load(Acquire) as usize;
        assert!(!robado.load(Acquire), "el dueño corrió un trabajo ajeno mientras esperaba a sus ayudantes");
    }
    // sin ayudante en A, la ronda no puso a nadie a esperar: la prueba no habría probado nada
    assert!(con_ayudante > 0, "en ninguna de las {} rondas entró un ayudante a A", rondas(100));
}
