//! Modelo de `loom` del protocolo de la reserva de `rutinas::pool`. Incluye el MISMO archivo
//! `src/pool/protocolo.rs` que compila el motor, con las primitivas de loom en vez de las de `std`.
//!
//! `cargo test --release` en esta carpeta; `LOOM_MAX_PREEMPTIONS` acota la exploración (por omisión 3 aquí). Los pánicos
//! no se modelan (el protocolo no desenrolla: `pool.rs` los atrapa en el ayudante y la guardia del dueño llama al mismo
//! `cerrar_y_esperar`); se prueban en nativo (`tests/pool_concurrencia.rs`, `tests/pool_estres.rs`).
mod sync {
    pub use loom::hint::spin_loop;
    pub use loom::sync::Mutex;
    pub use loom::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering, fence};
    pub use loom::thread::{Thread, current, park, yield_now};
}

#[path = "../../src/pool/protocolo.rs"]
#[allow(dead_code)]
pub mod protocolo;

#[cfg(test)]
mod pruebas {
    use super::protocolo::{Reclamo, Reserva};
    use loom::cell::UnsafeCell;
    use loom::sync::{Arc, Condvar, Mutex};
    use loom::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};

    const MAX_TAREAS: usize = 3;

    /// Un trabajo. `vivo` hace de la pila de quien llama: la escribe (sin atómicos) al volver, así que un ayudante que lo
    /// toque después, o sin orden con esa escritura, lo delata (aserción o carrera de loom). Las celdas las escribe cada
    /// participante sin atómicos (una por tarea) y quien llama las lee al volver: sin el Release/Acquire del protocolo,
    /// loom reporta la carrera.
    struct Trab {
        vivo: UnsafeCell<bool>,
        sig: AtomicUsize,
        tareas: usize,
        celdas: [UnsafeCell<usize>; MAX_TAREAS],
        participantes: AtomicUsize,
        /// Si es > 0, quien llama no trabaja: espera a que entren tantos ayudantes (prueba de que el aviso llega), y cada
        /// ayudante que entra espera a los demás antes de salir, así que hacen falta tantos ayudantes DISTINTOS (uno solo no
        /// puede salir y volver a entrar a la plaza libre: el aviso tiene que propagarse). Las esperas son con `Condvar` y
        /// no girando: si el aviso se pierde, todos quedan bloqueados y loom lo reporta como bloqueo mutuo.
        esperar_a: usize,
        llegados: Mutex<usize>,
        cv: Condvar,
        /// trabajo anidado. El primer participante que entra lo publica como dueño (un ayudante que llama
        /// `en_paralelo` dentro de `f`) y espera a sus ayudantes antes de seguir con su parte.
        interno: Option<Box<Trab>>,
        interno_tomado: AtomicUsize,
        /// Región: dirección del `EquipoM` si este trabajo es el `bucle` de un equipo; 0 si es un trabajo normal.
        region: usize,
    }

    impl Trab {
        fn nuevo(tareas: usize, esperar_a: usize) -> Box<Trab> {
            Box::new(Trab {
                vivo: UnsafeCell::new(true),
                sig: AtomicUsize::new(0),
                tareas,
                celdas: std::array::from_fn(|_| UnsafeCell::new(0)),
                participantes: AtomicUsize::new(0),
                esperar_a,
                llegados: Mutex::new(0),
                cv: Condvar::new(),
                interno: None,
                interno_tomado: AtomicUsize::new(0),
                region: 0,
            })
        }

        fn con_interno(mut self: Box<Self>, interno: Box<Trab>) -> Box<Trab> {
            self.interno = Some(interno);
            self
        }
    }

    fn ayudar(r: &Reserva<Trab>, t: &Trab) {
        t.vivo.with(|v| assert!(unsafe { *v }, "un ayudante tocó un trabajo cuyo dueño ya volvió"));
        t.participantes.fetch_add(1, Release);
        if t.esperar_a > 0 {
            let mut n = t.llegados.lock().unwrap();
            *n += 1;
            t.cv.notify_all();
            while *n < t.esperar_a {
                n = t.cv.wait(n).unwrap();
            }
        }
        // tras avisar su llegada: el dueño de afuera puede estar ya cerrando y esperándolo mientras este publica adentro
        if let Some(b) = &t.interno
            && t.interno_tomado.fetch_add(1, Relaxed) == 0
        {
            dueno(r, b, 1);
        }
        loop {
            let i = t.sig.fetch_add(1, Relaxed);
            if i >= t.tareas {
                break;
            }
            t.celdas[i].with_mut(|c| unsafe { *c = i + 1 });
        }
    }

    fn correr(r: &Reserva<Trab>, rec: &Reclamo<Trab>) {
        assert!(!rec.trabajo.is_null(), "reclamo con puntero nulo");
        // el modelo nunca suelta la memoria de un `Trab` (vive hasta el final de la ejecución): un puntero viejo no es UB
        // en el proceso de prueba, solo una violación lógica que `vivo` delata
        let t = unsafe { &*rec.trabajo };
        if t.region != 0 {
            t.vivo.with(|v| assert!(unsafe { *v }, "un miembro entró a una región cuyo dueño ya volvió"));
            bucle(r, unsafe { &*(t.region as *const EquipoM) });
            t.vivo.with(|v| assert!(unsafe { *v }, "un miembro salió de una región cuyo dueño ya volvió"));
        } else {
            ayudar(r, t);
        }
    }

    /// Una llamada completa de quien llama, como `en_paralelo`. Devuelve los participantes (contándose).
    fn dueno(r: &Reserva<Trab>, t: &Trab, plazas: usize) -> usize {
        match r.publicar(t, plazas) {
            Some(s) => {
                if t.esperar_a > 0 {
                    // sin plazo: si el aviso se perdiera, nadie podría avanzar y loom reporta el bloqueo
                    let mut n = t.llegados.lock().unwrap();
                    while *n < t.esperar_a {
                        n = t.cv.wait(n).unwrap();
                    }
                } else {
                    ayudar(r, t);
                }
                r.cerrar_y_esperar(s);
            }
            None => ayudar(r, t),
        }
        // "vuelve": la pila se reutiliza
        t.vivo.with_mut(|v| unsafe { *v = false });
        for i in 0..t.tareas {
            t.celdas[i].with(|c| assert_eq!(unsafe { *c }, i + 1, "tarea {i} sin hacer o no visible al volver"));
        }
        // `participantes` cuenta a quien llama solo si trabajó (esperar_a == 0)
        let p = t.participantes.load(Relaxed);
        assert!(p <= plazas + 1, "{p} participantes con {plazas} plazas");
        p
    }

    fn girar_una_vez(a: &AtomicU64, visto: u64) -> bool {
        a.load(Acquire) != visto
    }

    /// Explora con `cota` desalojos como máximo (o `LOOM_MAX_PREEMPTIONS`): la cota de cada prueba es la mayor que corre en
    /// unos minutos.
    fn modelo(cota: usize, f: impl Fn() + Sync + Send + 'static) {
        let mut b = loom::model::Builder::new();
        if b.preemption_bound.is_none() {
            b.preemption_bound = Some(cota);
        }
        b.check(f);
    }

    fn arrancar(r: &Arc<Reserva<Trab>>, ayudantes: usize) -> Vec<loom::thread::JoinHandle<()>> {
        (0..ayudantes)
            .map(|i| {
                let r = r.clone();
                loom::thread::spawn(move || r.obrero(i, girar_una_vez, |rec| correr(&r, rec)))
            })
            .collect()
    }

    fn parar(r: &Reserva<Trab>, hs: Vec<loom::thread::JoinHandle<()>>) {
        r.apagar();
        for h in hs {
            h.join().unwrap();
        }
    }

    /// Una llamada con dos ayudantes: nadie toca el trabajo tras volver, todo lo hecho se ve y no entran más que las plazas.
    #[test]
    fn una_llamada_dos_ayudantes() {
        modelo(2, || {
            let r = Arc::new(Reserva::<Trab>::nueva(1, 2));
            let hs = arrancar(&r, 2);
            let a = Trab::nuevo(2, 0);
            dueno(&r, &a, 2);
            parar(&r, hs);
        });
    }

    /// Dos llamadas seguidas en la misma ranura (reciclaje): un ayudante que llega tarde a la primera no puede entrar a ella
    /// ni usar su puntero en la segunda.
    #[test]
    fn reciclaje_de_ranura() {
        modelo(3, || {
            let r = Arc::new(Reserva::<Trab>::nueva(1, 1));
            let hs = arrancar(&r, 1);
            let (a, b) = (Trab::nuevo(1, 0), Trab::nuevo(1, 0));
            dueno(&r, &a, 1);
            dueno(&r, &b, 1);
            parar(&r, hs);
        });
    }

    /// Un ayudante que se durmió (girar mira una sola vez) despierta para un trabajo que lo necesita (I4).
    #[test]
    fn el_aviso_no_se_pierde() {
        modelo(3, || {
            let r = Arc::new(Reserva::<Trab>::nueva(1, 1));
            let hs = arrancar(&r, 1);
            let a = Trab::nuevo(1, 1);
            dueno(&r, &a, 1);
            parar(&r, hs);
        });
    }

    /// Dos dormidos y un trabajo que necesita a los dos: quien publica despierta a uno y ese propaga el aviso.
    #[test]
    fn el_aviso_se_propaga() {
        modelo(2, || {
            let r = Arc::new(Reserva::<Trab>::nueva(1, 2));
            let hs = arrancar(&r, 2);
            let a = Trab::nuevo(1, 2);
            dueno(&r, &a, 2);
            parar(&r, hs);
        });
    }

    /// Dos dueños a la vez con una sola ranura (uno corre solo) y un ayudante; y con dos ranuras.
    #[test]
    fn dos_duenos_a_la_vez() {
        for ranuras in [1usize, 2] {
            modelo(1, move || {
                let r = Arc::new(Reserva::<Trab>::nueva(ranuras, 1));
                let hs = arrancar(&r, 1);
                let r2 = r.clone();
                let otro = loom::thread::spawn(move || {
                    let b = Trab::nuevo(1, 0);
                    dueno(&r2, &b, 1);
                    b
                });
                let a = Trab::nuevo(1, 0);
                dueno(&r, &a, 1);
                let _b = otro.join().unwrap();
                parar(&r, hs);
            });
        }
    }

    /// un dueño que cierra en seguida, sin trabajar (como quien llama cuando su `f` entra en pánico al empezar o
    /// termina antes de que llegue nadie). El ayudante que despertó por ese aviso llega tarde: no puede tocar el trabajo
    /// viejo y sí tiene que entrar al nuevo de la misma ranura.
    fn dueno_que_cierra_en_seguida(r: &Reserva<Trab>, t: &Trab, plazas: usize) {
        if let Some(s) = r.publicar(t, plazas) {
            r.cerrar_y_esperar(s);
        }
        t.vivo.with_mut(|v| unsafe { *v = false });
    }

    #[test]
    fn rezagado_entra_al_trabajo_nuevo() {
        modelo(3, || {
            let r = Arc::new(Reserva::<Trab>::nueva(1, 1));
            let hs = arrancar(&r, 1);
            let (a, b) = (Trab::nuevo(0, 0), Trab::nuevo(1, 1));
            dueno_que_cierra_en_seguida(&r, &a, 1);
            dueno(&r, &b, 1);
            parar(&r, hs);
        });
    }

    /// dos dueños a la vez, cada uno con una plaza que solo un ayudante puede llenar (`esperar_a = 1`: el dueño no
    /// trabaja), y UN solo ayudante que puede estar dormido: los dos avisos compiten por su bit en `dormidos` y tiene que
    /// servir a los dos en serie; un aviso perdido deja a un dueño esperando para siempre. (Con dos ayudantes y cota 1 no
    /// terminó en 29 min.)
    #[test]
    fn dos_duenos_con_dormidos() {
        modelo(1, || {
            let r = Arc::new(Reserva::<Trab>::nueva(2, 1));
            let hs = arrancar(&r, 1);
            let r2 = r.clone();
            let otro = loom::thread::spawn(move || {
                let b = Trab::nuevo(1, 1);
                dueno(&r2, &b, 1);
                b
            });
            let a = Trab::nuevo(1, 1);
            dueno(&r, &a, 1);
            let _b = otro.join().unwrap();
            parar(&r, hs);
        });
    }

    /// anidada. El ayudante que entra al trabajo de afuera publica uno adentro (es su dueño) que necesita al OTRO
    /// ayudante: el aviso del dueño anidado tiene que despertarlo, y el de afuera espera a que el anidado cierre.
    #[test]
    fn anidado_en_un_ayudante() {
        modelo(1, || {
            let r = Arc::new(Reserva::<Trab>::nueva(2, 2));
            let hs = arrancar(&r, 2);
            let a = Trab::nuevo(1, 1).con_interno(Trab::nuevo(1, 1));
            dueno(&r, &a, 1);
            parar(&r, hs);
        });
    }

    /// Región paralela: el `Equipo` de `pool.rs`, con `vivo` haciendo de la pila de `en_region`. A
    /// diferencia del resto del modelo, aquí `apagar` corre EN CARRERA con `publicar`, `reclamar`, `salir` y el arranque de
    /// `obrero`, y el trabajo de afuera sigue abierto mientras el equipo corre otros: `apagar` al final de una prueba, con
    /// todo ya cerrado, no cubre eso.
    struct EquipoM {
        p: Reserva<Trab>,
        miembros: AtomicUsize,
        fin: AtomicBool,
        vivo: UnsafeCell<bool>,
        /// Miradas al anuncio antes de disolver: pocas, para que la disolución choque con la publicación del dueño.
        vueltas: usize,
        /// Lo que valdría el anuncio global sin otro dueño.
        global: u64,
        /// Si es `false` el hueco no disuelve: solo queda la disolución por el anuncio global.
        con_hueco: bool,
    }

    impl EquipoM {
        fn nuevo(ayudas: usize, vueltas: usize, con_hueco: bool, global: u64) -> Box<EquipoM> {
            Box::new(EquipoM {
                p: Reserva::nueva(1, ayudas),
                miembros: AtomicUsize::new(0),
                fin: AtomicBool::new(false),
                vivo: UnsafeCell::new(true),
                vueltas,
                global,
                con_hueco,
            })
        }

        fn tocar(&self) {
            self.vivo.with(|v| assert!(unsafe { *v }, "un miembro tocó el equipo de una pila ya soltada"));
        }

        fn disolver(&self) {
            self.fin.store(true, Relaxed);
            self.p.apagar();
        }
    }

    fn girar_equipo(eq: &EquipoM, r: &Reserva<Trab>, global: u64, anuncio: &AtomicU64, visto: u64) -> bool {
        eq.tocar();
        for _ in 0..eq.vueltas {
            if anuncio.load(Acquire) != visto {
                return true;
            }
            if eq.fin.load(Relaxed) {
                loom::thread::yield_now();
                return true;
            }
            if r.anuncio_actual() != global {
                eq.disolver();
                return true;
            }
        }
        if eq.con_hueco {
            eq.disolver();
        } else {
            loom::thread::yield_now();
        }
        true
    }

    fn bucle(r: &Reserva<Trab>, eq: &EquipoM) {
        eq.tocar();
        let i = eq.miembros.fetch_add(1, Relaxed);
        let global = eq.global;
        eq.p.obrero(i, |a, v| girar_equipo(eq, r, global, a, v), |rec| correr(&eq.p, rec));
        eq.tocar();
    }

    /// `en_region`: lo que devuelve son los bloques que hacían de pila, para que vivan hasta el final de la ejecución.
    fn en_region(r: &Reserva<Trab>, ayudas: usize, vueltas: usize, cuerpo: impl FnOnce(&EquipoM)) -> (Box<EquipoM>, Box<Trab>) {
        en_region_con(r, ayudas, vueltas, true, cuerpo)
    }

    fn en_region_con(r: &Reserva<Trab>, ayudas: usize, vueltas: usize, con_hueco: bool, cuerpo: impl FnOnce(&EquipoM)) -> (Box<EquipoM>, Box<Trab>) {
        let eq = EquipoM::nuevo(ayudas, vueltas, con_hueco, r.anuncio_actual() + 1);
        let mut t = Trab::nuevo(0, 0);
        t.region = &*eq as *const EquipoM as usize;
        if let Some(s) = r.publicar(&*t, ayudas) {
            cuerpo(&eq);
            eq.disolver();
            r.cerrar_y_esperar(s);
        }
        t.vivo.with_mut(|v| unsafe { *v = false });
        eq.vivo.with_mut(|v| unsafe { *v = false });
        (eq, t)
    }

    /// `en_paralelo` del dueño: en el equipo mientras siga en pie; si no, en la global.
    fn llamada(r: &Reserva<Trab>, eq: &EquipoM, t: &Trab, plazas: usize) {
        if eq.fin.load(Relaxed) {
            dueno(r, t, plazas);
        } else {
            dueno(&eq.p, t, plazas);
        }
    }

    /// Una llamada del equipo con un miembro que puede disolver en cualquier punto (cuerpo con el trabajo todavía abierto).
    #[test]
    fn region_una_llamada() {
        modelo(2, || {
            let r = Arc::new(Reserva::<Trab>::nueva(1, 1));
            let hs = arrancar(&r, 1);
            let a = Trab::nuevo(2, 0);
            let _pila = en_region(&r, 1, 2, |eq| {
                llamada(&r, eq, &a, 1);
            });
            parar(&r, hs);
        });
    }

    /// Dos llamadas seguidas: reciclaje de la ranura del equipo, con la disolución por hueco entre las dos.
    #[test]
    fn region_dos_llamadas_y_disolucion() {
        modelo(2, || {
            let r = Arc::new(Reserva::<Trab>::nueva(2, 1));
            let hs = arrancar(&r, 1);
            let (a, b) = (Trab::nuevo(1, 0), Trab::nuevo(1, 0));
            let _pila = en_region(&r, 1, 1, |eq| {
                llamada(&r, eq, &a, 1);
                llamada(&r, eq, &b, 1);
            });
            parar(&r, hs);
        });
    }

    /// Cuerpo vacío (lo mismo que un pánico al empezar): el dueño cierra con un rezagado entrando a `bucle`.
    #[test]
    fn region_que_cierra_en_seguida() {
        modelo(3, || {
            let r = Arc::new(Reserva::<Trab>::nueva(1, 1));
            let hs = arrancar(&r, 1);
            let _pila = en_region(&r, 1, 1, |_| {});
            parar(&r, hs);
        });
    }

    /// Dos miembros: uno disuelve mientras el otro reclama o arranca, y el dueño cierra.
    #[test]
    fn region_dos_miembros() {
        modelo(1, || {
            let r = Arc::new(Reserva::<Trab>::nueva(1, 2));
            let hs = arrancar(&r, 2);
            let a = Trab::nuevo(2, 0);
            let _pila = en_region(&r, 2, 1, |eq| {
                llamada(&r, eq, &a, 2);
            });
            parar(&r, hs);
        });
    }

    /// Otro dueño publica en la global con el equipo abierto, y el ayudante tiene que servirlo: la región no se cierra hasta
    /// que lo sirva, así que retener al ayudante sin disolver deja a todos bloqueados.
    #[test]
    fn region_otro_dueno_recupera_al_ayudante() {
        modelo(1, || {
            let r = Arc::new(Reserva::<Trab>::nueva(2, 1));
            let hs = arrancar(&r, 1);
            let b = Arc::new(Trab::nuevo(1, 1));
            let servido = Arc::new((Mutex::new(false), Condvar::new()));
            let (r2, b2, s2) = (r.clone(), b.clone(), servido.clone());
            let otro = loom::thread::spawn(move || {
                dueno(&r2, &b2, 1);
                *s2.0.lock().unwrap() = true;
                s2.1.notify_all();
            });
            let _pila = en_region(&r, 1, 2, |_| {
                let mut h = servido.0.lock().unwrap();
                while !*h {
                    h = servido.1.wait(h).unwrap();
                }
            });
            otro.join().unwrap();
            parar(&r, hs);
        });
    }

    /// RP-2: otro dueño publica con la región ya abierta, pero antes de que entre su miembro, y solo el aviso de
    /// la global puede soltar a ese miembro (sin hueco). Si el miembro tomara su referencia al entrar, no lo vería nunca: con
    /// la instantánea por miembro, esta prueba agota las ramas de loom.
    #[test]
    fn region_ve_lo_publicado_antes_de_que_entre_su_miembro() {
        modelo(2, || {
            let r = Arc::new(Reserva::<Trab>::nueva(2, 1));
            let hs = arrancar(&r, 1);
            let r2 = r.clone();
            let _pila = en_region_con(&r, 1, 1, false, move |_| {
                let otro = loom::thread::spawn(move || {
                    let b = Trab::nuevo(1, 1);
                    dueno(&r2, &b, 1);
                    b
                });
                let _b = otro.join().unwrap();
            });
            parar(&r, hs);
        });
    }
}
