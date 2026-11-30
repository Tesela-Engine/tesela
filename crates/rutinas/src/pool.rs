//! Reserva de hilos persistentes: reemplaza `thread::scope` + `spawn` en cada operación (en Windows lanzar 7 hilos cuesta
//! ~0.2-0.4 ms, más que la mayoría de las capas pequeñas). `en_paralelo(n, f)` corre `f` en el hilo que llama y en hasta
//! `n - 1` hilos de la reserva, y vuelve cuando todos los que arrancaron terminaron. Los participantes que no llegaron a
//! arrancar se cancelan: `f` siempre es un bucle que consume trabajo de una cola atómica, así que el resultado no depende
//! de cuántos participen (ni del orden).
//!
//! Protocolo sin cerrojo en el camino caliente: ver `pool/protocolo.rs` y sus invariantes. La reserva tiene
//! tantos ayudantes como procesadores permite la máscara de afinidad del proceso, menos uno (`TESELA_POOL_AYUDANTES` lo fija);
//! sin trabajo, cada ayudante gira `TESELA_POOL_GIRO_US` us (50 por omisión), cede el procesador hasta 4 veces eso y duerme:
//! con el motor ocioso la reserva no gasta CPU.
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering::*};
use std::time::Instant;

/// Primitivas que usa el protocolo (el modelo de `loom` incluye el mismo archivo con las suyas).
mod sync {
    pub use std::hint::spin_loop;
    pub use std::sync::Mutex;
    pub use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering, fence};
    pub use std::thread::{Thread, current, park, yield_now};
}
mod protocolo;
pub use protocolo::Foto;
use protocolo::{Reclamo, Reserva as Protocolo};

type Obra = dyn Fn() + Sync;

/// Ranuras de trabajos a la vez (dueños concurrentes, incluidas las llamadas anidadas). Si se llenan, quien llama corre solo.
const RANURAS: usize = 64;
/// Giro por omisión antes de ceder y dormir (us).
const GIRO_US: u64 = 50;

/// Contadores opcionales del pool (apagados por defecto): llamadas, tiempo total dentro de `en_paralelo`, cola de espera
/// de quien llama (desequilibrio + latencia de los ayudantes) y latencia de arranque de cada ayudante.
static ESTADISTICAS: AtomicBool = AtomicBool::new(false);
static E_LLAMADAS: AtomicU64 = AtomicU64::new(0);
static E_TOTAL_NS: AtomicU64 = AtomicU64::new(0);
static E_PROPIO_NS: AtomicU64 = AtomicU64::new(0);
static E_COLA_NS: AtomicU64 = AtomicU64::new(0);
static E_ARRANQUE_NS: AtomicU64 = AtomicU64::new(0);
static E_ARRANQUES: AtomicU64 = AtomicU64::new(0);
static E_SIN_AYUDA: AtomicU64 = AtomicU64::new(0);

/// Enciende o apaga los contadores y los pone a cero.
pub fn estadisticas_activar(on: bool) {
    for c in [&E_LLAMADAS, &E_TOTAL_NS, &E_PROPIO_NS, &E_COLA_NS, &E_ARRANQUE_NS, &E_ARRANQUES, &E_SIN_AYUDA] {
        c.store(0, Relaxed);
    }
    ESTADISTICAS.store(on, Relaxed);
}

/// (llamadas, ns totales dentro del pool) acumulados desde `estadisticas_activar`.
pub fn contadores() -> (u64, u64) {
    (E_LLAMADAS.load(Relaxed), E_TOTAL_NS.load(Relaxed))
}

/// (llamadas, ms totales dentro del pool, ms propios de quien llama, ms de cola de espera, us medios de arranque de un
/// ayudante, ayudas por llamada, llamadas sin ranura libre: corrieron solas).
pub fn estadisticas() -> (u64, f64, f64, f64, f64, f64, u64) {
    let n = E_LLAMADAS.load(Relaxed);
    let a = E_ARRANQUES.load(Relaxed);
    (
        n,
        E_TOTAL_NS.load(Relaxed) as f64 / 1e6,
        E_PROPIO_NS.load(Relaxed) as f64 / 1e6,
        E_COLA_NS.load(Relaxed) as f64 / 1e6,
        E_ARRANQUE_NS.load(Relaxed) as f64 / 1e3 / a.max(1) as f64,
        a as f64 / n.max(1) as f64,
        E_SIN_AYUDA.load(Relaxed),
    )
}

/// Foto del estado de la reserva (la arranca si no lo estaba), para el diagnóstico de las pruebas: lecturas sueltas, no
/// una instantánea atómica. `ayudantes` cuenta los pedidos al arrancar, aunque alguno no se haya podido crear.
#[doc(hidden)]
pub fn foto() -> Foto {
    loop {
        if let Some(r) = reserva() {
            return r.p.foto();
        }
        // otro hilo la está creando; solo las pruebas llaman aquí, y en el hijo de un `fork` esa creación no acaba nunca
        if EN_HIJO_DE_FORK.load(Relaxed) {
            return Foto::default();
        }
        std::thread::yield_now();
    }
}

thread_local! {
    /// Llamadas de este hilo que no hallaron ranura libre y corrieron solas (solo se escribe en ese camino frío).
    static SIN_RANURA: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Cuántas llamadas de ESTE hilo no hallaron ranura libre y corrieron solas. Las pruebas lo leen antes y después de una
/// llamada para saber si publicó.
#[doc(hidden)]
pub fn sin_ranura_en_este_hilo() -> u64 {
    SIN_RANURA.with(|c| c.get())
}

/// Línea de tiempo por llamada (feature `traza_pool`): marcas de TSC de quien llama y de cada ayudante.
#[cfg(feature = "traza_pool")]
pub mod traza {
    use std::cell::Cell;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU64;
    /// Marcas por ayudante (índice = orden de reclamo): despertar, cerrojo tomado (= reclamo: ya no hay cerrojo), reclamo
    /// hecho, fin de `f`, modo.
    pub const EV: usize = 5;
    pub const MAXA: usize = 32;
    pub fn tsc() -> u64 {
        #[cfg(target_arch = "x86_64")]
        {
            // SEGURIDAD: `rdtsc` no tiene precondiciones (solo lee el contador de ciclos).
            #[allow(unused_unsafe)]
            unsafe {
                core::arch::x86_64::_rdtsc()
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            0
        }
    }
    thread_local! {
        /// (marca del despertar, modo: 0 venía de otro trabajo, 1 giro, 2 cesión, 3 venía de dormir)
        pub static DESPERTAR: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
    }
    #[derive(Clone, Debug)]
    pub struct Registro {
        /// entrada, publicado, publicado, fin del `f` propio, cerrado, fin de la espera, publicado, 0
        pub dueno: [u64; 8],
        pub ayudas: usize,
        pub ayudantes: Vec<[u64; EV]>,
    }
    pub struct Marcas(pub [AtomicU64; MAXA * EV]);
    impl Marcas {
        pub fn nuevas() -> Self {
            Marcas(std::array::from_fn(|_| AtomicU64::new(0)))
        }
    }
    pub static REGISTROS: Mutex<Vec<Registro>> = Mutex::new(Vec::new());
    /// Vacía y devuelve los registros acumulados.
    pub fn tomar() -> Vec<Registro> {
        std::mem::take(&mut *REGISTROS.lock().unwrap())
    }
}

struct Trabajo {
    puesto: Instant,
    f: *const Obra,
    panico: AtomicBool,
    #[cfg(feature = "traza_pool")]
    marcas: traza::Marcas,
    #[cfg(feature = "traza_pool")]
    ayudas: usize,
}

struct Reserva {
    p: Protocolo<Trabajo>,
    hilos: usize,
}

/// La reserva del proceso (nula hasta la primera llamada que la necesita). Solo la publica `crear_reserva`, de un
/// `Box::leak`: vive lo que el proceso.
static RESERVA: AtomicPtr<Reserva> = AtomicPtr::new(std::ptr::null_mut());
/// Algún hilo empezó a crear la reserva. Quien llega mientras tanto corre en serie en vez de esperarlo: un `fork` que caía
/// con otro hilo dentro de la creación (antes, el `get_or_init` de un `OnceLock`) dejaba esa espera en curso para siempre
/// en el hijo.
static CREANDO: AtomicBool = AtomicBool::new(false);
/// este proceso es el hijo de un `fork` hecho con la reserva creada o creándose.
/// Hereda su memoria pero no sus ayudantes, y un `Mutex` de un ayudante que otro hilo del padre tuviera tomado en ese
/// momento no se suelta nunca: `en_paralelo` corre en serie y no toca la reserva. Lo pone el manejador de `fork`.
static EN_HIJO_DE_FORK: AtomicBool = AtomicBool::new(false);

/// El manejador de `pthread_atfork` que marca `EN_HIJO_DE_FORK` en el hijo (solo Linux: en Windows no hay `fork`).
#[cfg(target_os = "linux")]
mod fork {
    use std::sync::atomic::{AtomicBool, Ordering::*};

    unsafe extern "C" {
        fn pthread_atfork(antes: Option<unsafe extern "C" fn()>, padre: Option<unsafe extern "C" fn()>, hijo: Option<unsafe extern "C" fn()>) -> i32;
    }

    /// Corre en el hijo, donde solo existe el hilo que llamó a `fork`: un `store` atómico (seguro ante señales).
    extern "C" fn en_el_hijo() {
        super::EN_HIJO_DE_FORK.store(true, Relaxed);
    }

    static REGISTRADO: AtomicBool = AtomicBool::new(false);

    /// Registra el manejador ANTES de marcarlo como registrado: quien ve la marca sabe que un `fork` posterior lo corre
    /// (glibc serializa `pthread_atfork` y `fork` con el mismo cerrojo). Dos hilos que llegan a la vez lo registran dos
    /// veces, sin daño: marcar es idempotente. `false` si no se pudo registrar (ENOMEM): entonces no se crea la reserva.
    pub(super) fn registrar() -> bool {
        if !REGISTRADO.load(Acquire) {
            // SEGURIDAD: `en_el_hijo` es una función de este binario con la firma que pide `pthread_atfork`; si la
            // extensión se descargara (`dlclose`), glibc la quita de la lista (la registra con el `__dso_handle` de quien
            // llama). Si el registro falla no se marca y se reintenta la próxima vez.
            if unsafe { pthread_atfork(None, None, Some(en_el_hijo)) } != 0 {
                return false;
            }
            REGISTRADO.store(true, Release);
        }
        true
    }
}

#[cfg(not(target_os = "linux"))]
mod fork {
    pub(super) fn registrar() -> bool {
        true
    }
}

/// Ayudantes de la reserva: procesadores que permite la afinidad del proceso (`available_parallelism` no la mira en
/// Windows: con 0x5555 daba 23 ayudantes para 8 procesadores) menos uno, o `TESELA_POOL_AYUDANTES`.
fn ayudantes() -> usize {
    if let Some(n) = entorno::var("POOL_AYUDANTES").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        return n.min(protocolo::MAX_AYUDANTES);
    }
    let logicos = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let permitidos = crate::afinidad::procesadores_permitidos().unwrap_or(logicos);
    logicos.min(permitidos).clamp(1, 32) - 1
}

/// La reserva, o `None` mientras otro hilo la crea (quien llama corre en serie).
fn reserva() -> Option<&'static Reserva> {
    let p = RESERVA.load(Acquire);
    if p.is_null() {
        return crear_reserva();
    }
    // SEGURIDAD: un puntero no nulo solo lo publica `crear_reserva` (con `Release`), de un `Box::leak` que nunca se suelta
    Some(unsafe { &*p })
}

#[cold]
fn crear_reserva() -> Option<&'static Reserva> {
    // el manejador de `fork` queda registrado antes de que exista ningún ayudante; sin él, en serie (y se reintenta)
    if !fork::registrar() || CREANDO.swap(true, AcqRel) {
        return None;
    }
    let n = ayudantes();
    let giro = entorno::var("POOL_GIRO_US").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(GIRO_US).min(100_000);
    // sin memoria para las ranuras: no se queda `CREANDO` (el proceso correría en serie para siempre); se reintenta luego
    let Some(p) = Protocolo::intentar_nueva(RANURAS, n) else {
        CREANDO.store(false, Release);
        return None;
    };
    let r: &'static Reserva = Box::leak(Box::new(Reserva { p, hilos: n }));
    for i in 0..n {
        // si un hilo no se pudo crear, su plaza queda sin reclamar: quien llama hace ese trabajo
        let _ = std::thread::Builder::new().name("motor-reserva".into()).spawn(move || r.p.obrero(i, |a, v| girar(a, v, giro), correr));
    }
    RESERVA.store(r as *const Reserva as *mut Reserva, Release);
    Some(r)
}

/// Espera a que cambie el anuncio: gira `giro` us, cede el procesador hasta `4 * giro` y se rinde (`false`).
fn girar(anuncio: &AtomicU64, visto: u64, giro: u64) -> bool {
    let t0 = Instant::now();
    loop {
        for _ in 0..32 {
            if anuncio.load(Acquire) != visto {
                #[cfg(feature = "traza_pool")]
                traza::DESPERTAR.with(|c| c.set((traza::tsc(), if t0.elapsed().as_micros() as u64 >= giro { 2 } else { 1 })));
                return true;
            }
            std::hint::spin_loop();
        }
        let us = t0.elapsed().as_micros() as u64;
        if us >= 4 * giro {
            #[cfg(feature = "traza_pool")]
            traza::DESPERTAR.with(|c| c.set((0, 3)));
            return false;
        }
        if us >= giro {
            std::thread::yield_now();
        }
    }
}

/// Corre la parte de un ayudante. No desenrolla: el pánico de `f` (y el de soltar su carga) se queda aquí.
fn correr(rec: &Reclamo<Trabajo>) {
    // SEGURIDAD: el reclamo cuenta a este hilo entre los activos de la ranura: el dueño no vuelve (ni suelta el `Trabajo` de
    // su pila) hasta que `salir`, que va después de esta función, lo reste (invariante I2 del protocolo).
    let t = unsafe { &*rec.trabajo };
    #[cfg(feature = "traza_pool")]
    let k = t.ayudas - rec.restantes - 1;
    #[cfg(feature = "traza_pool")]
    if k < traza::MAXA {
        let (d, m) = traza::DESPERTAR.with(|c| c.get());
        let ahora = traza::tsc();
        let b = k * traza::EV;
        for (j, v) in [d, ahora, ahora, 0, m].into_iter().enumerate() {
            t.marcas.0[b + j].store(v, Relaxed);
        }
    }
    if ESTADISTICAS.load(Relaxed) {
        E_ARRANQUE_NS.fetch_add(t.puesto.elapsed().as_nanos() as u64, Relaxed);
        E_ARRANQUES.fetch_add(1, Relaxed);
    }
    // SEGURIDAD: `t.f` apunta a la `f` de `en_paralelo`, que no vuelve mientras este hilo siga activo (mismo argumento).
    let f = unsafe { &*t.f };
    if let Err(carga) = catch_unwind(AssertUnwindSafe(f)) {
        t.panico.store(true, Release);
        // la carga se suelta bajo `catch_unwind`: si su `Drop` entrara en pánico, este hilo moriría contado entre los
        // activos y quien llama lo esperaría para siempre; solo esa segunda carga se olvida
        if let Err(otra) = catch_unwind(AssertUnwindSafe(move || drop(carga))) {
            std::mem::forget(otra);
        }
    }
    #[cfg(feature = "traza_pool")]
    {
        if k < traza::MAXA {
            t.marcas.0[k * traza::EV + 3].store(traza::tsc(), Relaxed);
        }
        traza::DESPERTAR.with(|c| c.set((traza::tsc(), 0)));
    }
}

/// Cierra el trabajo y espera a los ayudantes en vuelo, también si quien llama entra en pánico.
struct Guardia<'a> {
    p: &'a Protocolo<Trabajo>,
    ranura: usize,
}

impl Drop for Guardia<'_> {
    fn drop(&mut self) {
        self.p.cerrar_y_esperar(self.ranura);
    }
}

/// Región paralela: una reserva anidada, de una ranura, cuyos obreros son ayudantes de la reserva global que se
/// quedan dentro de un mismo trabajo mientras dure `en_region` o hasta que el equipo se disuelva. Dentro de ella, cada `en_paralelo` del dueño publica aquí, sin
/// pasar por la global: los miembros ya están girando y no hay cadena de avisos. El protocolo es el mismo de la reserva, con
/// sus invariantes y su modelo de loom.
struct Equipo {
    p: Protocolo<Trabajo>,
    miembros: AtomicUsize,
    fin: AtomicBool,
    ayudas: usize,
}

thread_local! {
    static EQUIPO: std::cell::Cell<*const Equipo> = const { std::cell::Cell::new(std::ptr::null()) };
}

impl Equipo {
    /// Los miembros vuelven a la reserva global y los `en_paralelo` siguientes del dueño publican allí. Cualquiera puede
    /// llamarla y varias veces; una llamada ya publicada aquí acaba bien, con los miembros que entraron o con el dueño solo.
    fn disolver(&self) {
        self.fin.store(true, Relaxed);
        self.p.apagar();
    }
}

/// Vueltas de `girar_equipo` antes de disolver el equipo: cada una son 32 miradas con `pause` (~0.4 us en un Zen 5), así que
/// ~1 ms. Los huecos entre capas de una inferencia son mucho más cortos, y tras un hueco mayor esperar a la reserva global
/// cuesta lo mismo que sin región. Cuenta vueltas y no lee el reloj: `Instant::now` cuesta ~50 ns y aquí no hace falta.
const VUELTAS_EQUIPO: u32 = if cfg!(miri) { 8 } else { 2400 };

/// Espera de un miembro. Vuelve con `true` si cambió el anuncio del equipo o si el equipo acabó (el obrero sale al ver
/// `apagada`). Si otro dueño publicó en la reserva global desde que se abrió la región (`global` es lo que valdría el anuncio
/// sin él) o si no llegó trabajo en `VUELTAS_EQUIPO`, disuelve el equipo: ningún ayudante queda retenido sin trabajar mientras
/// alguien lo pide. Lo publicado ANTES de abrir no lo ve: ese dueño corre solo hasta el próximo hueco.
fn girar_equipo(eq: &Equipo, r: &Reserva, global: u64, anuncio: &AtomicU64, visto: u64) -> bool {
    for _ in 0..VUELTAS_EQUIPO {
        for _ in 0..32 {
            if anuncio.load(Acquire) != visto {
                return true;
            }
            std::hint::spin_loop();
        }
        if eq.fin.load(Relaxed) {
            return true;
        }
        if r.p.anuncio_actual() != global {
            break;
        }
    }
    eq.disolver();
    true
}

struct GuardiaRegion<'a> {
    eq: &'a Equipo,
    p: &'a Protocolo<Trabajo>,
    ranura: usize,
}

impl Drop for GuardiaRegion<'_> {
    fn drop(&mut self) {
        EQUIPO.with(|e| e.set(std::ptr::null()));
        self.eq.disolver();
        self.p.cerrar_y_esperar(self.ranura);
    }
}

/// ¿Este hilo tiene un equipo abierto, disuelto o no? Las pruebas lo leen tras cada salida de `en_region`: un puntero que
/// quedara colgando apuntaría a una pila ya soltada, y sin esto nada lo delata hasta que `en_paralelo` lo use.
#[doc(hidden)]
pub fn equipo_en_este_hilo() -> bool {
    !EQUIPO.with(|e| e.get()).is_null()
}

/// Corre `cuerpo` en este hilo con un equipo de hasta `n - 1` ayudantes reservado para sus `en_paralelo`. Es solo una
/// optimización: el contrato de `en_paralelo` no cambia, llegue quien llegue, y si no hay ranura o ayudantes `cuerpo` corre
/// igual. `n <= 1` y la región dentro de otra del mismo hilo no hacen nada. El equipo se disuelve si otro dueño publica en la
/// reserva global o tras ~1 ms sin trabajo: el resto de `cuerpo` usa la reserva global, como sin región.
pub fn en_region<R>(n: usize, cuerpo: impl FnOnce() -> R) -> R {
    if n <= 1 || EN_HIJO_DE_FORK.load(Relaxed) || !EQUIPO.with(|e| e.get()).is_null() {
        return cuerpo();
    }
    let Some(r) = reserva() else { return cuerpo() };
    let ayudas = (n - 1).min(r.hilos);
    if ayudas == 0 {
        return cuerpo();
    }
    let Some(p) = Protocolo::intentar_nueva(1, ayudas) else {
        return cuerpo();
    };
    let eq = Equipo { p, miembros: AtomicUsize::new(0), fin: AtomicBool::new(false), ayudas };
    // antes de publicar y no al entrar cada miembro: si no, lo que otro dueño publique antes de que lleguen no se vería nunca
    let global = r.p.anuncio_actual() + 1;
    let bucle = || {
        let i = eq.miembros.fetch_add(1, Relaxed);
        eq.p.obrero(i, |a, v| girar_equipo(&eq, r, global, a, v), correr);
    };
    let f: &(dyn Fn() + Sync) = &bucle;
    // SEGURIDAD: se borra solo el tiempo de vida de `bucle`; `GuardiaRegion` cierra y espera a los activos antes de que
    // `bucle` y `eq` salgan de esta función, también si `cuerpo` entra en pánico.
    let fp: *const Obra = unsafe { std::mem::transmute::<*const (dyn Fn() + Sync + '_), *const Obra>(f as *const _) };
    let t = Trabajo {
        puesto: Instant::now(),
        f: fp,
        panico: AtomicBool::new(false),
        #[cfg(feature = "traza_pool")]
        marcas: traza::Marcas::nuevas(),
        #[cfg(feature = "traza_pool")]
        ayudas,
    };
    let Some(ranura) = r.p.publicar(&t, ayudas) else {
        return cuerpo();
    };
    let g = GuardiaRegion { eq: &eq, p: &r.p, ranura };
    EQUIPO.with(|e| e.set(&eq));
    let res = cuerpo();
    drop(g);
    res
}

/// Corre `f` a la vez en el hilo actual y en hasta `n - 1` hilos de la reserva. Vuelve cuando terminaron todos los que
/// arrancaron. Si algún participante entra en pánico, el pánico se repite aquí. Quien llama no corre trabajos ajenos
/// mientras espera (lo exige `bf16::convierte_entrada_par`, ver `tests/pool_concurrencia.rs`).
pub fn en_paralelo(n: usize, f: &(dyn Fn() + Sync)) {
    if n <= 1 || EN_HIJO_DE_FORK.load(Relaxed) {
        return f();
    }
    let eq = EQUIPO.with(|e| e.get());
    // SEGURIDAD: `EQUIPO` de este hilo es nulo o apunta al `Equipo` de la pila de `en_region`, más abajo en este mismo hilo; la
    // guardia de esa función lo borra antes de soltarlo.
    let equipo = unsafe { eq.as_ref() }.filter(|e| !e.fin.load(Relaxed));
    let (p, plazas): (&Protocolo<Trabajo>, usize) = match equipo {
        Some(e) => (&e.p, e.ayudas),
        None => {
            let Some(r) = reserva() else { return f() };
            (&r.p, r.hilos)
        }
    };
    let ayudas = (n - 1).min(plazas);
    if ayudas == 0 {
        return f();
    }
    // SEGURIDAD: se borra solo el tiempo de vida de `f`; la guardia (cerrar y esperar a los activos) garantiza que ningún
    // hilo la usa tras volver, también si `f` entra en pánico aquí (la guardia corre al desenrollar).
    let fp: *const Obra = unsafe { std::mem::transmute::<*const (dyn Fn() + Sync + '_), *const Obra>(f as *const _) };
    let est = ESTADISTICAS.load(Relaxed);
    #[cfg(feature = "traza_pool")]
    let m0 = traza::tsc();
    let t0 = Instant::now();
    let t = Trabajo {
        puesto: t0,
        f: fp,
        panico: AtomicBool::new(false),
        #[cfg(feature = "traza_pool")]
        marcas: traza::Marcas::nuevas(),
        #[cfg(feature = "traza_pool")]
        ayudas,
    };
    let Some(ranura) = p.publicar(&t, ayudas) else {
        SIN_RANURA.with(|c| c.set(c.get() + 1));
        if est {
            E_SIN_AYUDA.fetch_add(1, Relaxed);
        }
        return f();
    };
    #[cfg(feature = "traza_pool")]
    let m1 = traza::tsc();
    let g = Guardia { p, ranura };
    f();
    let propio = if est { t0.elapsed().as_nanos() as u64 } else { 0 };
    #[cfg(feature = "traza_pool")]
    let m3 = traza::tsc();
    drop(g);
    #[cfg(feature = "traza_pool")]
    registrar(&t, [m0, m1, m1, m3, m3, traza::tsc(), m1, 0]);
    if est {
        let total = t0.elapsed().as_nanos() as u64;
        E_PROPIO_NS.fetch_add(propio, Relaxed);
        E_COLA_NS.fetch_add(total - propio, Relaxed);
        E_TOTAL_NS.fetch_add(total, Relaxed);
        E_LLAMADAS.fetch_add(1, Relaxed);
    }
    if t.panico.load(Acquire) {
        panic!("un hilo de la reserva entró en pánico");
    }
}

#[cfg(feature = "traza_pool")]
fn registrar(t: &Trabajo, dueno: [u64; 8]) {
    let ayudantes = (0..t.ayudas.min(traza::MAXA))
        .map(|k| std::array::from_fn(|j| t.marcas.0[k * traza::EV + j].load(Relaxed)))
        .filter(|e: &[u64; traza::EV]| e[2] != 0)
        .collect();
    if let Ok(mut v) = traza::REGISTROS.lock() {
        v.push(traza::Registro { dueno, ayudas: t.ayudas, ayudantes });
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn reparte_y_suma() {
        for n in [1usize, 2, 4, 8, 64] {
            for _ in 0..200 {
                let sig = AtomicUsize::new(0);
                let suma = AtomicUsize::new(0);
                en_paralelo(n, &|| loop {
                    let i = sig.fetch_add(1, Relaxed);
                    if i >= 1000 {
                        break;
                    }
                    suma.fetch_add(i, Relaxed);
                });
                assert_eq!(suma.load(Relaxed), 1000 * 999 / 2);
            }
        }
    }

    #[test]
    fn anidado_y_concurrente() {
        let total = AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for _ in 0..4 {
                sc.spawn(|| {
                    for _ in 0..100 {
                        let sig = AtomicUsize::new(0);
                        en_paralelo(4, &|| loop {
                            let i = sig.fetch_add(1, Relaxed);
                            if i >= 16 {
                                break;
                            }
                            let s2 = AtomicUsize::new(0);
                            en_paralelo(3, &|| {
                                while s2.fetch_add(1, Relaxed) < 8 {
                                    total.fetch_add(1, Relaxed);
                                }
                            });
                        });
                    }
                });
            }
        });
        assert_eq!(total.load(Relaxed), 4 * 100 * 16 * 8);
    }

    /// la espera de quien cierra cuenta sus vueltas en un `u32`. Con `i += 1` sin tope, tras 2^32 vueltas
    /// (unos minutos cediendo el procesador a un ayudante que no sale) un build con comprobación de desbordes entra en
    /// pánico DENTRO de la guardia: quien llama volvería (desenrollando) con el ayudante todavía dentro de `f`; sin la
    /// comprobación el contador vuelve a cero y gira otra vez. El contador debe quedarse en el tope.
    #[test]
    fn la_espera_del_cierre_no_desborda_su_contador() {
        let mut i = u32::MAX - 1;
        for _ in 0..4 {
            protocolo::paso_de_espera(&mut i);
        }
        assert!(i >= 2000, "el contador de la espera volvió a {i}: desbordó");
    }

    #[test]
    fn panico_se_propaga() {
        let r = std::panic::catch_unwind(|| {
            en_paralelo(4, &|| panic!("x"));
        });
        assert!(r.is_err());
        // la reserva sigue sirviendo
        let c = AtomicUsize::new(0);
        en_paralelo(4, &|| {
            c.fetch_add(1, Relaxed);
        });
        assert!(c.load(Relaxed) >= 1);
    }
}
