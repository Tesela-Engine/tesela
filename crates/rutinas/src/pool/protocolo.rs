//! Protocolo de la reserva sin cerrojo en el camino caliente. Lo usan `pool.rs` (con `std`) y el modelo
//! de `loom` (`crates/rutinas/loom_pool`), que incluye este archivo con `#[path]` y su propio módulo `sync`.
//!
//! Cada trabajo publicado ocupa una ranura con una sola palabra de estado; reclamar, cerrar y salir son operaciones atómicas
//! sobre ella. Invariantes (las prueba el modelo y `tests/pool_*`):
//! - I1: un ayudante solo entra a un trabajo con un CAS que, en el mismo paso, resta una plaza libre y suma un activo; no
//!   hay plazas en una ranura cerrada, así que tras `cerrar` nadie más entra.
//! - I2: el dueño no suelta la ranura (ni vuelve) hasta leer `activos == 0` con Acquire después de cerrarla; cada ayudante
//!   resta su activo con Release como último acceso al trabajo, así que todo lo que escribió se ve al volver.
//! - I3: la palabra lleva una generación que sube cada vez que un dueño toma la ranura: un CAS con un estado viejo falla
//!   aunque la ranura se haya reciclado (sin ABA, salvo 2^31 reciclajes de la misma ranura en medio de un solo CAS).
//! - I4 (no perder avisos): quien se duerme marca su bit en `dormidos`, hace `fence(SeqCst)` y vuelve a mirar las ranuras;
//!   quien publica (o deja plazas al reclamar) escribe la ranura, hace `fence(SeqCst)` y mira `dormidos`. Por el orden total
//!   de las dos vallas, alguno de los dos ve lo del otro.
use super::sync::{AtomicPtr, AtomicU64, AtomicUsize, Mutex, Ordering::*, Thread, fence, park, spin_loop, yield_now};

// Palabra de estado de una ranura: bits 0..16 activos (ayudantes dentro de `f`), 16..32 libres (plazas por reclamar; 0 =
// cerrada), bit 32 ocupada (un dueño la tiene), 33..64 generación.
const A1: u64 = 1;
const MASC_A: u64 = 0xFFFF;
const L1: u64 = 1 << 16;
const MASC_L: u64 = 0xFFFF << 16;
const OCUPADA: u64 = 1 << 32;
const G1: u64 = 1 << 33;
/// Tope de ayudantes por reserva (un bit de `dormidos` por ayudante).
pub const MAX_AYUDANTES: usize = 63;
/// Tope de plazas por trabajo (16 bits de `libres`).
pub const MAX_PLAZAS: usize = 0xFFFF;

/// Separa cada atómico caliente en su propia línea (128 bytes: la línea y su vecina, que el prefetcher trae en pareja).
#[repr(align(128))]
pub struct Linea<T>(pub T);

pub struct Ranura<T> {
    estado: AtomicU64,
    trabajo: AtomicPtr<T>,
}

pub struct Reserva<T> {
    ranuras: Box<[Linea<Ranura<T>>]>,
    /// Ranuras que alguna vez se usaron (los ayudantes miran solo esas).
    alto: Linea<AtomicUsize>,
    /// Sube con cada publicación: los ayudantes que giran miran solo esto.
    anuncio: Linea<AtomicU64>,
    /// Bit `i` = el ayudante `i` está dormido (o a punto) y hay que despertarlo con `unpark`.
    dormidos: Linea<AtomicU64>,
    hilos: Box<[Linea<Mutex<Option<Thread>>>]>,
    /// Solo para el modelo y las pruebas: los ayudantes salen del bucle.
    apagada: AtomicU64,
}

/// Estado de la reserva para el diagnóstico de las pruebas: ranuras tomadas por un dueño, ranuras con
/// plazas sin reclamar y su total, ayudantes dentro de algún trabajo y ayudantes dormidos (bits de `dormidos`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Foto {
    pub ranuras: usize,
    pub ayudantes: usize,
    pub ocupadas: usize,
    pub con_plazas: usize,
    pub plazas: usize,
    pub activos: usize,
    pub dormidos: usize,
}

/// Lo que devuelve un reclamo con éxito: la ranura, el trabajo y cuántas plazas quedaron libres tras el reclamo.
pub struct Reclamo<T> {
    pub ranura: usize,
    pub trabajo: *const T,
    #[allow(dead_code)] // lo leen la traza y el modelo de loom
    pub restantes: usize,
}

impl<T> Reserva<T> {
    pub fn nueva(ranuras: usize, ayudantes: usize) -> Self {
        Self::intentar_nueva(ranuras, ayudantes).expect("sin memoria para la reserva de hilos")
    }

    /// Como `nueva`, sin abortar si no hay memoria: cada región reserva la suya en cada inferencia, y sin ella corre sin equipo.
    pub fn intentar_nueva(ranuras: usize, ayudantes: usize) -> Option<Self> {
        assert!(ayudantes <= MAX_AYUDANTES && ranuras > 0);
        let mut rs = Vec::new();
        rs.try_reserve_exact(ranuras).ok()?;
        rs.extend((0..ranuras).map(|_| Linea(Ranura { estado: AtomicU64::new(0), trabajo: AtomicPtr::new(std::ptr::null_mut()) })));
        let mut hs = Vec::new();
        hs.try_reserve_exact(ayudantes).ok()?;
        hs.extend((0..ayudantes).map(|_| Linea(Mutex::new(None))));
        Some(Reserva {
            ranuras: rs.into_boxed_slice(),
            alto: Linea(AtomicUsize::new(0)),
            anuncio: Linea(AtomicU64::new(0)),
            dormidos: Linea(AtomicU64::new(0)),
            hilos: hs.into_boxed_slice(),
            apagada: AtomicU64::new(0),
        })
    }

    /// Toma una ranura libre y publica `t` con `plazas` plazas para ayudantes. `None` si todas están ocupadas (quien llama
    /// corre solo: el contrato de `f` lo permite).
    pub fn publicar(&self, t: *const T, plazas: usize) -> Option<usize> {
        let plazas = plazas.min(MAX_PLAZAS) as u64;
        for (s, r) in self.ranuras.iter().enumerate() {
            let r = &r.0;
            let e = r.estado.load(Relaxed);
            if e & OCUPADA != 0 {
                continue;
            }
            // nueva generación, ocupada, sin plazas ni activos: nadie más puede tocar la palabra hasta abrirla (I1, I3)
            let tomada = (e & !(MASC_A | MASC_L)).wrapping_add(G1) | OCUPADA;
            if r.estado.compare_exchange(e, tomada, Acquire, Relaxed).is_err() {
                continue;
            }
            r.trabajo.store(t as *mut T, Relaxed);
            self.alto.0.fetch_max(s + 1, Relaxed);
            // abre: el Release publica `trabajo` a quien reclame con Acquire (también vía los CAS de otros ayudantes)
            r.estado.store(tomada | (plazas << 16), Release);
            self.anuncio.0.fetch_add(1, Release);
            fence(SeqCst); // I4
            if self.dormidos.0.load(Relaxed) != 0 {
                self.despertar_uno();
            }
            return Some(s);
        }
        None
    }

    /// Entra a algún trabajo con plazas (I1). El trabajo sigue vivo hasta `salir(ranura)`.
    pub fn reclamar(&self) -> Option<Reclamo<T>> {
        let alto = self.alto.0.load(Relaxed).min(self.ranuras.len());
        for (s, r) in self.ranuras[..alto].iter().enumerate() {
            let r = &r.0;
            let mut e = r.estado.load(Relaxed);
            while e & MASC_L != 0 {
                match r.estado.compare_exchange_weak(e, e - L1 + A1, Acquire, Relaxed) {
                    Ok(_) => {
                        let restantes = ((e & MASC_L) >> 16) as usize - 1;
                        if restantes > 0 {
                            // quedan plazas: propaga el aviso a un dormido (el dueño despertó como mucho a uno)
                            fence(SeqCst); // I4
                            if self.dormidos.0.load(Relaxed) != 0 {
                                self.despertar_uno();
                            }
                        }
                        return Some(Reclamo { ranura: s, trabajo: r.trabajo.load(Relaxed), restantes });
                    }
                    Err(x) => e = x,
                }
            }
        }
        None
    }

    /// El ayudante deja el trabajo: después de esto no puede tocarlo (I2).
    pub fn salir(&self, ranura: usize) {
        self.ranuras[ranura].0.estado.fetch_sub(A1, Release);
    }

    /// Cierra la ranura (nadie más entra), espera a los que están dentro y la suelta. Al volver ningún ayudante usa el
    /// trabajo y todo lo que escribieron es visible (I1, I2).
    pub fn cerrar_y_esperar(&self, ranura: usize) {
        let r = &self.ranuras[ranura].0;
        let mut e = r.estado.fetch_and(!MASC_L, Relaxed) & !MASC_L;
        let mut i = 0u32;
        while e & MASC_A != 0 {
            paso_de_espera(&mut i);
            e = r.estado.load(Acquire);
        }
        // Acquire con la última salida (también si el bucle no corrió: `activos` ya era 0 al cerrar)
        fence(Acquire);
        r.trabajo.store(std::ptr::null_mut(), Relaxed);
        r.estado.store(e & !OCUPADA, Release);
    }

    /// ¿Hay alguna ranura con plazas?
    fn hay_plazas(&self) -> bool {
        let alto = self.alto.0.load(Relaxed).min(self.ranuras.len());
        self.ranuras[..alto].iter().any(|r| r.0.estado.load(Relaxed) & MASC_L != 0)
    }

    /// Despierta a un ayudante dormido (el de bit más bajo); `false` si no había ninguno.
    fn despertar_uno(&self) -> bool {
        loop {
            let m = self.dormidos.0.load(Relaxed);
            if m == 0 {
                return false;
            }
            let b = 1u64 << m.trailing_zeros();
            if self.dormidos.0.fetch_and(!b, AcqRel) & b != 0 {
                let i = m.trailing_zeros() as usize;
                // nadie entra en pánico con este cerrojo tomado; aun así, envenenado no debe perder el aviso
                if let Some(h) = self.hilos[i].0.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                    h.unpark();
                }
                return true;
            }
        }
    }

    /// Duerme al ayudante `i` hasta que alguien lo despierte; vuelve en seguida si ya hay plazas (I4).
    fn dormir(&self, i: usize) {
        let b = 1u64 << i;
        self.dormidos.0.fetch_or(b, Relaxed);
        fence(SeqCst); // I4
        if self.hay_plazas() || self.apagada.load(Relaxed) != 0 {
            // si alguien ya borró el bit, su `unpark` deja una ficha: el próximo `park` volverá antes y se repite el bucle
            self.dormidos.0.fetch_and(!b, Relaxed);
            return;
        }
        while self.dormidos.0.load(Acquire) & b != 0 && self.apagada.load(Relaxed) == 0 {
            park();
        }
    }

    /// Bucle del ayudante `i`: reclama y corre trabajos; sin trabajo, `girar(anuncio, visto)` espera (acotado) a que cambie
    /// el anuncio y devuelve `true` si cambió; si no, duerme. `correr` ejecuta el trabajo y no debe desenrollar.
    pub fn obrero(&self, i: usize, girar: impl Fn(&AtomicU64, u64) -> bool, correr: impl Fn(&Reclamo<T>)) {
        *self.hilos[i].0.lock().unwrap_or_else(|e| e.into_inner()) = Some(super::sync::current());
        loop {
            if self.apagada.load(Relaxed) != 0 {
                return;
            }
            let visto = self.anuncio.0.load(Acquire);
            if let Some(rec) = self.reclamar() {
                correr(&rec);
                self.salir(rec.ranura);
                continue;
            }
            if girar(&self.anuncio.0, visto) {
                continue;
            }
            self.dormir(i);
        }
    }

    /// Lectura suelta del anuncio, que cambia con cada `publicar`: un equipo la mira para saber si otro dueño pide ayudantes.
    pub fn anuncio_actual(&self) -> u64 {
        self.anuncio.0.load(Relaxed)
    }

    /// Foto del estado para el diagnóstico de las pruebas (lecturas `Relaxed` sueltas, no una instantánea atómica; fuera
    /// del camino caliente).
    #[allow(dead_code)]
    pub fn foto(&self) -> Foto {
        let mut f = Foto { ranuras: self.ranuras.len(), ayudantes: self.hilos.len(), ..Foto::default() };
        for r in self.ranuras.iter() {
            let e = r.0.estado.load(Relaxed);
            f.ocupadas += (e & OCUPADA != 0) as usize;
            f.con_plazas += (e & MASC_L != 0) as usize;
            f.plazas += ((e & MASC_L) >> 16) as usize;
            f.activos += (e & MASC_A) as usize;
        }
        f.dormidos = self.dormidos.0.load(Relaxed).count_ones() as usize;
        f
    }

    /// Los ayudantes salen del bucle (los dormidos se despiertan). La usan las pruebas, el modelo y el cierre de cada región.
    #[allow(dead_code)]
    pub fn apagar(&self) {
        self.apagada.store(1, SeqCst);
        fence(SeqCst);
        while self.despertar_uno() {}
        for h in self.hilos.iter() {
            if let Some(h) = h.0.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                h.unpark();
            }
        }
    }
}

/// Un paso de la espera de quien cierra (contador `i`): gira las primeras vueltas y después cede el procesador. El contador
/// se queda en el tope: sumando siempre, tras 2^32 vueltas un build con comprobación de desbordes entraba
/// en pánico dentro de la guardia y quien llama volvía con un ayudante todavía dentro.
#[inline(always)]
pub(crate) fn paso_de_espera(i: &mut u32) {
    if *i < 2000 {
        *i += 1;
        spin_loop();
    } else {
        yield_now();
    }
}
