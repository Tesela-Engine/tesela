//! Presupuesto de una ejecución: bytes vivos, plazo y cancelación.
//!
//! El tope de `comprobar_forma` es por tensor: un grafo válido con muchos tensores justo bajo el tope, o un Loop
//! que acumula salidas, suma más memoria que la máquina y el proceso aborta. Aquí se cuentan los bytes que el ejecutor
//! tiene vivos en una ejecución (las salidas de cada nodo, las acumulaciones de Loop y los intermedios de los subgrafos),
//! contra `TESELA_MAX_MEMORIA`. No es un asignador. Desde, cada búfer de tensor y cada lista de trabajo
//! de la referencia cuenta ANTES de reservarse, como trabajo del nodo y con su ficha, y se descuenta al soltarse dentro
//! del mismo nodo. El scratch de la Conv rápida cuenta una vez por llamada. Lo que retienen las reservas de búferes
//! queda en 1/16 del tope. Con un tope M, el pico del proceso es la base (pesos, empaquetado, código) más 1.25 × M.
//!
//! El plazo (`TESELA_PLAZO_MS`, apagado por defecto) y la cancelación son cooperativos: se miran entre nodos, entre
//! iteraciones de Loop y en los bucles externos de las operaciones de referencia que pueden tardar minutos.
//!
//! El contexto es del hilo: `Plan::correr` corre los nodos (y los subgrafos) en el hilo que lo llama. Una ejecución
//! anidada en el mismo hilo comparte el presupuesto de la de afuera.
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::{ErrorMotor, Resultado};

/// Presupuesto por defecto: 16 GiB, cuatro tensores f32 del tope por tensor (2^30 elementos).
const MAX_MEMORIA_DEFECTO: u64 = 16 << 30;
/// `u64::MAX` = todavía no se leyó la variable.
static MAX_MEMORIA: AtomicU64 = AtomicU64::new(u64::MAX);
/// Plazo en milisegundos; 0 = sin plazo; `u64::MAX` = todavía no se leyó la variable.
static PLAZO_MS: AtomicU64 = AtomicU64::new(u64::MAX);

/// Límites de una ejecución.
#[derive(Clone, Debug, Default)]
pub struct Limites {
    /// Bytes vivos como máximo (`None` = sin tope).
    pub memoria: Option<u64>,
    /// Tiempo máximo de la ejecución (`None` = sin plazo).
    pub plazo: Option<Duration>,
    /// Si otro hilo la pone en `true`, la ejecución se corta con error en el siguiente punto de control.
    pub cancelar: Option<Arc<AtomicBool>>,
}

impl Limites {
    /// Los de `TESELA_MAX_MEMORIA` y `TESELA_PLAZO_MS` (o lo fijado con `fijar_max_memoria` y `fijar_plazo_ms`).
    pub fn del_entorno() -> Limites {
        let plazo = plazo_ms();
        Limites { memoria: Some(max_memoria()), plazo: (plazo > 0).then(|| Duration::from_millis(plazo)), cancelar: None }
    }
}

/// Lee un tamaño en bytes con sufijo opcional K, M o G (potencias de 2).
fn leer_bytes(s: &str) -> Option<u64> {
    let s = s.trim();
    let (num, mult) = match s.char_indices().last()? {
        (i, 'k' | 'K') => (&s[..i], 1u64 << 10),
        (i, 'm' | 'M') => (&s[..i], 1 << 20),
        (i, 'g' | 'G') => (&s[..i], 1 << 30),
        _ => (s, 1),
    };
    num.trim().parse::<u64>().ok()?.checked_mul(mult)
}

/// Presupuesto de bytes vivos por ejecución: `TESELA_MAX_MEMORIA` (bytes, con sufijo K/M/G opcional; 0 = sin tope) o
/// 16 GiB.
pub fn max_memoria() -> u64 {
    let v = MAX_MEMORIA.load(Relaxed);
    if v != u64::MAX {
        return v;
    }
    let n = match entorno::var("MAX_MEMORIA").ok().and_then(|s| leer_bytes(&s)) {
        Some(0) => u64::MAX - 1,
        Some(n) => n,
        None => MAX_MEMORIA_DEFECTO,
    };
    MAX_MEMORIA.store(n, Relaxed);
    n
}

/// Fija el presupuesto de bytes vivos por ejecución (0 = sin tope).
pub fn fijar_max_memoria(bytes: u64) {
    MAX_MEMORIA.store(if bytes == 0 { u64::MAX - 1 } else { bytes.min(u64::MAX - 1) }, Relaxed);
}

/// Plazo por ejecución en milisegundos: `TESELA_PLAZO_MS` (0 o sin definir = sin plazo).
pub fn plazo_ms() -> u64 {
    let v = PLAZO_MS.load(Relaxed);
    if v != u64::MAX {
        return v;
    }
    let n = entorno::var("PLAZO_MS").ok().and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(0).min(u64::MAX - 1);
    PLAZO_MS.store(n, Relaxed);
    n
}

/// Fija el plazo por ejecución en milisegundos (0 = sin plazo).
pub fn fijar_plazo_ms(ms: u64) {
    PLAZO_MS.store(ms.min(u64::MAX - 1), Relaxed);
}

#[derive(Default)]
struct Estado {
    activo: Cell<bool>,
    limite: Cell<u64>,
    usados: Cell<u64>,
    /// Hay plazo o cancelación: solo entonces los puntos de control miran el reloj o la bandera.
    vigilar: Cell<bool>,
    plazo: Cell<Option<Instant>>,
    cancelar: std::cell::RefCell<Option<Arc<AtomicBool>>>,
    /// Memoria de trabajo del nodo en curso, que el ejecutor descuenta al terminarlo.
    trabajo: Cell<u64>,
    /// Máximo de `usados` desde que abrió la ejecución de afuera (lo contado contra lo real).
    pico: Cell<u64>,
    /// Ficha del nodo en curso (0 sin contexto): un búfer contado en él la lleva y, si se suelta antes de que el
    /// nodo termine, devuelve lo suyo (`devolver_bufer`). Única en el proceso: una ficha vieja o de otro hilo no
    /// coincide nunca.
    ficha: Cell<u64>,
}

static FICHAS: AtomicU64 = AtomicU64::new(1);

fn nueva_ficha() -> u64 {
    FICHAS.fetch_add(1, Relaxed)
}

thread_local! {
    static ESTADO: Estado = Estado::default();
}

/// Guarda de una ejecución. Al soltarse (también por error o pánico) devuelve el contador al valor con que entró y, si
/// era la de afuera, apaga el contexto.
pub struct Ejecucion {
    externa: bool,
    usados_al_entrar: u64,
    /// La memoria de trabajo y la ficha del nodo de afuera, que la anidada guarda y devuelve (antes la anidada
    /// soltaba el trabajo del nodo de afuera al terminar su primer nodo y lo dejaba contado para siempre al salir).
    trabajo_al_entrar: u64,
    ficha_al_entrar: u64,
}

impl Ejecucion {
    /// Abre el contexto con `limites`. Si ya hay uno abierto en este hilo (ejecución anidada), se comparte el de afuera.
    pub fn iniciar(limites: &Limites) -> Ejecucion {
        ESTADO.with(|e| {
            if e.activo.get() {
                let g = Ejecucion { externa: false, usados_al_entrar: e.usados.get(), trabajo_al_entrar: e.trabajo.replace(0), ficha_al_entrar: e.ficha.get() };
                e.ficha.set(nueva_ficha());
                return g;
            }
            e.activo.set(true);
            e.limite.set(limites.memoria.unwrap_or(u64::MAX));
            e.usados.set(0);
            e.pico.set(0);
            e.trabajo.set(0);
            e.ficha.set(nueva_ficha());
            let plazo = limites.plazo.and_then(|d| Instant::now().checked_add(d));
            e.plazo.set(plazo);
            e.vigilar.set(plazo.is_some() || limites.cancelar.is_some());
            *e.cancelar.borrow_mut() = limites.cancelar.clone();
            Ejecucion { externa: true, usados_al_entrar: 0, trabajo_al_entrar: 0, ficha_al_entrar: 0 }
        })
    }
}

impl Drop for Ejecucion {
    fn drop(&mut self) {
        ESTADO.with(|e| {
            e.usados.set(self.usados_al_entrar);
            e.trabajo.set(self.trabajo_al_entrar);
            e.ficha.set(self.ficha_al_entrar);
            if self.externa {
                e.activo.set(false);
                e.vigilar.set(false);
                e.plazo.set(None);
                e.cancelar.borrow_mut().take();
            }
        })
    }
}

/// Error de presupuesto agotado (memoria, plazo o cancelación).
fn agotado(m: String) -> ErrorMotor {
    ErrorMotor::Ejecucion(m)
}

/// Cuenta `bytes` nuevos vivos; error si pasan del presupuesto (y entonces no se cuentan). Sin contexto abierto, nada.
pub fn cargar(bytes: u64) -> Resultado<()> {
    ESTADO.with(|e| if e.activo.get() { cargar_en(e, bytes) } else { Ok(()) })
}

fn cargar_en(e: &Estado, bytes: u64) -> Resultado<()> {
    let u = e.usados.get().saturating_add(bytes);
    if u > e.limite.get() {
        return Err(agotado(format!(
            "presupuesto de memoria agotado: {} MiB vivos y se pedían {} MiB más (TESELA_MAX_MEMORIA = {} MiB)",
            e.usados.get() >> 20,
            bytes.div_ceil(1 << 20),
            e.limite.get() >> 20
        )));
    }
    e.usados.set(u);
    if u > e.pico.get() {
        e.pico.set(u);
    }
    Ok(())
}

/// Descuenta `bytes` que dejaron de estar vivos.
pub fn descargar(bytes: u64) {
    ESTADO.with(|e| {
        if e.activo.get() {
            e.usados.set(e.usados.get().saturating_sub(bytes));
        }
    })
}

/// Memoria de trabajo de una operación (vectores intermedios que no son tensores: índices de broadcast, valores sueltos):
/// cuenta como viva hasta que el ejecutor termina el nodo y llama a `soltar_trabajo`. Error, como `cargar`, si pasa del
/// presupuesto (la referencia pedía hasta 56 B por elemento fuera de TESELA_MAX_MEMORIA).
pub fn cargar_trabajo(bytes: u64) -> Resultado<()> {
    cargar(bytes)?;
    ESTADO.with(|e| {
        if e.activo.get() {
            e.trabajo.set(e.trabajo.get().saturating_add(bytes));
        }
    });
    Ok(())
}

/// Descuenta la memoria de trabajo del nodo que terminó. Los búferes contados en él que siguen vivos (sus salidas) ya
/// no devuelven nada al soltarse: quien los guarda los cuenta aparte (el ejecutor, con `cargar`).
pub fn soltar_trabajo() {
    let b = ESTADO.with(|e| {
        if e.activo.get() {
            e.ficha.set(nueva_ficha());
        }
        e.trabajo.replace(0)
    });
    if b > 0 {
        descargar(b);
    }
}

/// cuenta ANTES de reservarlo un búfer de `bytes` (un tensor, el scratch de un núcleo) como memoria de trabajo
/// del nodo en curso. Devuelve la ficha con que el búfer, si se suelta antes de que termine el nodo, devuelve lo suyo
/// (`devolver_bufer`); 0 = sin contexto, no se contó. Error, como `cargar`, si pasa del presupuesto.
#[inline]
pub fn cargar_bufer(bytes: u64) -> Resultado<u64> {
    ESTADO.with(|e| {
        if !e.activo.get() {
            return Ok(0);
        }
        cargar_en(e, bytes)?;
        e.trabajo.set(e.trabajo.get().saturating_add(bytes));
        Ok(e.ficha.get())
    })
}

/// Devuelve lo de un búfer contado con `cargar_bufer` si se suelta en el mismo nodo (misma ficha); si no, nada.
#[inline]
pub fn devolver_bufer(bytes: u64, ficha: u64) {
    if ficha == 0 {
        return;
    }
    let _ = ESTADO.try_with(|e| {
        if e.activo.get() && e.ficha.get() == ficha {
            e.trabajo.set(e.trabajo.get().saturating_sub(bytes));
            e.usados.set(e.usados.get().saturating_sub(bytes));
        }
    });
}

/// El tope de memoria de la ejecución en curso de este hilo (`None` sin contexto o sin tope).
pub fn tope_activo() -> Option<u64> {
    ESTADO.try_with(|e| (e.activo.get() && e.limite.get() != u64::MAX).then(|| e.limite.get())).ok().flatten()
}

/// Lo que queda del plazo de este hilo: `None` sin plazo, cero si ya venció.
pub fn restante() -> Option<Duration> {
    ESTADO.with(|e| e.plazo.get().map(|p| p.saturating_duration_since(Instant::now())))
}

/// La bandera de cancelación y el instante del plazo de este hilo, para los núcleos que reparten su trabajo entre
/// hilos que no ven este contexto.
pub fn corte() -> (Option<Arc<AtomicBool>>, Option<Instant>) {
    ESTADO.with(|e| if e.vigilar.get() { (e.cancelar.borrow().clone(), e.plazo.get()) } else { (None, None) })
}

/// Bytes vivos contados en la ejecución en curso de este hilo (0 sin contexto).
pub fn usados() -> u64 {
    ESTADO.with(|e| if e.activo.get() { e.usados.get() } else { 0 })
}

/// Máximo de bytes contados en la ejecución en curso de este hilo, o en la última que cerró (para medir lo contado
/// contra lo real).
pub fn pico() -> u64 {
    ESTADO.with(|e| e.pico.get())
}

/// Hay plazo o cancelación en este hilo. Los núcleos rápidos, que no tienen puntos de control, dejan entonces lo
/// desmesurado a la referencia, que sí los tiene; sin plazo siguen por la ruta rápida.
#[inline]
pub fn vigilado() -> bool {
    ESTADO.with(|e| e.vigilar.get())
}

/// Punto de control del plazo y la cancelación: error si el plazo venció o se pidió cancelar. Sin plazo ni bandera
/// cuesta una lectura del hilo.
#[inline]
pub fn comprobar() -> Resultado<()> {
    ESTADO.with(|e| if e.vigilar.get() { comprobar_lento(e) } else { Ok(()) })
}

#[cold]
fn comprobar_lento(e: &Estado) -> Resultado<()> {
    if let Some(c) = e.cancelar.borrow().as_ref()
        && c.load(Relaxed)
    {
        return Err(agotado("ejecución cancelada".into()));
    }
    if let Some(p) = e.plazo.get()
        && Instant::now() >= p
    {
        return Err(agotado("plazo vencido (TESELA_PLAZO_MS)".into()));
    }
    Ok(())
}

/// Corre `f` con un contexto abierto con `limites` (o dentro del que ya haya en este hilo).
pub fn con_limites<T>(limites: &Limites, f: impl FnOnce() -> T) -> T {
    let _g = Ejecucion::iniciar(limites);
    f()
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn sufijos_de_bytes() {
        assert_eq!(leer_bytes("4096"), Some(4096));
        assert_eq!(leer_bytes("8G"), Some(8 << 30));
        assert_eq!(leer_bytes(" 512m "), Some(512 << 20));
        assert_eq!(leer_bytes("3k"), Some(3072));
        assert_eq!(leer_bytes("x"), None);
        assert_eq!(leer_bytes("99999999999999999999G"), None);
    }

    #[test]
    fn cuenta_y_corta_en_el_tope() {
        let lim = Limites { memoria: Some(1000), plazo: None, cancelar: None };
        con_limites(&lim, || {
            assert!(cargar(600).is_ok());
            assert!(cargar(500).is_err(), "600 + 500 pasa de 1000");
            assert_eq!(usados(), 600, "lo rechazado no se cuenta");
            descargar(600);
            assert!(cargar(1000).is_ok());
            // anidada: comparte el contador y al salir lo devuelve a como estaba
            {
                let _g = Ejecucion::iniciar(&Limites::default());
                assert!(cargar(1).is_err());
                descargar(500);
                assert!(cargar(400).is_ok());
            }
            assert_eq!(usados(), 1000);
        });
        assert_eq!(usados(), 0);
        assert!(cargar(u64::MAX).is_ok(), "sin contexto no se cuenta");
    }

    #[test]
    fn plazo_y_cancelacion() {
        let lim = Limites { memoria: None, plazo: Some(Duration::from_millis(30)), cancelar: None };
        con_limites(&lim, || {
            assert!(comprobar().is_ok());
            std::thread::sleep(Duration::from_millis(40));
            assert!(comprobar().is_err());
        });
        assert!(comprobar().is_ok(), "al salir se apaga");
        let bandera = Arc::new(AtomicBool::new(false));
        let lim = Limites { memoria: None, plazo: None, cancelar: Some(bandera.clone()) };
        con_limites(&lim, || {
            assert!(comprobar().is_ok());
            bandera.store(true, Relaxed);
            assert!(comprobar().unwrap_err().to_string().contains("cancelada"));
        });
    }
}
