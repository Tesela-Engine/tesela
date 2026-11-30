//! sondas `rdtsc` por hilo y por tarea de `ConvDensa::ejecutar_par_con` (feature `sonda_tareas`; apagada no existe).
//! Cada llamada deja un registro: instante de entrada, de publicación, de cierre, y por participante (orden de llegada)
//! llegada, fin, ciclos en tareas, de ellos preparación de filas y bordes, espera entre tareas y número de tareas.
use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

pub const MAXP: usize = 16;

pub fn tsc() -> u64 {
    // SEGURIDAD: `rdtsc` no tiene precondiciones (solo lee el contador de ciclos).
    #[allow(unused_unsafe)]
    unsafe {
        core::arch::x86_64::_rdtsc()
    }
}

thread_local! {
    pub static PREP: Cell<u64> = const { Cell::new(0) };
    pub static BORDE: Cell<u64> = const { Cell::new(0) };
}

pub fn suma(c: &'static std::thread::LocalKey<Cell<u64>>, d: u64) {
    c.with(|x| x.set(x.get() + d));
}

pub fn toma(c: &'static std::thread::LocalKey<Cell<u64>>) -> u64 {
    c.with(|x| x.replace(0))
}

#[derive(Default)]
pub struct Slot {
    pub llegada: AtomicU64,
    pub fin: AtomicU64,
    pub tareas_c: AtomicU64,
    pub prep_c: AtomicU64,
    pub borde_c: AtomicU64,
    pub espera_c: AtomicU64,
    pub ntar: AtomicU64,
    pub conv_c: AtomicU64,
}

pub struct Llamada {
    pub a0: u64,
    pub t0: AtomicU64,
    pub sig: AtomicUsize,
    pub slots: [Slot; MAXP],
    pub geo: [u32; 12],
}

impl Llamada {
    pub fn nueva(a0: u64, geo: [u32; 12]) -> Self {
        Llamada { a0, t0: AtomicU64::new(0), sig: AtomicUsize::new(0), slots: std::array::from_fn(|_| Slot::default()), geo }
    }
    pub fn entrar(&self) -> usize {
        let i = self.sig.fetch_add(1, Relaxed).min(MAXP - 1);
        self.slots[i].llegada.store(tsc(), Relaxed);
        i
    }
}

pub struct Registro {
    pub a0: u64,
    pub t0: u64,
    pub t1: u64,
    pub geo: [u32; 12],
    pub p: Vec<[u64; 8]>,
}

static REGISTROS: Mutex<Vec<Registro>> = Mutex::new(Vec::new());

pub fn cerrar(l: &Llamada, t1: u64) {
    let n = l.sig.load(Relaxed).min(MAXP);
    let p = l.slots[..n]
        .iter()
        .map(|s| [s.llegada.load(Relaxed), s.fin.load(Relaxed), s.tareas_c.load(Relaxed), s.prep_c.load(Relaxed), s.borde_c.load(Relaxed), s.espera_c.load(Relaxed), s.ntar.load(Relaxed), s.conv_c.load(Relaxed)])
        .collect();
    if let Ok(mut v) = REGISTROS.lock() {
        v.push(Registro { a0: l.a0, t0: l.t0.load(Relaxed), t1, geo: l.geo, p });
    }
}

/// Ciclos de TSC por segundo (calibrado contra el reloj monotónico durante ~20 ms).
pub fn hz() -> f64 {
    let (c0, t0) = (tsc(), std::time::Instant::now());
    while t0.elapsed().as_millis() < 20 {}
    (tsc() - c0) as f64 / t0.elapsed().as_secs_f64()
}

/// Vuelca y vacía los registros como líneas JSON (tiempos en us desde `a0`).
pub fn volcar() -> String {
    let hz = hz();
    let us = |c: u64| c as f64 / hz * 1e6;
    let v = std::mem::take(&mut *REGISTROS.lock().unwrap());
    let mut s = String::new();
    for r in v {
        let ps: Vec<String> = r
            .p
            .iter()
            .map(|p| {
                format!(
                    "[{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{},{:.2}]",
                    us(p[0].saturating_sub(r.t0)),
                    us(p[1].saturating_sub(r.t0)),
                    us(p[2]),
                    us(p[3]),
                    us(p[4]),
                    us(p[5]),
                    p[6],
                    us(p[7])
                )
            })
            .collect();
        s.push_str(&format!(
            "{{\"geo\":{:?},\"pre\":{:.2},\"par\":{:.2},\"p\":[{}]}}\n",
            r.geo,
            us(r.t0.saturating_sub(r.a0)),
            us(r.t1.saturating_sub(r.t0)),
            ps.join(",")
        ));
    }
    s
}
