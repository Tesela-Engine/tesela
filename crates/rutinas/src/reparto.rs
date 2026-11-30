//! Reparto de tareas con dueño estable: cada participante toma primero su trozo contiguo (el mismo hilo conserva su ranura de
//! una capa a la siguiente, y así lee datos que ya están en su caché) y después roba de los demás. Con
//! `TESELA_REPARTO_ESTATICO=0`, un solo contador: el `fetch_add` de siempre.
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::OnceLock;

const MAX: usize = 64;

fn estatico() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    *E.get_or_init(|| std::env::var("TESELA_REPARTO_ESTATICO").map_or(true, |v| v != "0"))
}

thread_local! {
    static PREF: Cell<usize> = const { Cell::new(usize::MAX) };
}

/// Un contador por línea de caché: juntos en una sola línea, los ocho hilos se la disputarían en cada reclamo.
#[repr(align(64))]
struct Cursor(AtomicUsize);

pub(crate) struct Reparto {
    n: usize,
    total: usize,
    cur: [Cursor; MAX],
    libres: AtomicU64,
}

impl Reparto {
    pub(crate) fn nuevo(total: usize, participantes: usize) -> Self {
        let n = if estatico() && total >= 2 { participantes.clamp(1, MAX) } else { 1 };
        Reparto {
            n,
            total,
            cur: std::array::from_fn(|s| Cursor(AtomicUsize::new(if s < n { s * total / n } else { 0 }))),
            libres: AtomicU64::new(if n >= 64 { u64::MAX } else { (1u64 << n) - 1 }),
        }
    }
    fn fin(&self, s: usize) -> usize {
        (s + 1) * self.total / self.n
    }
    pub(crate) fn participante(&self) -> Participante<'_> {
        let mi = if self.n == 1 {
            0
        } else {
            let pref = PREF.with(|p| p.get());
            let mut elegido = usize::MAX;
            if pref < self.n && self.libres.fetch_and(!(1u64 << pref), Relaxed) & (1u64 << pref) != 0 {
                elegido = pref;
            }
            while elegido == usize::MAX {
                let l = self.libres.load(Relaxed);
                if l == 0 {
                    elegido = pref.min(self.n - 1) % self.n; // más participantes que ranuras: comparte
                    break;
                }
                let b = l.trailing_zeros() as usize;
                if self.libres.fetch_and(!(1u64 << b), Relaxed) & (1u64 << b) != 0 {
                    elegido = b;
                }
            }
            PREF.with(|p| p.set(elegido));
            elegido
        };
        Participante { r: self, mi, agotadas: 0 }
    }
}

pub(crate) struct Participante<'a> {
    r: &'a Reparto,
    mi: usize,
    agotadas: u64,
}

impl Participante<'_> {
    /// Siguiente tarea (propia primero, luego robada); `None` cuando no queda ninguna.
    pub(crate) fn siguiente(&mut self) -> Option<usize> {
        let r = self.r;
        for k in 0..r.n {
            let s = (self.mi + k) % r.n;
            if self.agotadas & (1u64 << s) != 0 {
                continue;
            }
            let t = r.cur[s].0.fetch_add(1, Relaxed);
            if t < r.fin(s) {
                return Some(t);
            }
            self.agotadas |= 1u64 << s;
        }
        None
    }
}
