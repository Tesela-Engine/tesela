//! Reparto de unidades de trabajo independientes entre hilos (sin dependencias).
use std::sync::atomic::{AtomicUsize, Ordering};

/// Aplica `f` a cada elemento de `0..n` con `hilos` hilos y devuelve los resultados EN ORDEN.
/// El resultado no depende del número de hilos (cada unidad es independiente).
pub fn mapear<T: Send, F: Fn(usize) -> T + Sync>(n: usize, hilos: usize, f: F) -> Vec<T> {
    if hilos <= 1 || n <= 1 {
        return (0..n).map(&f).collect();
    }
    let siguiente = AtomicUsize::new(0);
    let mut partes: Vec<Vec<(usize, T)>> = Vec::new();
    std::thread::scope(|s| {
        let manejadores: Vec<_> = (0..hilos.min(n))
            .map(|_| {
                s.spawn(|| {
                    let mut propios = Vec::new();
                    loop {
                        let i = siguiente.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        propios.push((i, f(i)));
                    }
                    propios
                })
            })
            .collect();
        for m in manejadores {
            match m.join() {
                Ok(p) => partes.push(p),
                Err(e) => std::panic::resume_unwind(e),
            }
        }
    });
    let mut todos: Vec<(usize, T)> = partes.into_iter().flatten().collect();
    todos.sort_by_key(|p| p.0);
    todos.into_iter().map(|p| p.1).collect()
}
