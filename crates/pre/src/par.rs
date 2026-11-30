//! Reparto de filas entre hilos para las primitivas de `pre`.
//!
//! El número de hilos sale de `TESELA_PRE_HILOS` (por defecto 1: el motor ya corre un trabajador por núcleo). El resultado de
//! cada primitiva no depende del reparto: las franjas son de filas independientes o se combinan en un orden fijo.
use std::sync::atomic::{AtomicUsize, Ordering};

static HILOS: AtomicUsize = AtomicUsize::new(0);

/// Hilos que usan las primitivas (>= 1).
pub fn hilos() -> usize {
    let h = HILOS.load(Ordering::Relaxed);
    if h != 0 {
        return h;
    }
    let n = entorno::var("PRE_HILOS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).clamp(1, 64);
    HILOS.store(n, Ordering::Relaxed);
    n
}

/// Fija los hilos de las primitivas (el motor lo llama al arrancar según su número de trabajadores).
pub fn fijar_hilos(n: usize) {
    HILOS.store(n.clamp(1, 64), Ordering::Relaxed);
}

/// Parte `0..n` en hasta `hilos()` franjas contiguas de al menos `minimo` elementos y llama a `f(franja_idx, rango)` en paralelo
/// (la última en el hilo llamador). Devuelve los resultados en orden de franja.
pub fn franjas<R: Send>(n: usize, minimo: usize, f: impl Fn(usize, std::ops::Range<usize>) -> R + Sync) -> Vec<R> {
    let k = hilos().min(n / minimo.max(1)).max(1);
    if k == 1 {
        return vec![f(0, 0..n)];
    }
    let por = n.div_ceil(k);
    let rangos: Vec<std::ops::Range<usize>> = (0..k).map(|i| (i * por).min(n)..((i + 1) * por).min(n)).filter(|r| !r.is_empty()).collect();
    let f = &f;
    std::thread::scope(|s| {
        let mut hs = Vec::new();
        for (i, r) in rangos.iter().enumerate().skip(1) {
            let r = r.clone();
            hs.push(s.spawn(move || f(i, r)));
        }
        let mut res = vec![f(0, rangos[0].clone())];
        for h in hs {
            // el pánico de la franja sigue como está: su texto («sin memoria») es lo que distingue el error
            res.push(h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)));
        }
        res
    })
}

/// Como `franjas` pero sobre un búfer de salida de filas de `ancho` elementos: cada franja recibe su trozo mutable.
pub fn franjas_mut<T: Send>(sal: &mut [T], ancho: usize, minimo: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let filas = sal.len() / ancho.max(1);
    let k = hilos().min(filas / minimo.max(1)).max(1);
    if k == 1 {
        f(0, sal);
        return;
    }
    let por = filas.div_ceil(k);
    let f = &f;
    std::thread::scope(|s| {
        let mut trozos = sal.chunks_mut(por * ancho).enumerate();
        let primero = trozos.next();
        let hs: Vec<_> = trozos.map(|(i, t)| s.spawn(move || f(i * por, t))).collect();
        if let Some((i, t)) = primero {
            f(i * por, t);
        }
        // sin este `join`, `scope` cambia el pánico de la franja por «a scoped thread panicked» y se pierde «sin memoria»
        for h in hs {
            if let Err(p) = h.join() {
                std::panic::resume_unwind(p);
            }
        }
    });
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    fn texto(p: Box<dyn std::any::Any + Send>) -> String {
        rutinas::memoria::mensaje_de_panico(p.as_ref()).unwrap_or("").to_string()
    }

    /// una franja que no consigue memoria es un pánico con «sin memoria»; ese texto debe llegar intacto a quien lo
    /// atrapa (la página), también desde un hilo que no es el llamador. Antes llegaba «franja de pre» o, en `franjas_mut`,
    /// «a scoped thread panicked», y el error de memoria salía como un pánico cualquiera.
    #[test]
    fn el_panico_de_una_franja_conserva_su_texto() {
        fijar_hilos(3);
        let r = catch_unwind(|| franjas(300, 10, |i, _| if i == 2 { panic!("sin memoria para reservar 5 bytes") } else { i }));
        assert!(rutinas::memoria::es_sin_memoria(&texto(r.unwrap_err())));
        let mut sal = vec![0u8; 300];
        let r = catch_unwind(AssertUnwindSafe(|| {
            franjas_mut(&mut sal, 1, 10, |y0, _| {
                if y0 > 0 {
                    panic!("sin memoria para reservar 5 bytes");
                }
            })
        }));
        assert!(rutinas::memoria::es_sin_memoria(&texto(r.unwrap_err())));
    }
}
