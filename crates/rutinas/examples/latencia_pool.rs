//! Latencia del pool: `en_paralelo(n, obra)` con obra vacía y con obra repartida, en bucle apretado y con trabajo serie entre llamadas.
use rutinas::pool::en_paralelo;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::time::Instant;

fn giro(us: f64) {
    let t = Instant::now();
    while t.elapsed().as_secs_f64() * 1e6 < us {
        std::hint::spin_loop();
    }
}

fn main() {
    let n: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(8);
    for _ in 0..2000 {
        en_paralelo(n, &|| {});
    }
    for &entre in &[0.0f64, 5.0, 20.0, 50.0, 200.0, 2000.0] {
        for &trozos in &[0usize, 64] {
            let reps = 4000;
            let mut v = Vec::new();
            for _ in 0..reps {
                giro(entre);
                let t = Instant::now();
                let sig = AtomicUsize::new(0);
                en_paralelo(n, &|| {
                    if trozos == 0 {
                        return;
                    }
                    while sig.fetch_add(1, Relaxed) < trozos {
                        std::hint::black_box(0);
                    }
                });
                v.push(t.elapsed().as_secs_f64() * 1e6);
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("n={n} entre={entre}us trozos={trozos}: mediana {:.2}us p90 {:.2}us p99 {:.2}us", v[reps / 2], v[reps * 9 / 10], v[reps * 99 / 100]);
        }
    }
}
