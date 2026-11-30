//! Banco de velocidad del rec rápido.
//!
//!   banco <modelo> tiempo <cpu> <reps> W...        ms por línea (mediana, mínimo) a 1 hilo fijado a la CPU lógica <cpu>
//!   banco <modelo> perfil <cpu> <reps> W           tiempo por paso (mediana) y FLOP/s
//!   banco <modelo> hilos <n> <segundos> <anchos.csv|W,W,..>   líneas/s con n trabajadores de 1 hilo
//! Las entradas son sintéticas (pseudoaleatorias): el tiempo no depende de los valores.
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[cfg(windows)]
unsafe extern "system" {
    fn GetCurrentThread() -> isize;
    fn SetThreadAffinityMask(h: isize, mask: usize) -> usize;
}

fn fijar(cpu: usize) {
    #[cfg(windows)]
    // SAFETY: llamadas a kernel32 con el pseudo-manejador del hilo actual y una máscara de un bit.
    unsafe {
        SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu);
    }
    #[cfg(not(windows))]
    let _ = cpu;
}

fn entrada(w: usize, semilla: u64) -> Vec<f32> {
    let mut s = semilla.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    (0..3 * 48 * w)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn mediana(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("uso: banco <modelo> tiempo|perfil|hilos ...");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&a[1]).expect("modelo");
    // TESELA_PRECISION=f32|bf16|int8 (int8 usa el lateral de TESELA_INT8_LATERAL); TESELA_PREC=bf16 sigue valiendo
    let prec = rapido::precision_de_env().unwrap_or(if entorno::var("PREC").as_deref() == Ok("bf16") { rapido::Precision::Bf16 } else { rapido::Precision::F32 });
    let plan = Arc::new(rapido::compilar_con(&bytes, prec).expect("compila"));
    match a[2].as_str() {
        "tiempo" => {
            let cpu: usize = a[3].parse().unwrap();
            let reps: usize = a[4].parse().unwrap();
            fijar(cpu);
            let mut tr = rapido::Trabajador::nuevo(&plan);
            for w in a[5..].iter().map(|s| s.parse::<usize>().unwrap()) {
                let x = entrada(w, w as u64);
                for _ in 0..10 {
                    plan.correr(&mut tr, &x, w).unwrap();
                }
                let mut t: Vec<f64> = (0..reps)
                    .map(|_| {
                        let t0 = Instant::now();
                        std::hint::black_box(plan.correr(&mut tr, &x, w).unwrap());
                        t0.elapsed().as_secs_f64() * 1e3
                    })
                    .collect();
                let min = t.iter().cloned().fold(f64::MAX, f64::min);
                println!("{{\"w\": {w}, \"med_ms\": {:.4}, \"min_ms\": {min:.4}}}", mediana(&mut t));
            }
        }
        "perfil" => {
            let cpu: usize = a[3].parse().unwrap();
            let reps: usize = a[4].parse().unwrap();
            let w: usize = a[5].parse().unwrap();
            fijar(cpu);
            // TESELA_CARGA=n: n hilos más (CPU lógicas 2, 4, ... distintas de `cpu`) corren el mismo plan para medir el perfil bajo carga paralela
            let parar = Arc::new(AtomicBool::new(false));
            let carga: usize = entorno::var("CARGA").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            let hc: Vec<_> = (0..carga)
                .map(|k| {
                    let (plan, parar) = (plan.clone(), parar.clone());
                    std::thread::spawn(move || {
                        let cpu_k = (0..24).step_by(2).filter(|c| *c != cpu).nth(k).unwrap_or(0);
                        fijar(cpu_k);
                        let mut tr = rapido::Trabajador::nuevo(&plan);
                        let wc = 480;
                        let x = entrada(wc, 3 + k as u64);
                        while !parar.load(Ordering::Relaxed) {
                            std::hint::black_box(plan.correr(&mut tr, &x, wc).unwrap());
                        }
                    })
                })
                .collect();
            std::thread::sleep(Duration::from_millis(300));
            let mut tr = rapido::Trabajador::nuevo(&plan);
            let x = entrada(w, 7);
            for _ in 0..10 {
                plan.correr(&mut tr, &x, w).unwrap();
            }
            let n = plan.n_pasos();
            let mut m: Vec<Vec<f64>> = vec![Vec::new(); n];
            let mut tot = Vec::new();
            let mut flops = vec![0.0; n];
            for _ in 0..reps {
                let t0 = Instant::now();
                plan.correr_perfil(&mut tr, &x, w).unwrap();
                tot.push(t0.elapsed().as_secs_f64());
                for i in 0..n {
                    m[i].push(tr.perfil[i]);
                    flops[i] = tr.flops[i];
                }
            }
            for i in 0..n {
                println!("{{\"i\": {i}, \"paso\": \"{}\", \"us\": {:.2}, \"flop\": {:.0}}}", plan.nombre_paso(i), mediana(&mut m[i]) * 1e6, flops[i]);
            }
            println!("{{\"total_ms\": {:.4}}}", mediana(&mut tot) * 1e3);
            parar.store(true, Ordering::Relaxed);
            for h in hc {
                h.join().unwrap();
            }
        }
        "volcarbin" => {
            // volcarbin <entradas.bin> <salida.bin>: formato de la compuerta (u32 W, f32[3*48*W])* -> (u32 T, u32 V, f32[T*V])*
            let datos = std::fs::read(&a[3]).expect("entradas");
            let mut tr = rapido::Trabajador::nuevo(&plan);
            let (mut pos, mut fuera) = (0usize, Vec::new());
            while pos + 4 <= datos.len() {
                let w = u32::from_le_bytes(datos[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                let x: Vec<f32> = datos[pos..pos + 12 * 48 * w].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                pos += 12 * 48 * w;
                let y = plan.correr(&mut tr, &x, w).unwrap();
                let t = (((w + 1) / 2 + 1) / 2) / 2;
                let v = y.len() / t;
                fuera.extend_from_slice(&(t as u32).to_le_bytes());
                fuera.extend_from_slice(&(v as u32).to_le_bytes());
                for f in y.iter() {
                    fuera.extend_from_slice(&f.to_le_bytes());
                }
            }
            std::fs::write(&a[4], fuera).unwrap();
        }
        "hilos" => {
            let nh: usize = a[3].parse().unwrap();
            let seg: f64 = a[4].parse().unwrap();
            let anchos: Vec<usize> = if a[5].contains(',') || a[5].parse::<usize>().is_ok() {
                a[5].split(',').map(|s| s.parse().unwrap()).collect()
            } else {
                std::fs::read_to_string(&a[5]).unwrap().lines().skip(1).filter_map(|l| l.split(',').nth(1)?.parse().ok()).collect()
            };
            let anchos = Arc::new(anchos);
            let wmax = *anchos.iter().max().unwrap();
            let grande = Arc::new(entrada(wmax, 99));
            let sig = Arc::new(AtomicUsize::new(0));
            let alto = Arc::new(AtomicBool::new(false));
            let hechas = Arc::new(AtomicUsize::new(0));
            let inicio = Instant::now();
            let hs: Vec<_> = (0..nh)
                .map(|k| {
                    let (plan, anchos, grande, sig, alto, hechas) = (plan.clone(), anchos.clone(), grande.clone(), sig.clone(), alto.clone(), hechas.clone());
                    std::thread::spawn(move || {
                        fijar(2 * k);
                        let mut tr = rapido::Trabajador::nuevo(&plan);
                        plan.correr(&mut tr, &grande[..3 * 48 * wmax], wmax).unwrap();
                        while !alto.load(Ordering::Relaxed) {
                            let i = sig.fetch_add(1, Ordering::Relaxed) % anchos.len();
                            let w = anchos[i].max(8);
                            std::hint::black_box(plan.correr(&mut tr, &grande[..3 * 48 * w], w).unwrap());
                            hechas.fetch_add(1, Ordering::Relaxed);
                        }
                    })
                })
                .collect();
            std::thread::sleep(Duration::from_secs_f64(seg));
            alto.store(true, Ordering::Relaxed);
            let n0 = hechas.load(Ordering::Relaxed);
            let dt = inicio.elapsed().as_secs_f64();
            for h in hs {
                h.join().unwrap();
            }
            println!("{{\"hilos\": {nh}, \"lineas\": {n0}, \"segundos\": {dt:.2}, \"lineas_por_s\": {:.1}}}", n0 as f64 / dt);
        }
        _ => eprintln!("modo desconocido"),
    }
}
