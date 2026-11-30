//! Curva de escalado del rec contra el techo.
//!
//!   escala <modelo> <anchos.csv> <hilos> <fijar> <orden> <reparto> <reps> [lineas]
//! fijar:   libre | smt0 (hilo k al lógico 2k) | ccd (alterna CCD0/CCD1, un hilo por núcleo) | seguido (hilo k al lógico k)
//!          | par (hilo k a lógico k, k<12 en CCD0... = seguido) | lista:a,b,c
//! orden:   orig | lpt (la más larga primero) | corto (la más corta primero)
//! reparto: cola (contador atómico compartido) | estatico (línea i al hilo i % n, sin robo)
//! Cada repetición corre el mismo conjunto de líneas (anchos reales, deterministas) hasta terminarlas; imprime líneas/s.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[cfg(windows)]
unsafe extern "system" {
    fn GetCurrentThread() -> isize;
    fn SetThreadAffinityMask(h: isize, mask: usize) -> usize;
}

fn fijar_lp(lp: usize) {
    #[cfg(windows)]
    // SAFETY: kernel32 con el pseudo-manejador del hilo actual y una máscara de un bit.
    unsafe {
        SetThreadAffinityMask(GetCurrentThread(), 1usize << lp);
    }
    #[cfg(not(windows))]
    let _ = lp;
}

fn lp_de(modo: &str, k: usize) -> Option<usize> {
    match modo {
        "libre" => None,
        "smt0" => Some(2 * k),
        "seguido" => Some(k),
        "ccd" => Some(if k % 2 == 0 { 2 * (k / 2) } else { 12 + 2 * (k / 2) }),
        m if m.starts_with("lista:") => m[6..].split(',').nth(k).and_then(|s| s.parse().ok()),
        _ => None,
    }
}

fn entrada(w: usize) -> Vec<f32> {
    let mut s = 0x9E3779B97F4A7C15u64 | 1;
    (0..3 * 48 * w)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 8 {
        eprintln!("uso: escala <modelo> <anchos.csv> <hilos> <fijar> <orden> <reparto> <reps> [lineas]");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&a[1]).expect("modelo");
    let prec = rapido::precision_de_env().unwrap_or(rapido::Precision::F32);
    let plan = rapido::compilar_con(&bytes, prec).expect("compila");
    let todos: Vec<usize> = std::fs::read_to_string(&a[2]).unwrap().lines().skip(1).filter_map(|l| l.split(',').nth(1)?.parse().ok()).collect();
    let nh: usize = a[3].parse().unwrap();
    let (fijar, orden, reparto) = (a[4].as_str(), a[5].as_str(), a[6].as_str());
    let reps: usize = a[7].parse().unwrap();
    let nl: usize = a.get(8).and_then(|s| s.parse().ok()).unwrap_or((100 * nh).clamp(200, 2400));
    // conjunto determinista: líneas espaciadas de la lista real
    let mut anchos: Vec<usize> = (0..nl).map(|i| todos[(i * 7919) % todos.len()].max(8)).collect();
    match orden {
        "lpt" => anchos.sort_by(|x, y| y.cmp(x)),
        "corto" => anchos.sort(),
        _ => {}
    }
    let wmax = *anchos.iter().max().unwrap();
    let grande = entrada(wmax);
    let flops: f64 = anchos.iter().map(|&w| 4.26e6 * w as f64).sum();
    let bloque: usize = reparto.strip_prefix("bloque").and_then(|b| b.parse().ok()).unwrap_or(1);
    let mut trs: Vec<Vec<rapido::Trabajador>> = (0..nh).map(|_| (0..bloque).map(|_| rapido::Trabajador::nuevo(&plan)).collect()).collect();
    // hilos de ruido en otros procesadores lógicos. ESCALA_RUIDO="fma:12,14" (FMA puro, sin memoria) o "mem:12,14" (triad
    // de 3x64 MB) o "l3:..." (barrido de 24 MB). Miden si lo que frena a un hilo es el reloj/potencia o el sistema de memoria.
    let parar = std::sync::atomic::AtomicBool::new(false);
    let ruido: Vec<(String, usize)> = std::env::var("ESCALA_RUIDO")
        .ok()
        .and_then(|v| v.split_once(':').map(|(k, l)| (k.to_string(), l.to_string())))
        .map(|(k, l)| l.split(',').filter_map(|x| x.parse().ok()).map(|lp| (k.clone(), lp)).collect())
        .unwrap_or_default();
    let propio = std::env::var("ESCALA_PLAN_PROPIO").is_ok();
    // ESCALA_PERFIL=1: tiempo por paso (suma de todos los hilos y repeticiones), para ver qué pasos se inflan con N hilos.
    let perfilar = std::env::var("ESCALA_PERFIL").is_ok();
    let acum = std::sync::Mutex::new((vec![0f64; plan.n_pasos()], vec![0f64; plan.n_pasos()]));
    let planes: Vec<rapido::Plan> = if propio { (0..nh).map(|_| rapido::compilar_con(&bytes, prec).expect("compila")).collect() } else { Vec::new() };
    let reloj: std::sync::Mutex<Vec<f64>> = std::sync::Mutex::new(Vec::new());
    let mut tiempos = Vec::new();
    std::thread::scope(|ambito| {
    for (tipo, lp) in &ruido {
        let parar = &parar;
        ambito.spawn(move || {
            fijar_lp(*lp);
            match tipo.as_str() {
                "fma" => {
                    while !parar.load(Ordering::Relaxed) {
                        std::hint::black_box(rutinas::pico_fma_gflops());
                    }
                }
                "bf16" => {
                    // 1x1 bf16 240->240 sobre 8x16 px: todo en L2 (pesos 115 KB, activaciones 123 KB); mide potencia/reloj sin memoria
                    use rutinas::{Activacion, Buf64, ConvDensa, Formato, Geom, Params, tam_c16};
                    let (cin, cout, h, w) = (240usize, 240usize, 8usize, 16usize);
                    let g = Geom { cin, cout, kh: 1, kw: 1, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 };
                    let params = Params { pesos: (0..cout * cin).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.01).collect(), sesgo: Some(vec![0.0; cout]), escala: None, desplazamiento: None, activacion: Activacion::Relu, residual_antes: false };
                    let c = ConvDensa::nueva(g, Formato::Nchwc16, params).unwrap().con_bf16().unwrap();
                    let mut ent = Buf64::ceros(tam_c16(cin, h, w));
                    for (i, v) in ent.como_mut().iter_mut().enumerate() {
                        *v = ((i % 17) as f32 - 8.0) * 0.05;
                    }
                    let mut sal = Buf64::ceros(c.tam_salida(h, w).unwrap());
                    while !parar.load(Ordering::Relaxed) {
                        c.ejecutar(h, w, ent.como_ref(), sal.como_mut(), None).unwrap();
                    }
                }
                _ => {
                    let n = if tipo == "mem" { 64 << 18 } else { 24 << 18 };
                    let (mut a, b, c) = (vec![1.0f32; n], vec![2.0f32; n], vec![3.0f32; n]);
                    while !parar.load(Ordering::Relaxed) {
                        for i in 0..n {
                            a[i] = b[i] + 0.5 * c[i];
                        }
                        std::hint::black_box(&mut a);
                    }
                }
            }
        });
    }
    // ESCALA_RELOJ=lp: sonda de reloj (cadena dependiente mul+add = 4 ciclos por vuelta) en ese procesador lógico durante toda la medición.
    if let Some(lp) = std::env::var("ESCALA_RELOJ").ok().and_then(|v| v.parse::<usize>().ok()) {
        let (parar, reloj) = (&parar, &reloj);
        ambito.spawn(move || {
            fijar_lp(lp);
            while !parar.load(Ordering::Relaxed) {
                let t = Instant::now();
                let mut x = std::hint::black_box(1u64);
                for _ in 0..20_000_000u32 {
                    x = x.wrapping_mul(3).wrapping_add(1);
                }
                std::hint::black_box(x);
                reloj.lock().unwrap().push(4.0 * 20_000_000.0 / t.elapsed().as_secs_f64() / 1e9);
            }
        });
    }
    for r in 0..=reps {
        let sig = AtomicUsize::new(0);
        let listo = AtomicUsize::new(0);
        let t0 = std::sync::OnceLock::new();
        let dur = std::thread::scope(|sc| {
            let hs: Vec<_> = trs
                .iter_mut()
                .enumerate()
                .map(|(k, tr)| {
                    let acum = &acum;
                    let (plan, anchos, grande, sig, listo, t0) = (if propio { &planes[k] } else { &plan }, &anchos, &grande, &sig, &listo, &t0);
                    sc.spawn(move || {
                        if let Some(lp) = lp_de(fijar, k) {
                            fijar_lp(lp);
                        }
                        // calentar este hilo con una línea corta y esperar a todos
                        plan.correr(&mut tr[0], &grande[..3 * 48 * 64], 64).unwrap();
                        listo.fetch_add(1, Ordering::AcqRel);
                        while listo.load(Ordering::Acquire) < nh {
                            std::hint::spin_loop();
                        }
                        let _ = t0.get_or_init(Instant::now);
                        let mut sum = 0f32;
                        let mut local = (vec![0f64; plan.n_pasos()], vec![0f64; plan.n_pasos()]);
                        let mut paso = |i: usize| {
                            let w = anchos[i];
                            if perfilar {
                                let y = plan.correr_perfil(&mut tr[0], &grande[..3 * 48 * w], w).unwrap();
                                sum += y[0];
                                for (j, (t, f)) in tr[0].perfil.iter().zip(tr[0].flops.iter()).enumerate() {
                                    local.0[j] += t;
                                    local.1[j] += f;
                                }
                            } else {
                                let y = plan.correr(&mut tr[0], &grande[..3 * 48 * w], w).unwrap();
                                sum += y[0];
                            }
                        };
                        if reparto == "estatico" {
                            let mut i = k;
                            while i < anchos.len() {
                                paso(i);
                                i += nh;
                            }
                        } else if bloque > 1 {
                            loop {
                                let i0 = sig.fetch_add(bloque, Ordering::Relaxed);
                                if i0 >= anchos.len() {
                                    break;
                                }
                                let n = bloque.min(anchos.len() - i0);
                                let ws = &anchos[i0..i0 + n];
                                let xs: Vec<&[f32]> = ws.iter().map(|&w| &grande[..3 * 48 * w]).collect();
                                plan.correr_bloque(&mut tr[..n], &xs, ws).unwrap();
                                sum += tr[..n].iter().map(|t| t.salida_de(plan.clases())[0]).sum::<f32>();
                            }
                        } else {
                            loop {
                                let i = sig.fetch_add(1, Ordering::Relaxed);
                                if i >= anchos.len() {
                                    break;
                                }
                                paso(i);
                            }
                        }
                        std::hint::black_box(sum);
                        let fin = Instant::now();
                        if perfilar {
                            let mut g = acum.lock().unwrap();
                            for j in 0..local.0.len() {
                                g.0[j] += local.0[j];
                                g.1[j] += local.1[j];
                            }
                        }
                        fin
                    })
                })
                .collect();
            let fines: Vec<Instant> = hs.into_iter().map(|h| h.join().unwrap()).collect();
            let fin = fines.iter().max().unwrap();
            fin.duration_since(*t0.get().unwrap()).as_secs_f64()
        });
        if r > 0 {
            tiempos.push(dur);
        }
    }
    parar.store(true, Ordering::Relaxed);
    });
    if perfilar {
        let g = acum.lock().unwrap();
        let reps_tot = (reps + 1) as f64;
        for j in 0..plan.n_pasos() {
            println!("PASO {j} {} {:.4} {:.3}", plan.nombre_paso(j).replace(' ', "_"), g.0[j] / reps_tot * 1e3, g.1[j] / 1e9);
        }
    }
    {
        let mut v = reloj.lock().unwrap().clone();
        if !v.is_empty() {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("RELOJ_GHZ mediana {:.2} min {:.2} max {:.2} n {}", v[v.len() / 2], v[0], v[v.len() - 1], v.len());
        }
    }
    println!("TRAB_MB {:.2}", trs[0][0].bytes() as f64 / 1048576.0);
    tiempos.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let med = tiempos[tiempos.len() / 2];
    println!(
        "{{\"hilos\": {nh}, \"fijar\": \"{fijar}\", \"orden\": \"{orden}\", \"reparto\": \"{reparto}\", \"lineas\": {nl}, \"med_s\": {med:.4}, \"min_s\": {:.4}, \"lineas_por_s\": {:.1}, \"gflops\": {:.1}}}",
        tiempos[0],
        nl as f64 / med,
        flops / med / 1e9
    );
}
