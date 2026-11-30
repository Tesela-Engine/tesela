//! el rec con distintas ventanas de pasos en profundidad, intercaladas (A, B, A, B...) con la rotación del orden por ronda.
//! `nh` hilos, cada uno con su trabajador y `lineas` líneas de ancho `w` por ronda; mide la pared del conjunto y, con el perfil por
//! paso, el tiempo de los pasos 21..=37 (el "tramo" de la etapa 2) y de 13..=20.
//!
//! Uso: rec_ventanas_en_profundidad <modelo> <f32|bf16> <hilos> <ancho> <rondas> <lineas_por_hilo> <tesela> <config>...   (config: off = capa por capa; D-H = pasos D..H en profundidad)
use rapido::{ConfigProf, Plan, Precision, Trabajador};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

fn entrada(w: usize) -> Vec<f32> {
    let mut s = (w as u64).wrapping_mul(0x9E3779B97F4A7C15) | 1;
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
    if a.len() < 9 {
        eprintln!("uso: rec_ventanas_en_profundidad <modelo> <f32|bf16> <hilos> <ancho> <rondas> <lineas> <tesela> <config>...");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&a[1]).expect("modelo");
    let prec = if a[2] == "f32" { Precision::F32 } else { Precision::Bf16 };
    let (nh, w, rondas, lineas): (usize, usize, usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap(), a[5].parse().unwrap(), a[6].parse().unwrap());
    let tesela: usize = a[7].parse().unwrap();
    let cfgs: Vec<String> = a[8..].to_vec();
    let planes: Vec<Plan> = cfgs
        .iter()
        .map(|c| {
            let p = rapido::compilar_con(&bytes, prec).unwrap();
            if c == "off" {
                p.con_profundidad(ConfigProf { ancho_min: usize::MAX, tesela })
            } else {
                let (d, h) = c.split_once('-').unwrap();
                p.con_profundidad(ConfigProf { ancho_min: 0, tesela }).con_tramos(d.parse().unwrap(), h.parse().unwrap())
            }
        })
        .collect();
    for (c, p) in cfgs.iter().zip(&planes) {
        println!("config {c}: tramos {:?}", p.tramos_profundos());
    }
    let x = entrada(w);
    // verificación de bits entre configuraciones
    let ref_out: Vec<f32> = {
        let mut t = Trabajador::nuevo(&planes[0]);
        planes[0].correr(&mut t, &x, w).unwrap().to_vec()
    };
    for (i, p) in planes.iter().enumerate() {
        let mut t = Trabajador::nuevo(p);
        let o = p.correr(&mut t, &x, w).unwrap();
        assert!(o.iter().zip(&ref_out).all(|(p, q)| p.to_bits() == q.to_bits()), "config {} difiere", cfgs[i]);
    }
    // techo: FLOP útiles por línea / pico (bf16 655 GOP/s las convoluciones densas salvo el tallo, f32 328 el resto),
    // con 0.77 de reloj cuando hay varios núcleos ocupados; la memoria mínima (pesos 4 MB + activaciones) no es el límite.
    let techo_ms = {
        let mut t = Trabajador::nuevo(&planes[0]);
        planes[0].correr_perfil(&mut t, &x, w).unwrap();
        let (mut fb, mut f3) = (0.0, 0.0);
        for (i, f) in t.flops.iter().enumerate() {
            if i > 0 && planes[0].nombre_paso(i).starts_with("conv") && prec == Precision::Bf16 { fb += f } else { f3 += f }
        }
        println!("FLOP/linea: {:.3} GFLOP bf16 + {:.3} GFLOP f32", fb / 1e9, f3 / 1e9);
        (fb / 655e9 + f3 / 328e9) / if nh > 1 { 0.77 } else { 1.0 } * 1e3
    };
    let mut res: Vec<Vec<f64>> = vec![Vec::new(); cfgs.len()];
    let mut rta: Vec<Vec<f64>> = vec![Vec::new(); cfgs.len()];
    let mut rtb: Vec<Vec<f64>> = vec![Vec::new(); cfgs.len()];
    for r in 0..=rondas {
        for off in 0..cfgs.len() {
            let ci = (off + r) % cfgs.len();
            let plan = &planes[ci];
            let listo = AtomicUsize::new(0);
            let t0 = std::sync::OnceLock::new();
            let fines: Vec<(Instant, f64, f64)> = std::thread::scope(|sc| {
                let hs: Vec<_> = (0..nh)
                    .map(|_| {
                        let (x, listo, t0) = (&x, &listo, &t0);
                        sc.spawn(move || {
                            let mut tr = Trabajador::nuevo(plan);
                            plan.correr(&mut tr, x, w).unwrap();
                            listo.fetch_add(1, Ordering::AcqRel);
                            while listo.load(Ordering::Acquire) < nh {
                                std::hint::spin_loop();
                            }
                            let _ = t0.get_or_init(Instant::now);
                            let (mut ta, mut tb) = (0.0, 0.0);
                            for _ in 0..lineas {
                                plan.correr_perfil(&mut tr, x, w).unwrap();
                                ta += tr.perfil[13..21].iter().sum::<f64>();
                                tb += tr.perfil[21..38].iter().sum::<f64>();
                            }
                            (Instant::now(), ta, tb)
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let dur = fines.iter().map(|f| f.0).max().unwrap().duration_since(*t0.get().unwrap()).as_secs_f64();
            let (ta, tb) = (fines.iter().map(|f| f.1).sum::<f64>() / (nh * lineas) as f64 * 1e3, fines.iter().map(|f| f.2).sum::<f64>() / (nh * lineas) as f64 * 1e3);
            if r > 0 {
                res[ci].push(dur / lineas as f64 * 1e3);
                rta[ci].push(ta);
                rtb[ci].push(tb);
            }
        }
    }
    let med = |v: &Vec<f64>| {
        let mut s = v.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        s[s.len() / 2]
    };
    let base = med(&res[0]);
    for (i, c) in cfgs.iter().enumerate() {
        let m = med(&res[i]);
        println!("RES w={w} hilos={nh} cfg={c}: mediana {m:.3} ms/linea/hilo  ({:.1} lin/s total)  razon_vs_cfg0 {:.3}  techo {:.2} ms = {:.1} % del techo  min {:.3}  | pasos13-20 {:.3} ms (x{:.3})  pasos21-37 {:.3} ms (x{:.3})", nh as f64 * 1e3 / m, base / m, techo_ms, 100.0 * techo_ms / m, res[i].iter().cloned().fold(f64::MAX, f64::min), med(&rta[i]), med(&rta[0]) / med(&rta[i]), med(&rtb[i]), med(&rtb[0]) / med(&rtb[i]));
    }
}
