//! tiempo por tipo de paso del plan del rec (el camino real de la página), con `nh` trabajadores de 1 hilo a la vez.
//!
//! Uso: perfil_rec_por_paso <modelo> <f32|bf16> <hilos> <ancho> <reps>
//! Cada trabajador corre `correr_perfil` `reps` veces; se reporta la mediana por paso entre todas las corridas y se agrupa por tipo.
use rapido::{ConfigProf, Precision, Trabajador};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

fn entrada(w: usize, s0: u64) -> Vec<f32> {
    let mut s = s0.wrapping_mul(0x9E3779B97F4A7C15) | 1;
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
    let bytes = std::fs::read(&a[1]).expect("modelo");
    let prec = if a[2] == "f32" { Precision::F32 } else { Precision::Bf16 };
    let (nh, w, reps): (usize, usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap(), a[5].parse().unwrap());
    let plan = rapido::compilar_con(&bytes, prec).unwrap().con_profundidad(ConfigProf::para_trabajadores(nh));
    let tramos = plan.tramos_profundos();
    let n = plan.n_pasos();
    let listo = AtomicUsize::new(0);
    let res: Vec<(Vec<Vec<f64>>, Vec<f64>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..nh)
            .map(|k| {
                let (plan, listo) = (&plan, &listo);
                sc.spawn(move || {
                    let x = entrada(w, 7 + k as u64);
                    let mut tr = Trabajador::nuevo(plan);
                    for _ in 0..10 {
                        plan.correr(&mut tr, &x, w).unwrap();
                    }
                    listo.fetch_add(1, Ordering::AcqRel);
                    while listo.load(Ordering::Acquire) < nh {
                        std::hint::spin_loop();
                    }
                    let mut m = vec![Vec::new(); n];
                    let mut tot = Vec::new();
                    for _ in 0..reps {
                        let t0 = std::time::Instant::now();
                        plan.correr_perfil(&mut tr, &x, w).unwrap();
                        tot.push(t0.elapsed().as_secs_f64());
                        for i in 0..n {
                            m[i].push(tr.perfil[i]);
                        }
                    }
                    (m, tot)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut por_tipo: BTreeMap<String, f64> = BTreeMap::new();
    let mut suma = 0.0;
    for i in 0..n {
        let mut v: Vec<f64> = res.iter().flat_map(|(m, _)| m[i].iter().copied()).collect();
        let t = mediana(&mut v) * 1e3;
        let nom = plan.nombre_paso(i);
        let en_tramo = tramos.iter().any(|&(d, _)| d == i);
        let tipo = if en_tramo { "tramo_profundo(dw+1x1)".to_string() } else if nom.starts_with("conv") { if nom.contains("1x1") { "conv 1x1".into() } else { "conv kxk".into() } } else if nom.starts_with("dw") { "dw".into() } else { nom.split(' ').next().unwrap().to_string() };
        *por_tipo.entry(tipo).or_default() += t;
        suma += t;
        println!("PASO {i} {nom} {t:.4} ms{}", if en_tramo { " [tramo]" } else { "" });
    }
    let mut tot: Vec<f64> = res.iter().flat_map(|(_, t)| t.iter().copied()).collect();
    let total = mediana(&mut tot) * 1e3;
    println!("RES prec={} hilos={nh} w={w}: total {total:.4} ms, suma pasos {suma:.4} ms (resto {:.4})", a[2], total - suma);
    for (k, v) in &por_tipo {
        println!("TIPO {k:<28} {v:.4} ms  {:.1} %", v / total * 100.0);
    }
}
