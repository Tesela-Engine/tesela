//! perfil del det por el camino real de la página: `n` páginas a la vez, un `Det` de 1 hilo cada una.
//! Uso: perfil_det_pagina <modelo> <f32|bf16> <paginas_a_la_vez> <alto> <ancho> <reps>
//! Por pagina: tramo por nodo (franjas), cola por etapa y por capa Conv. Reporta medianas entre páginas y repeticiones.
#![forbid(unsafe_code)]
use det::{ConfigDet, Det};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

fn med(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

struct Salida {
    tramo: Vec<(String, Vec<f64>)>,
    cola: Vec<(&'static str, Vec<f64>)>,
    capas: Vec<f64>,
    t_tramo: Vec<f64>,
    t_cola: Vec<f64>,
    total: Vec<f64>,
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let modelo = &a[1];
    let (n, h, w, reps): (usize, usize, usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap(), a[5].parse().unwrap(), a[6].parse().unwrap());
    let bf = a[2] == "bf16";
    let listo = AtomicUsize::new(0);
    let salidas: Vec<Salida> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..n)
            .map(|i| {
                let listo = &listo;
                sc.spawn(move || {
                    if n > 1 {
                        rutinas::fijar_hilo(i);
                    }
                    let mut cfg = ConfigDet::con_hilos(1);
                    if bf {
                        cfg.precision = rutinas::Precision::Bf16;
                    }
                    let mut det = Det::cargar(std::path::Path::new(modelo), h, w, cfg).expect("det");
                    let mut s = 1234567u64 + i as u64;
                    let mut x = vec![0.0f32; 3 * h * w];
                    for y in 0..h {
                        for xx in 0..w {
                            s ^= s << 13;
                            s ^= s >> 7;
                            s ^= s << 17;
                            let r = ((s >> 40) as f32 / (1u64 << 24) as f32) * 0.3;
                            let letra = ((y / 12) % 3 != 2) && ((xx / 7) % 5 < 3) && ((xx / 140) % 2 == 0);
                            let val = if letra { -1.6 + r } else { 2.0 + r * 0.2 };
                            for c in 0..3 {
                                x[c * h * w + y * w + xx] = val + 0.05 * c as f32;
                            }
                        }
                    }
                    let mut mapa = vec![0.0f32; h * w];
                    for _ in 0..4 {
                        det.ejecutar(&x, &mut mapa).unwrap();
                    }
                    let _ = (det.perfil_tramo(), det.perfil_cola(), det.perfil_capas());
                    listo.fetch_add(1, Ordering::AcqRel);
                    while listo.load(Ordering::Acquire) < n {
                        std::hint::spin_loop();
                    }
                    let mut o = Salida { tramo: vec![], cola: vec![], capas: vec![], t_tramo: vec![], t_cola: vec![], total: vec![] };
                    for _ in 0..reps {
                        let t0 = std::time::Instant::now();
                        det.ejecutar(&x, &mut mapa).unwrap();
                        o.total.push(t0.elapsed().as_secs_f64() * 1e3);
                        o.t_tramo.push(det.tiempos[0] * 1e3);
                        o.t_cola.push(det.tiempos[1] * 1e3);
                        for (k, (nom, t, _)) in det.perfil_tramo().into_iter().enumerate() {
                            if k >= o.tramo.len() {
                                o.tramo.push((nom, vec![]));
                            }
                            o.tramo[k].1.push(t * 1e3);
                        }
                        for (k, (nom, t)) in det.perfil_cola().into_iter().enumerate() {
                            if k >= o.cola.len() {
                                o.cola.push((nom, vec![]));
                            }
                            o.cola[k].1.push(t * 1e3);
                        }
                        o.capas.push(det.perfil_capas().iter().map(|e| e.1).sum::<f64>() * 1e3);
                    }
                    o
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut tot: Vec<f64> = salidas.iter().flat_map(|s| s.total.iter().copied()).collect();
    let total = med(&mut tot);
    let mut tt: Vec<f64> = salidas.iter().flat_map(|s| s.t_tramo.iter().copied()).collect();
    let mut tc: Vec<f64> = salidas.iter().flat_map(|s| s.t_cola.iter().copied()).collect();
    let (t_tramo, t_cola) = (med(&mut tt), med(&mut tc));
    println!("RES prec={} paginas={n} {h}x{w}: total {total:.3} ms = tramo {t_tramo:.3} + cola {t_cola:.3} (+resto {:.3})", a[2], total - t_tramo - t_cola);
    // tramo por nodo
    let mut por_tipo: BTreeMap<String, f64> = BTreeMap::new();
    let mut suma_tramo = 0.0;
    for k in 0..salidas[0].tramo.len() {
        let mut v: Vec<f64> = salidas.iter().flat_map(|s| s.tramo[k].1.iter().copied()).collect();
        let t = med(&mut v);
        let nom = &salidas[0].tramo[k].0;
        let tipo = nom.split(|c: char| c.is_ascii_digit() || c == '.' || c == '_').next().unwrap_or("").to_string();
        *por_tipo.entry(format!("tramo {tipo}")).or_default() += t;
        suma_tramo += t;
        println!("NODO {k} {nom} {t:.4}");
    }
    println!("tramo: suma nodos {suma_tramo:.3} ms contra tramo {t_tramo:.3}");
    let mut suma_cola = 0.0;
    for k in 0..salidas[0].cola.len() {
        let mut v: Vec<f64> = salidas.iter().flat_map(|s| s.cola[k].1.iter().copied()).collect();
        let t = med(&mut v);
        suma_cola += t;
        println!("COLA {} {t:.4}", salidas[0].cola[k].0);
    }
    let mut cv: Vec<f64> = salidas.iter().flat_map(|s| s.capas.iter().copied()).collect();
    let conv_cola = med(&mut cv);
    println!("cola: suma etapas {suma_cola:.3}, de ellas Conv (perfil_capas) {conv_cola:.3}, fuera de Conv {:.3}", suma_cola - conv_cola);
    for (k, v) in &por_tipo {
        println!("TIPO {k:<24} {v:.3} ms  {:.1} %", v / total * 100.0);
    }
    println!("TIPO cola Conv {conv_cola:.3} ms {:.1} %\nTIPO cola fuera de Conv {:.3} ms {:.1} %", conv_cola / total * 100.0, suma_cola - conv_cola, (suma_cola - conv_cola) / total * 100.0);
}
