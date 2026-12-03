//! Línea de tiempo por llamada de `pool::en_paralelo` (feature `traza_pool`). Para cada escenario corre 1000 llamadas
//! seguidas y saca percentiles de cada tramo: despacho, `f` propio, cerrojo y espera de la guardia, y por ayudante (en
//! orden de reclamo) despertar, cerrojo de `reclamar`, inicio y fin de `f`.
//! `cargo run --release --example linea --features traza_pool -- [hilos] [llamadas]`
use rutinas::pool::{en_paralelo, traza};
use rutinas::{Activacion, ConvDensa, Formato, Geom, Params, tam_c16};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::time::Instant;

fn giro(us: f64) {
    let t = Instant::now();
    while t.elapsed().as_secs_f64() * 1e6 < us {
        std::hint::spin_loop();
    }
}

fn ghz() -> f64 {
    let (t, c) = (Instant::now(), traza::tsc());
    giro(50_000.0);
    (traza::tsc() - c) as f64 / t.elapsed().as_nanos() as f64
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn fila(nombre: &str, mut v: Vec<f64>) {
    let n = v.len();
    let p50 = pct(&mut v, 0.5);
    println!("  {nombre:34} n={n:5} p10 {:7.2} p50 {:7.2} p90 {:7.2} p99 {:7.2}", pct(&mut v, 0.1), p50, pct(&mut v, 0.9), pct(&mut v, 0.99));
}

fn analizar(regs: &[traza::Registro], ghz: f64) {
    let us = |a: u64, b: u64| (b as f64 - a as f64) / ghz / 1e3;
    let d = |r: &traza::Registro| r.dueno;
    fila("total (entrada -> fin guardia)", regs.iter().map(|r| us(d(r)[0], d(r)[5])).collect());
    fila("despacho (entrada -> aviso hecho)", regs.iter().map(|r| us(d(r)[0], d(r)[2])).collect());
    fila("  de ello cerrojo+push", regs.iter().map(|r| us(d(r)[0], d(r)[1])).collect());
    fila("  de ello generacion", regs.iter().map(|r| us(d(r)[1], d(r)[6])).collect());
    fila("  de ello aviso (dormidos+notify)", regs.iter().map(|r| us(d(r)[6], d(r)[2])).collect());
    println!("  llamadas con notify_all: {}", regs.iter().filter(|r| d(r)[7] == 1).count());
    fila("f propio (aviso -> fin f)", regs.iter().map(|r| us(d(r)[2], d(r)[3])).collect());
    fila("guardia: esperar cerrojo", regs.iter().map(|r| us(d(r)[3], d(r)[4])).collect());
    fila("guardia: esperar activos", regs.iter().map(|r| us(d(r)[4], d(r)[5])).collect());
    fila("cola (fin f propio -> fin guardia)", regs.iter().map(|r| us(d(r)[3], d(r)[5])).collect());
    let rec: Vec<f64> = regs.iter().map(|r| r.ayudantes.len() as f64).collect();
    let ay = regs.first().map(|r| r.ayudas).unwrap_or(0);
    println!("  ayudas pedidas {ay}; reclamados por llamada: media {:.2}", rec.iter().sum::<f64>() / rec.len().max(1) as f64);
    // ayudantes que terminan después del f propio del dueño y su f
    let mut tarde = Vec::new();
    let mut tarde_n = 0usize;
    let mut inicio_tras_dueno = 0usize;
    for r in regs {
        for e in &r.ayudantes {
            if e[3] > d(r)[3] {
                tarde_n += 1;
                tarde.push(us(d(r)[3], e[3]));
            }
            if e[2] > d(r)[3] {
                inicio_tras_dueno += 1;
            }
        }
    }
    println!("  ayudantes que terminan tras el dueño: {tarde_n} ({:.2}/llamada); que EMPIEZAN tras el fin del f del dueño: {inicio_tras_dueno}", tarde_n as f64 / regs.len() as f64);
    fila("  cuánto después del dueño terminan", tarde);
    let maxk = regs.iter().map(|r| r.ayudantes.len()).max().unwrap_or(0);
    for k in 0..maxk {
        let es: Vec<(&traza::Registro, &[u64; 5])> = regs.iter().filter_map(|r| r.ayudantes.get(k).map(|e| (r, e))).collect();
        let modos: [usize; 4] = std::array::from_fn(|m| es.iter().filter(|(_, e)| e[4] as usize == m).count());
        println!("  ayudante #{k}: {} llamadas; modo de llegada [otro trabajo, giro, cesión, condvar] = {:?}", es.len(), modos);
        let desp: Vec<f64> = es.iter().filter(|(_, e)| e[4] != 0).map(|(r, e)| us(d(r)[1], e[0])).collect();
        fila("    despertar (desde push)", desp);
        fila("    despertar -> cerrojo tomado", es.iter().filter(|(_, e)| e[4] != 0).map(|(_, e)| us(e[0], e[1])).collect());
        fila("    reclamo hecho (desde entrada)", es.iter().map(|(r, e)| us(d(r)[0], e[2])).collect());
        fila("    duración de f", es.iter().map(|(_, e)| us(e[2], e[3])).collect());
        fila("    fin de f - fin f dueño", es.iter().map(|(r, e)| us(d(r)[3], e[3])).collect());
    }
}

fn main() {
    let hilos: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(8);
    let llamadas: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(1000);
    let filtro = std::env::args().nth(3).unwrap_or_default();
    let g = ghz();
    println!("TSC {g:.3} GHz; hilos {hilos}; llamadas {llamadas}");
    // capa realista: 1x1 64->384 de 14x14 (MobileNetV2), 8 copias
    let mut x = 12345u32;
    let mut al = move || {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        ((x >> 8) as f32 / 16777216.0) - 0.5
    };
    let (cin, cout, h, w) = (64usize, 384usize, 14usize, 14usize);
    let geo = Geom { cin, cout, kh: 1, kw: 1, sh: 1, sw: 1, pt: 0, pl: 0, pb: 0, pr: 0 };
    let capas: Vec<ConvDensa> = (0..8)
        .map(|_| {
            let pesos: Vec<f32> = (0..cout * cin).map(|_| al()).collect();
            let params = Params { pesos: Vec::new(), sesgo: None, escala: Some(vec![1.0; cout]), desplazamiento: Some(vec![0.1; cout]), activacion: Activacion::Relu, residual_antes: false };
            ConvDensa::nueva_desde_pesos(geo, Formato::Nchwc16, &pesos, params).unwrap()
        })
        .collect();
    let ent: Vec<f32> = (0..tam_c16(cin, h, w)).map(|_| al()).collect();
    let mut sal = vec![0f32; tam_c16(cout, h, w)];

    for &entre in &[0.0f64, 20.0] {
        for esc in ["vacia", "64 trozos", "pw 64->384 14x14"] {
            let nombre = format!("{esc} | pausa {entre} us");
            if !filtro.is_empty() && !nombre.contains(&filtro) {
                continue;
            }
            let mut una = |i: usize| match esc {
                "vacia" => en_paralelo(hilos, &|| {}),
                "64 trozos" => {
                    let sig = AtomicUsize::new(0);
                    en_paralelo(hilos, &|| {
                        while sig.fetch_add(1, Relaxed) < 64 {
                            std::hint::black_box(0);
                        }
                    })
                }
                _ => capas[i % 8].ejecutar_par(h, w, &ent, &mut sal, None, hilos).unwrap(),
            };
            for i in 0..300 {
                giro(entre);
                una(i);
            }
            traza::tomar();
            let mut pared = Vec::new();
            for i in 0..llamadas {
                giro(entre);
                let t = Instant::now();
                una(i);
                pared.push(t.elapsed().as_secs_f64() * 1e6);
            }
            let regs = traza::tomar();
            println!("== {nombre}: {} registros", regs.len());
            fila("pared (fuera de en_paralelo)", pared);
            analizar(&regs, g);
        }
    }
}
