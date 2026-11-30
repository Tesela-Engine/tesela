//! Velocidad intercalada del det f32 contra bf16 en el mismo proceso: `velocidad_det_f32_bf16 <modelo> <alto> <ancho> <reps> [hilos]`.
//! Imprime mínimo y mediana por precisión (ms por página, un hilo por defecto). Entrada sintética (el tiempo no depende de los valores).
#![forbid(unsafe_code)]
use det::{ConfigDet, Det};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (h, w): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let reps: usize = a[4].parse().unwrap();
    let hilos: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
    let mut s = 1234567u64;
    let x: Vec<f32> = (0..3 * h * w)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let r = ((s >> 40) as f32 / (1u64 << 24) as f32) * 0.3;
            let (y, xx) = ((i / w) % h, i % w);
            if ((y / 12) % 3 != 2) && ((xx / 7) % 5 < 3) { -1.6 + r } else { 2.0 + r * 0.2 }
        })
        .collect();
    let mut dets: Vec<Det> = [rutinas::Precision::F32, rutinas::Precision::Bf16]
        .iter()
        .map(|p| {
            let mut c = ConfigDet::con_hilos(hilos);
            c.precision = *p;
            Det::cargar(std::path::Path::new(&a[1]), h, w, c).unwrap()
        })
        .collect();
    let mut m = vec![0.0f32; h * w];
    for d in dets.iter_mut() {
        for _ in 0..3 {
            d.ejecutar(&x, &mut m).unwrap();
        }
    }
    let mut t = [Vec::new(), Vec::new()];
    let mut parte = [(Vec::new(), Vec::new()), (Vec::new(), Vec::new())];
    for _ in 0..reps {
        for k in 0..2 {
            let t0 = Instant::now();
            dets[k].ejecutar(&x, &mut m).unwrap();
            t[k].push(t0.elapsed().as_secs_f64() * 1e3);
            parte[k].0.push(dets[k].tiempos[0] * 1e3);
            parte[k].1.push(dets[k].tiempos[1] * 1e3);
        }
    }
    let est = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (v[0], v[v.len() / 10])
    };
    for (k, n) in ["f32", "bf16"].iter().enumerate() {
        let (mn, md) = est(&mut t[k]);
        let (tm, _) = est(&mut parte[k].0);
        let (cm, _) = est(&mut parte[k].1);
        let (_, _) = (0, 0);
        println!("{{\"prec\":\"{n}\",\"h\":{h},\"w\":{w},\"hilos\":{hilos},\"min_ms\":{mn:.2},\"p10_ms\":{md:.2},\"min_tramo\":{tm:.2},\"min_cola\":{cm:.2}}}");
    }
}
