//! Escalado de una capa densa NCHWc16: `conv_par CIN COUT K S H W [reps]`; tiempo por hilos y GFLOP/s.
use rutinas::{Activacion, ConvDensa, Formato, Geom, Params, tam_c16};
use std::time::Instant;

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().unwrap()).collect();
    let (cin, cout, k, s, h, w) = (a[0], a[1], a[2], a[3], a[4], a[5]);
    let reps = a.get(6).copied().unwrap_or(3000);
    let p = (k - 1) / 2;
    let g = Geom { cin, cout, kh: k, kw: k, sh: s, sw: s, pt: p, pl: p, pb: p, pr: p };
    let mut x = 12345u32;
    let mut al = || {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        ((x >> 8) as f32 / 16777216.0) - 0.5
    };
    let pesos: Vec<f32> = (0..cout * cin * k * k).map(|_| al()).collect();
    let params = Params {
        pesos: Vec::new(),
        sesgo: None,
        escala: Some(vec![1.0; cout]),
        desplazamiento: Some(vec![0.1; cout]),
        activacion: Activacion::Swish,
        residual_antes: false,
    };
    if std::env::var("DW").is_ok() {
        // depthwise: cin == cout == canales
        let gp = Geom { cin, cout: cin, kh: k, kw: k, sh: s, sw: s, pt: p, pl: p, pb: p, pr: p };
        let pp = Params {
            pesos: (0..cin * k * k).map(|_| al()).collect(),
            sesgo: None,
            escala: Some(vec![1.0; cin]),
            desplazamiento: Some(vec![0.1; cin]),
            activacion: Activacion::Relu,
            residual_antes: false,
        };
        let dw = rutinas::Depthwise::nueva(gp, pp).unwrap();
        let (oh, ow) = dw.forma_salida(h, w).unwrap();
        let ent: Vec<f32> = (0..tam_c16(cin, h, w)).map(|_| al()).collect();
        let mut sal = vec![0f32; tam_c16(cin, oh, ow)];
        let flops = 2.0 * (oh * ow * cin * k * k) as f64;
        for hilos in [1usize, 2, 4, 8] {
            for _ in 0..200 {
                dw.ejecutar_par(h, w, &ent, &mut sal, None, hilos).unwrap();
            }
            let mut v = Vec::new();
            for _ in 0..reps {
                let t = Instant::now();
                dw.ejecutar_par(h, w, &ent, &mut sal, None, hilos).unwrap();
                v.push(t.elapsed().as_secs_f64() * 1e6);
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("dw hilos={hilos}: mediana {:.1} us  min {:.1} us  {:.0} GFLOP/s", v[reps / 2], v[0], flops / (v[reps / 2] * 1e3));
        }
        return;
    }
    let d = ConvDensa::nueva_desde_pesos(g, Formato::Nchwc16, &pesos, params).unwrap();
    let (oh, ow) = d.forma_salida(h, w).unwrap();
    let ent: Vec<f32> = (0..tam_c16(cin, h, w)).map(|_| al()).collect();
    let mut sal = vec![0f32; tam_c16(cout, oh, ow)];
    let flops = 2.0 * (oh * ow * cout * cin * k * k) as f64;
    // CADENA=L: L capas iguales seguidas (cin == cout, paso 1) con búferes alternos, como en una red; tiempo por capa
    if let Some(l) = std::env::var("CADENA").ok().and_then(|v| v.parse::<usize>().ok()) {
        assert!(cin == cout && s == 1);
        let mut otro = ent.clone();
        let mut uno = ent.clone();
        for hilos in [1usize, 8] {
            let mut v = Vec::new();
            for r in 0..(reps / l).max(50) {
                let t = Instant::now();
                for _ in 0..l / 2 {
                    d.ejecutar_par(h, w, &uno, &mut otro, None, hilos).unwrap();
                    d.ejecutar_par(h, w, &otro, &mut uno, None, hilos).unwrap();
                }
                if r >= 10 {
                    v.push(t.elapsed().as_secs_f64() * 1e6 / (l / 2 * 2) as f64);
                }
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let m = v.len();
            println!("cadena hilos={hilos}: por capa mediana {:.1} us  min {:.1} us  {:.0} GFLOP/s", v[m / 2], v[0], flops / (v[m / 2] * 1e3));
        }
        return;
    }
    for hilos in [1usize, 2, 4, 8] {
        for _ in 0..200 {
            d.ejecutar_par(h, w, &ent, &mut sal, None, hilos).unwrap();
        }
        let mut v = Vec::new();
        for _ in 0..reps {
            let t = Instant::now();
            d.ejecutar_par(h, w, &ent, &mut sal, None, hilos).unwrap();
            v.push(t.elapsed().as_secs_f64() * 1e6);
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("hilos={hilos}: mediana {:.1} us  min {:.1} us  {:.0} GFLOP/s", v[reps / 2], v[0], flops / (v[reps / 2] * 1e3));
    }
}
