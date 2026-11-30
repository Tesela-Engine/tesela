//! Velocidad del rec f32 / bf16 / INT8 en UN proceso, intercalados (ABC, ABC, ...) con la rotación del orden en cada ronda,
//! a 1 hilo fijado. Reporta mínimo y mediana de ms por línea por ancho y modo.
//!
//! Uso: velocidad_rec_f32_bf16_int8 <modelo.onnx> <lateral.int8> <cpu> <rondas> <reps> W...
use std::time::Instant;

#[cfg(windows)]
unsafe extern "system" {
    fn GetCurrentThread() -> isize;
    fn SetThreadAffinityMask(h: isize, mask: usize) -> usize;
}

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
    if a.len() < 7 {
        eprintln!("uso: velocidad_rec_f32_bf16_int8 <modelo> <lateral> <cpu> <rondas> <reps> W...");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&a[1]).expect("modelo");
    let lat = std::fs::read(&a[2]).ok();
    let cpu: usize = a[3].parse().unwrap();
    let (rondas, reps): (usize, usize) = (a[4].parse().unwrap(), a[5].parse().unwrap());
    #[cfg(windows)]
    // SAFETY: kernel32 con el pseudo-manejador del hilo actual y una máscara de un bit.
    unsafe {
        SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu);
    }
    let p32 = rapido::compilar_con(&bytes, rapido::Precision::F32).unwrap();
    let pbf = rapido::compilar_con(&bytes, rapido::Precision::Bf16).unwrap();
    let (p8, info) = rapido::compilar_int8(&bytes, lat.as_deref()).unwrap();
    println!("{info:?}");
    let planes = [("f32", &p32), ("bf16", &pbf), ("int8", &p8)];
    let mut trs: Vec<_> = planes.iter().map(|(_, p)| rapido::Trabajador::nuevo(p)).collect();
    for w in a[6..].iter().map(|s| s.parse::<usize>().unwrap()) {
        let x = entrada(w);
        let mut t: Vec<Vec<f64>> = vec![Vec::new(); 3];
        for r in 0..rondas {
            for k in 0..3 {
                let i = (r + k) % 3;
                for _ in 0..5 {
                    planes[i].1.correr(&mut trs[i], &x, w).unwrap();
                }
                for _ in 0..reps {
                    let t0 = Instant::now();
                    std::hint::black_box(planes[i].1.correr(&mut trs[i], &x, w).unwrap());
                    t[i].push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        let mut fila = format!("W={w:5}");
        let mut mins = [0.0f64; 3];
        for i in 0..3 {
            t[i].sort_by(|a, b| a.partial_cmp(b).unwrap());
            mins[i] = t[i][0];
            fila += &format!("  {} min {:7.3} med {:7.3}", planes[i].0, t[i][0], t[i][t[i].len() / 2]);
        }
        println!("{fila}  | min f32/bf16 {:.2}x  f32/int8 {:.2}x  bf16/int8 {:.2}x", mins[0] / mins[1], mins[0] / mins[2], mins[1] / mins[2]);
    }
}
