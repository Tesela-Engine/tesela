//! costo y exactitud del modo garantizado sobre líneas reales (volcadas aparte con un script que no va en este repositorio).
//! Uso: banco_modo_garantizado <modelo> <entradas.bin> <cpu> <rondas> [tau delta]
//! Mide, a 1 hilo fijado y en rondas intercaladas (f32, bf16, garantizado, rotando el orden), el tiempo total del conjunto;
//! y verifica que el texto (ids CTC voraces colapsados) del garantizado coincide con f32 en todas las líneas.
use rapido::garantia::{Origen, PlanGarantizado, Umbrales};
use std::io::Read;
use std::time::Instant;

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

fn ids(y: &[f32], v: usize) -> Vec<u16> {
    let (mut prev, mut out) = (0usize, Vec::new());
    for p in y.chunks_exact(v) {
        let mut m = 0;
        for i in 1..v {
            if p[i] > p[m] {
                m = i;
            }
        }
        if m != prev && m != 0 {
            out.push(m as u16);
        }
        prev = m;
    }
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("modelo");
    let cpu: usize = a[3].parse().unwrap();
    let rondas: usize = a[4].parse().unwrap();
    let mut u = Umbrales::default();
    if a.len() >= 7 {
        u.tau = a[5].parse().unwrap();
        u.delta = a[6].parse().unwrap();
    }
    let mut fe = std::io::BufReader::new(std::fs::File::open(&a[2]).expect("entradas"));
    let mut lineas: Vec<(usize, Vec<f32>)> = Vec::new();
    loop {
        let mut b4 = [0u8; 4];
        if fe.read_exact(&mut b4).is_err() {
            break;
        }
        let w = u32::from_le_bytes(b4) as usize;
        let mut buf = vec![0u8; 3 * 48 * w * 4];
        fe.read_exact(&mut buf).expect("truncada");
        lineas.push((w, buf.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()));
    }
    fijar(cpu);
    let pg = PlanGarantizado::compilar(&bytes, u).expect("compila");
    let mut tr = pg.trabajador();
    let mut t32 = rapido::Trabajador::nuevo(&pg.f32);
    let mut tbf = rapido::Trabajador::nuevo(&pg.bf16);
    let v = pg.clases();
    // Exactitud
    let (mut rep, mut dif_g, mut dif_bf) = (0usize, 0usize, 0usize);
    for (w, x) in &lineas {
        let r32 = ids(pg.f32.correr(&mut t32, x, *w).unwrap(), v);
        dif_bf += (ids(pg.bf16.correr(&mut tbf, x, *w).unwrap(), v) != r32) as usize;
        let (y, o) = pg.correr(&mut tr, x, *w).unwrap();
        rep += (o == Origen::RepetidaF32) as usize;
        dif_g += (ids(y, v) != r32) as usize;
    }
    println!("{{\"lineas\": {}, \"tau\": {}, \"delta\": {}, \"repetidas\": {rep}, \"rep_pct\": {:.2}, \"texto_dif_bf16_solo\": {dif_bf}, \"texto_dif_garantizado\": {dif_g}}}",
        lineas.len(), u.tau, u.delta, 100.0 * rep as f64 / lineas.len() as f64);
    // Tiempos
    let mut tiempos = [Vec::new(), Vec::new(), Vec::new()]; // f32, bf16, garantizado (s por conjunto)
    for ronda in 0..rondas {
        for k in 0..3 {
            let modo = (k + ronda) % 3;
            let t0 = Instant::now();
            for (w, x) in &lineas {
                match modo {
                    0 => { std::hint::black_box(pg.f32.correr(&mut t32, x, *w).unwrap()); }
                    1 => { std::hint::black_box(pg.bf16.correr(&mut tbf, x, *w).unwrap()); }
                    _ => { std::hint::black_box(pg.correr(&mut tr, x, *w).unwrap()); }
                }
            }
            tiempos[modo].push(t0.elapsed().as_secs_f64());
        }
    }
    let med = |v: &Vec<f64>| { let mut s = v.clone(); s.sort_by(|a, b| a.partial_cmp(b).unwrap()); s[s.len() / 2] };
    let mn = |v: &Vec<f64>| v.iter().cloned().fold(f64::MAX, f64::min);
    let (m32, mbf, mg) = (med(&tiempos[0]), med(&tiempos[1]), med(&tiempos[2]));
    let r = rep as f64 / lineas.len() as f64;
    println!("{{\"med_s\": {{\"f32\": {m32:.3}, \"bf16\": {mbf:.3}, \"garantizado\": {mg:.3}}}, \"min_s\": {{\"f32\": {:.3}, \"bf16\": {:.3}, \"garantizado\": {:.3}}}, \"acel_bf16\": {:.3}, \"acel_garantizado_medida\": {:.3}, \"acel_formula\": {:.3}}}",
        mn(&tiempos[0]), mn(&tiempos[1]), mn(&tiempos[2]), m32 / mbf, m32 / mg, m32 / (mbf + r * m32));
    println!("{{\"rondas_s\": {:?}}}", tiempos);
}
