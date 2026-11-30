//! Compuerta de exactitud del rec rápido contra ONNX Runtime.
//!
//! Uso: compuerta <modelo.onnx> <dir con entradas.bin y salidas.bin> [max_lineas]
//! Formato: entradas.bin = (u32 W, f32[3*48*W])*, salidas.bin = (u32 T, u32 V, f32[T*V])*.
//! Imprime solo conteos y diferencias (nada del contenido de las líneas).
use std::io::Read;
use std::time::Instant;

fn leer_u32(r: &mut impl Read) -> Option<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

fn leer_f32s(r: &mut impl Read, n: usize) -> Option<Vec<f32>> {
    let mut b = vec![0u8; n * 4];
    r.read_exact(&mut b).ok()?;
    Some(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn argmax(v: &[f32]) -> usize {
    let mut m = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[m] {
            m = i;
        }
    }
    m
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("uso: compuerta <modelo.onnx> <dir> [max_lineas]");
        std::process::exit(2);
    }
    let maxl: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
    let bytes = std::fs::read(&a[1]).expect("modelo");
    let t0 = Instant::now();
    let plan = rapido::compilar(&bytes).unwrap_or_else(|e| {
        eprintln!("no compila: {e}");
        std::process::exit(1)
    });
    println!("compilado en {:.0} ms; pasos {}: {:?}", t0.elapsed().as_secs_f64() * 1e3, plan.n_pasos(), plan.conteo());
    let mut tr = rapido::Trabajador::nuevo(&plan);
    let mut fe = std::io::BufReader::new(std::fs::File::open(format!("{}/entradas.bin", a[2])).expect("entradas"));
    let mut fs = std::io::BufReader::new(std::fs::File::open(format!("{}/salidas.bin", a[2])).expect("salidas"));
    let (mut n, mut malas, mut pasos_total, mut pasos_malos) = (0usize, 0usize, 0usize, 0usize);
    let (mut max_dif, mut max_dif_linea) = (0.0f32, 0usize);
    let mut peor_margen = f32::MAX;
    let mut malas_idx = Vec::new();
    let mut t_total = 0.0f64;
    while n < maxl {
        let Some(w) = leer_u32(&mut fe) else { break };
        let w = w as usize;
        let x = leer_f32s(&mut fe, 3 * 48 * w).expect("entrada truncada");
        let t = leer_u32(&mut fs).expect("salida") as usize;
        let v = leer_u32(&mut fs).expect("salida") as usize;
        let r = leer_f32s(&mut fs, t * v).expect("salida truncada");
        let t1 = Instant::now();
        let y = match plan.correr(&mut tr, &x, w) {
            Ok(y) => y,
            Err(e) => {
                eprintln!("línea {n} (w={w}): {e}");
                malas += 1;
                malas_idx.push((n, w));
                n += 1;
                continue;
            }
        };
        t_total += t1.elapsed().as_secs_f64();
        let mut linea_mala = y.len() != r.len();
        if !linea_mala {
            for k in 0..t {
                let (fa, fb) = (&y[k * v..(k + 1) * v], &r[k * v..(k + 1) * v]);
                pasos_total += 1;
                if argmax(fa) != argmax(fb) {
                    pasos_malos += 1;
                    linea_mala = true;
                    // margen entre los dos mejores de ORT en ese paso
                    let mut o = fb.to_vec();
                    o.sort_by(|p, q| q.partial_cmp(p).unwrap());
                    peor_margen = peor_margen.min(o[0] - o[1]);
                }
                for (p, q) in fa.iter().zip(fb) {
                    let d = (p - q).abs();
                    if d > max_dif || d.is_nan() {
                        max_dif = d;
                        max_dif_linea = n;
                    }
                }
            }
        }
        if linea_mala {
            malas += 1;
            malas_idx.push((n, w));
        }
        n += 1;
    }
    println!("líneas {n}, con argmax distinto {malas}; pasos de tiempo {pasos_total}, distintos {pasos_malos}");
    println!("max |dp| = {max_dif:.3e} (línea {max_dif_linea}); menor margen top1-top2 de ORT en un paso distinto: {}", if pasos_malos > 0 { format!("{peor_margen:.3e}") } else { "-".into() });
    println!("tiempo medio por línea {:.3} ms", t_total / n.max(1) as f64 * 1e3);
    if !malas_idx.is_empty() {
        println!("primeras malas (índice, ancho): {:?}", &malas_idx[..malas_idx.len().min(10)]);
    }
    std::process::exit(if malas == 0 { 0 } else { 1 });
}
