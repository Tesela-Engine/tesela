//! Compuerta del rec: corre cada línea con el plan f32 y con el INT8 real (archivo lateral GPTQ; con `bf16` como 5.º argumento,
//! el candidato es bf16, para comparar)  y vuelca, por línea, T, el KL medio y por paso
//! el argmax y su probabilidad (de f32 y del candidato). El texto y el CER se calculan aparte, con un script de evaluación que no va en este repositorio.
//!
//! Uso: volcado_rec_f32_int8 <modelo.onnx> <entradas.bin> <salida.bin> <lateral.int8> [bf16]
//! entradas.bin = (u32 W, f32[3*48*W])*; salida.bin = por línea: u32 T, f32 kl, (u16 id, f32 p)[T] f32, (u16 id, f32 p)[T] bf16.
use std::io::{Read, Write};

fn max_idx(v: &[f32]) -> (usize, f32) {
    let mut m = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[m] {
            m = i;
        }
    }
    (m, v[m])
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("uso: volcado_rec_f32_int8 <modelo> <entradas.bin> <salida.bin> <lateral.int8> [bf16]");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&a[1]).expect("modelo");
    let p32 = rapido::compilar_con(&bytes, rapido::Precision::F32).expect("compila f32");
    let pbf = if a.get(5).map(String::as_str) == Some("bf16") {
        rapido::compilar_con(&bytes, rapido::Precision::Bf16).expect("compila bf16")
    } else {
        let lat = std::fs::read(&a[4]).ok();
        let (p, info) = rapido::compilar_int8(&bytes, lat.as_deref()).expect("compila int8");
        println!("{info:?}");
        assert!(info.motivo.is_none(), "INT8 no disponible: {:?}", info.motivo);
        p
    };
    let mut t32 = rapido::Trabajador::nuevo(&p32);
    let mut tbf = rapido::Trabajador::nuevo(&pbf);
    let mut fe = std::io::BufReader::new(std::fs::File::open(&a[2]).expect("entradas"));
    let mut fo = std::io::BufWriter::new(std::fs::File::create(&a[3]).expect("salida"));
    let mut n = 0usize;
    loop {
        let mut b4 = [0u8; 4];
        if fe.read_exact(&mut b4).is_err() {
            break;
        }
        let w = u32::from_le_bytes(b4) as usize;
        let mut buf = vec![0u8; 3 * 48 * w * 4];
        fe.read_exact(&mut buf).expect("entrada truncada");
        let x: Vec<f32> = buf.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let y0 = p32.correr(&mut t32, &x, w).expect("f32").to_vec();
        let y1 = pbf.correr(&mut tbf, &x, w).expect("bf16");
        let v = p32.clases();
        let t = y0.len() / v;
        assert_eq!(y1.len(), y0.len());
        let mut kl = 0.0f64;
        for k in 0..t {
            let (fa, fb) = (&y0[k * v..(k + 1) * v], &y1[k * v..(k + 1) * v]);
            for (p, q) in fa.iter().zip(fb) {
                let (p, q) = ((*p as f64).clamp(1e-9, 1.0), (*q as f64).clamp(1e-9, 1.0));
                kl += p * (p.ln() - q.ln());
            }
        }
        fo.write_all(&(t as u32).to_le_bytes()).unwrap();
        fo.write_all(&((kl / t.max(1) as f64) as f32).to_le_bytes()).unwrap();
        for y in [&y0[..], &y1[..]] {
            for k in 0..t {
                let (i, p) = max_idx(&y[k * v..(k + 1) * v]);
                fo.write_all(&(i as u16).to_le_bytes()).unwrap();
                fo.write_all(&p.to_le_bytes()).unwrap();
            }
        }
        n += 1;
    }
    println!("{n} líneas");
}
