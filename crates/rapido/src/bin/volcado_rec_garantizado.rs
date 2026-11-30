//! volcado por paso para la "precisión con garantía". Por línea: u32 T y, por paso, f32 y bf16:
//! (u16 id, f32 p1, f32 p2 [segunda mayor], f32 maxd [máx |p_bf16 - p_f32| sobre todas las clases; solo en el bloque bf16]).
//! Uso: volcado_rec_garantizado <modelo.onnx> <entradas.bin> <salida.bin>   (entradas: (u32 W, f32[3*48*W])*)
use std::io::{Read, Write};

fn dos_mayores(v: &[f32]) -> (usize, f32, f32) {
    let (mut m, mut p2) = (0usize, f32::MIN);
    for i in 1..v.len() {
        if v[i] > v[m] {
            p2 = v[m];
            m = i;
        } else if v[i] > p2 {
            p2 = v[i];
        }
    }
    (m, v[m], p2)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("uso: volcado_rec_garantizado <modelo> <entradas.bin> <salida.bin>");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&a[1]).expect("modelo");
    let p32 = rapido::compilar_con(&bytes, rapido::Precision::F32).expect("f32");
    let pbf = rapido::compilar_con(&bytes, rapido::Precision::Bf16).expect("bf16");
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
        fo.write_all(&(t as u32).to_le_bytes()).unwrap();
        for k in 0..t {
            let (fa, fb) = (&y0[k * v..(k + 1) * v], &y1[k * v..(k + 1) * v]);
            let (i0, a0, b0) = dos_mayores(fa);
            let (i1, a1, b1) = dos_mayores(fb);
            let md = fa.iter().zip(fb).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
            fo.write_all(&(i0 as u16).to_le_bytes()).unwrap();
            for f in [a0, b0, 0.0] {
                fo.write_all(&f.to_le_bytes()).unwrap();
            }
            fo.write_all(&(i1 as u16).to_le_bytes()).unwrap();
            for f in [a1, b1, md] {
                fo.write_all(&f.to_le_bytes()).unwrap();
            }
        }
        n += 1;
    }
    println!("{n} líneas");
}
