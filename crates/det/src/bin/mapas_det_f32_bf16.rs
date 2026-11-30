//! Compuerta del det: para cada `DIR/NNN.x.bin` (tensor f32 NCHW normalizado) y `NNN.dim` (alto ancho) escribe el mapa
//! del det en f32 (`NNN.f32.bin`) y en bf16 (`NNN.bf16.bin`). Las cajas y el F1 se calculan aparte, con un script de evaluación que no va en este repositorio.
//! Uso: mapas_det_f32_bf16 <modelo.onnx> <DIR> [hilos]
#![forbid(unsafe_code)]
use det::{ConfigDet, Det};
use std::collections::HashMap;
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let modelo = Path::new(&a[1]);
    let dir = Path::new(&a[2]);
    let hilos: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
    let mut nombres: Vec<String> = std::fs::read_dir(dir).unwrap().filter_map(|e| e.ok()).filter_map(|e| e.file_name().to_str().and_then(|n| n.strip_suffix(".x.bin")).map(String::from)).collect();
    nombres.sort();
    let mut dets: HashMap<(usize, usize), (Det, Det)> = HashMap::new();
    for n in &nombres {
        let dim = std::fs::read_to_string(dir.join(format!("{n}.dim"))).unwrap();
        let mut it = dim.split_whitespace().map(|s| s.parse::<usize>().unwrap());
        let (h, w) = (it.next().unwrap(), it.next().unwrap());
        let b = std::fs::read(dir.join(format!("{n}.x.bin"))).unwrap();
        let x: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let (d32, dbf) = dets.entry((h, w)).or_insert_with(|| {
            let mut c32 = ConfigDet::con_hilos(hilos);
            c32.precision = rutinas::Precision::F32;
            let mut cbf = ConfigDet::con_hilos(hilos);
            cbf.precision = rutinas::Precision::Bf16;
            (Det::cargar(modelo, h, w, c32).unwrap(), Det::cargar(modelo, h, w, cbf).unwrap())
        });
        for (suf, d) in [("f32", d32), ("bf16", dbf)] {
            let mut mapa = vec![0.0f32; h * w];
            d.ejecutar(&x, &mut mapa).unwrap();
            std::fs::write(dir.join(format!("{n}.{suf}.bin")), mapa.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        }
    }
    println!("{} páginas", nombres.len());
}
