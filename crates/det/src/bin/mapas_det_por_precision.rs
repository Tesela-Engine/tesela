//! Compuerta del det: para cada `ENT/NNN.x.bin` (f32 NCHW normalizado) y `NNN.dim` escribe en `SAL/NNN.<prec>.bin` el mapa
//! de cada precisión pedida (f32, bf16, int8). Las cajas y el F1 se calculan aparte, con un script de evaluación que no va en este repositorio.
//! Uso: mapas_det_por_precision <modelo.onnx> <ENT> <SAL> <hilos> <prec,prec,...>
#![forbid(unsafe_code)]
use det::{ConfigDet, Det};
use std::collections::HashMap;
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let modelo = Path::new(&a[1]);
    let (ent, sal) = (Path::new(&a[2]), Path::new(&a[3]));
    let hilos: usize = a[4].parse().unwrap();
    let precs: Vec<&str> = a[5].split(',').collect();
    std::fs::create_dir_all(sal).unwrap();
    let mut nombres: Vec<String> = std::fs::read_dir(ent).unwrap().filter_map(|e| e.ok()).filter_map(|e| e.file_name().to_str().and_then(|n| n.strip_suffix(".x.bin")).map(String::from)).collect();
    nombres.sort();
    let mut dets: HashMap<((usize, usize), String), Det> = HashMap::new();
    for n in &nombres {
        let dim = std::fs::read_to_string(ent.join(format!("{n}.dim"))).unwrap();
        let mut it = dim.split_whitespace().map(|s| s.parse::<usize>().unwrap());
        let (h, w) = (it.next().unwrap(), it.next().unwrap());
        let b = std::fs::read(ent.join(format!("{n}.x.bin"))).unwrap();
        let x: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        for p in &precs {
            let d = dets.entry(((h, w), p.to_string())).or_insert_with(|| {
                let mut c = ConfigDet::con_hilos(hilos);
                c.precision = match *p {
                    "bf16" => rutinas::Precision::Bf16,
                    "int8" => rutinas::Precision::Int8,
                    _ => rutinas::Precision::F32,
                };
                Det::cargar(modelo, h, w, c).unwrap()
            });
            let mut mapa = vec![0.0f32; h * w];
            d.ejecutar(&x, &mut mapa).unwrap();
            std::fs::write(sal.join(format!("{n}.{p}.bin")), mapa.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        }
    }
    println!("{} páginas", nombres.len());
}
