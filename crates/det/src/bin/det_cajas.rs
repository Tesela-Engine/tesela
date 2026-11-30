//! Compuerta de cajas del det. Modos:
//!  `prep  DIR LIMITE`  : para cada `DIR/NNN.raw` (u8 BGR con cabecera h,w u32) escribe `NNN.x.bin` (tensor), `NNN.dim`,
//!                        `NNN.nuestro.bin` (mapa del det nativo, `--hilos`) y `NNN.nuestro.json` (cajas).
//!  `cajas DIR LIMITE SUF`: cajas desde `NNN.SUF.bin` (mapa de otro motor) a `NNN.SUF.json`.
//! Solo escribe números y cajas en carpetas de trabajo; nunca nombres ni contenido de documentos.
#![forbid(unsafe_code)]
use det::{ConfigDet, Det};
use ocr::det::{ParamsDet, cajas_desde_mapa, preprocesar};
use ocr::Imagen;
use std::collections::HashMap;
use std::path::Path;

fn leer_raw(p: &Path) -> Imagen {
    let b = std::fs::read(p).unwrap();
    let h = u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
    let w = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    Imagen::desde_datos(h, w, 3, b[8..].to_vec()).unwrap()
}

fn json_cajas(c: &[[[f32; 2]; 4]]) -> String {
    let v: Vec<String> = c.iter().map(|q| format!("[{}]", q.iter().map(|p| format!("[{:.3},{:.3}]", p[0], p[1])).collect::<Vec<_>>().join(","))).collect();
    format!("[{}]", v.join(","))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let modo = a[1].as_str();
    let dir = Path::new(&a[2]);
    let limite: usize = a[3].parse().unwrap();
    let hilos: usize = a.iter().position(|x| x == "--hilos").map(|i| a[i + 1].parse().unwrap()).unwrap_or(1);
    let modelo = entorno::carpeta_modelos().join("PP-OCRv6_tiny_det.onnx");
    let modelo = modelo.to_str().unwrap();
    let mut nombres: Vec<String> = std::fs::read_dir(dir).unwrap().filter_map(|e| e.ok()).filter_map(|e| e.file_name().to_str().and_then(|n| n.strip_suffix(".raw")).map(String::from)).collect();
    nombres.sort();
    let mut dets: HashMap<(usize, usize), Det> = HashMap::new();
    for n in &nombres {
        let img = leer_raw(&dir.join(format!("{n}.raw")));
        let ent = preprocesar(&img, limite).unwrap();
        if modo == "prep" {
            let bytes: Vec<u8> = ent.tensor.iter().flat_map(|f| f.to_le_bytes()).collect();
            std::fs::write(dir.join(format!("{n}.x.bin")), bytes).unwrap();
            std::fs::write(dir.join(format!("{n}.dim")), format!("{} {}", ent.alto, ent.ancho)).unwrap();
            let d = dets.entry((ent.alto, ent.ancho)).or_insert_with(|| Det::cargar(Path::new(modelo), ent.alto, ent.ancho, ConfigDet::con_hilos(hilos)).unwrap());
            let mut mapa = vec![0.0f32; ent.alto * ent.ancho];
            d.ejecutar(&ent.tensor, &mut mapa).unwrap();
            let bytes: Vec<u8> = mapa.iter().flat_map(|f| f.to_le_bytes()).collect();
            std::fs::write(dir.join(format!("{n}.nuestro.bin")), bytes).unwrap();
            let c = cajas_desde_mapa(&mapa, &ent, img.ancho, img.alto, &ParamsDet::V6_TINY).unwrap();
            std::fs::write(dir.join(format!("{n}.nuestro.json")), json_cajas(&c)).unwrap();
        } else {
            let suf = &a[4];
            let b = std::fs::read(dir.join(format!("{n}.{suf}.bin"))).unwrap();
            let mapa: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let c = cajas_desde_mapa(&mapa, &ent, img.ancho, img.alto, &ParamsDet::V6_TINY).unwrap();
            std::fs::write(dir.join(format!("{n}.{suf}.json")), json_cajas(&c)).unwrap();
        }
    }
    println!("{} páginas", nombres.len());
}
