//! Entradas fabricadas a mano contra el decodificador de protobuf: pico de memoria de `onnx::cargar_bytes` con cada
//! una, junto a la cota previa de `onnx::estimar`, y lo mismo con los modelos reales (que deben seguir entrando).
use std::path::PathBuf;
use std::time::Instant;

use crate::asignador;

fn varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Campo `num` de longitud delimitada con `cuerpo`.
pub fn ld(num: u64, cuerpo: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(cuerpo.len() + 12);
    varint((num << 3) | 2, &mut v);
    varint(cuerpo.len() as u64, &mut v);
    v.extend_from_slice(cuerpo);
    v
}

pub fn repetir(trozo: &[u8], total: usize) -> Vec<u8> {
    trozo.iter().copied().cycle().take(total / trozo.len() * trozo.len()).collect()
}

pub fn casos(n: usize) -> Vec<(&'static str, Vec<u8>)> {
    vec![
        ("nodos vacíos", ld(7, &repetir(&[0x0A, 0x00], n))),
        ("atributos vacíos", ld(7, &ld(1, &repetir(&[0x2A, 0x00], n)))),
        ("entradas vacías de un nodo", ld(7, &ld(1, &repetir(&[0x0A, 0x00], n)))),
        ("int64_data empaquetado", ld(7, &ld(5, &ld(7, &vec![1u8; n])))),
        ("dims de un ValueInfo", ld(7, &ld(11, &ld(2, &ld(1, &ld(2, &repetir(&[0x0A, 0x00], n))))))),
        ("ints de atributo sin empaquetar", ld(7, &ld(1, &ld(5, &repetir(&[0x40, 0x01], n))))),
        ("inicializadores vacíos", ld(7, &repetir(&[0x2A, 0x00], n))),
    ]
}

pub fn correr() {
    let modelos = PathBuf::from(entorno::carpeta_modelos().to_string_lossy().into_owned());
    let mut entradas: Vec<(String, Vec<u8>)> = casos(8 << 20).into_iter().map(|(n, b)| (n.to_string(), b)).collect();
    for n in ["PP-OCRv6_tiny_det.onnx", "latin_PP-OCRv5_rec_mobile.onnx", "ch_PP-OCRv5_det_server.onnx", "slanext_wired.onnx"] {
        if let Ok(b) = std::fs::read(modelos.join(n)) {
            entradas.push((n.to_string(), b));
        }
    }
    let solo: Option<usize> = std::env::var("FUZZ_CASO").ok().and_then(|v| v.parse().ok());
    for (k, (nombre, b)) in entradas.into_iter().enumerate() {
        if solo.is_some_and(|s| s != k) {
            continue;
        }
        let est = onnx::estimar::estimar(&b).map(|c| c.bytes).unwrap_or(0);
        let base = asignador::reiniciar_pico();
        let t = Instant::now();
        let r = onnx::cargar_bytes(&b, &onnx::Limites::default());
        let pico = asignador::pico().saturating_sub(base);
        println!(
            "{nombre:<34} archivo {:>6.1} MiB  pico {:>8.1} MiB ({:>6.1}x)  cota {:>8.1} MiB  {:.2} s  {}",
            b.len() as f64 / 1048576.0,
            pico as f64 / 1048576.0,
            pico as f64 / b.len() as f64,
            est as f64 / 1048576.0,
            t.elapsed().as_secs_f64(),
            match r {
                Ok(_) => "aceptado".to_string(),
                Err(e) => format!("rechazado: {}", e.to_string().chars().take(80).collect::<String>()),
            }
        );
    }
}
