//! Huella de las fuentes que deciden qué produce `compilar`: el caché en disco del plan la guarda en su cabecera y
//! descarta cualquier caché escrito por otra compilación del motor. La versión del paquete no basta: es la misma en todo
//! el desarrollo, y un cambio del compilador o del significado de un paso sin subir `FORMATO` daría por bueno un plan
//! viejo. No es criptográfica (la autenticidad la da el HMAC del caché): solo distingue compilaciones.
use std::path::{Path, PathBuf};

fn archivos(dir: &Path, salida: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            // los binarios de banco no cambian lo que produce el compilador
            if p.file_name().is_some_and(|n| n == "bin") {
                continue;
            }
            archivos(&p, salida);
        } else if matches!(p.extension().and_then(|x| x.to_str()), Some("rs" | "proto" | "toml")) {
            salida.push(p);
        }
    }
}

/// FNV-1a de 64 bits con dos semillas (128 bits en total).
fn fnv(h: &mut [u64; 2], bytes: &[u8]) {
    for &b in bytes {
        for (i, x) in h.iter_mut().enumerate() {
            *x = (*x ^ b as u64 ^ (i as u64 * 0x9E)).wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
}

fn main() {
    let raiz = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let crates = raiz.parent().map(Path::to_path_buf).unwrap_or_default();
    // rapido y todo lo que alimenta al compilador: lectura del ONNX, grafo, constructores de capas y tipos de error
    let fuentes = ["rapido/src", "rapido/Cargo.toml", "onnx/src", "onnx/proto", "onnx/Cargo.toml", "ir/src", "rutinas/src", "nucleo/src"];
    let mut lista = Vec::new();
    for f in fuentes {
        let p = crates.join(f);
        println!("cargo:rerun-if-changed={}", p.display());
        if p.is_dir() {
            archivos(&p, &mut lista);
        } else {
            lista.push(p);
        }
    }
    println!("cargo:rerun-if-changed=build.rs");
    lista.sort();
    let mut h = [0xCBF2_9CE4_8422_2325u64, 0x6C62_272E_07BB_0142];
    for p in &lista {
        let rel = p.strip_prefix(&crates).unwrap_or(p).to_string_lossy().replace('\\', "/");
        fnv(&mut h, rel.as_bytes());
        // fin de línea normalizado: un checkout con CRLF y otro con LF dan la misma huella
        let datos: Vec<u8> = std::fs::read(p).unwrap_or_default().into_iter().filter(|&b| b != b'\r').collect();
        fnv(&mut h, &(datos.len() as u64).to_le_bytes());
        fnv(&mut h, &datos);
    }
    println!("cargo:rustc-env=RAPIDO_HUELLA={:016x}{:016x}", h[0], h[1]);
}
