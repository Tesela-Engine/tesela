//! Regenera `crates/onnx/src/onnx_generado.rs` (el código de `prost-build` para `onnx.proto`), que antes generaba el
//! `build.rs` de `onnx` en cada compilación limpia ejecutando el `protoc` precompilado de `protoc-bin-vendored` (
//!). Uso, desde la raíz del repo: `cargo run --manifest-path herramientas/generar_onnx/Cargo.toml`.
use std::fmt::Write;
use std::path::Path;

use sha2::{Digest, Sha256};

fn main() {
    let onnx = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../crates/onnx");
    let proto = onnx.join("proto/onnx.proto");
    let tmp = std::env::temp_dir().join(format!("generar_onnx_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("carpeta temporal");
    prost_build::Config::new()
        .protoc_executable(protoc_bin_vendored::protoc_bin_path().expect("protoc vendorizado"))
        .out_dir(&tmp)
        .compile_protos(&[&proto], &[onnx.join("proto")])
        .expect("compilar onnx.proto");
    let codigo = std::fs::read_to_string(tmp.join("onnx.rs")).expect("onnx.rs generado");
    let _ = std::fs::remove_dir_all(&tmp);
    let sha = Sha256::digest(std::fs::read(&proto).expect("onnx.proto")).iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    });
    let salida = format!(
        "// Generado por prost-build 0.14.4 (protoc de protoc-bin-vendored 3.3.0) desde proto/onnx.proto. NO EDITAR:\n\
         // regenerar con `cargo run --manifest-path herramientas/generar_onnx/Cargo.toml`.\n\
         // sha256 de proto/onnx.proto: {sha}\n{codigo}"
    );
    std::fs::write(onnx.join("src/onnx_generado.rs"), salida).expect("escribir onnx_generado.rs");
    println!("onnx_generado.rs regenerado (onnx.proto {sha})");
}
