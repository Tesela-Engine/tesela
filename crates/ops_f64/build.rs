//! Genera las operaciones en doble precisión a partir del código de `ops_ref` (f32 → f64), de modo que el oráculo
//! nunca se desincroniza de la referencia. Se descartan las pruebas unitarias (son de f32).
use std::path::PathBuf;

const MODULOS: &[&str] = &["util", "conv", "elementales", "forma", "matmul", "pool", "reduccion", "resize", "general", "general_forma", "general_red", "general_esp", "control"];

fn main() {
    let origen = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../ops_ref/src");
    let mut salida = String::new();
    for m in MODULOS {
        let ruta = origen.join(format!("{m}.rs"));
        println!("cargo:rerun-if-changed={}", ruta.display());
        let texto = std::fs::read_to_string(&ruta).expect("fuente de ops_ref");
        let cuerpo = match texto.find("#[cfg(test)]") {
            Some(i) => &texto[..i],
            None => &texto,
        };
        let cuerpo = cuerpo.replace("Registro::referencia()", "crate::registro_f64()").replace("f32", "f64").replace("DType::F32", "DType::F64");
        // Los atributos del IR siguen siendo f32 (así vienen en el ONNX): se ensanchan donde se leen.
        let cuerpo = cuerpo
            .replace("(alfa * x + beta)", "((alfa as f64) * x + (beta as f64))")
            .replace("BatchNorm { epsilon }", "BatchNorm { epsilon: epsilon as f64 }")
            .replace("self.a.extrapolacion
", "self.a.extrapolacion as f64
");
        // Los comentarios `//!` de módulo no valen dentro de un `mod` en línea tras el primer ítem: se pasan a `//`.
        let cuerpo: String = cuerpo
            .lines()
            .map(|l| if let Some(r) = l.strip_prefix("//!") { format!("//{r}\n") } else { format!("{l}\n") })
            .collect();
        salida.push_str(&format!("pub(crate) mod {m} {{\n{cuerpo}}}\n"));
    }
    let destino = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("generado.rs");
    std::fs::write(destino, salida).unwrap();
    println!("cargo:rerun-if-changed=build.rs");
}
