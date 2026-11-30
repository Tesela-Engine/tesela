//! `-CETCOMPAT` solo en el `.exe`: no cambia ninguna instrucción. Va con guion porque Git bash convierte
//! `/CETCOMPAT` en una ruta. El `.pyd` no lo lleva: la pila sombra la decide el proceso anfitrión.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let msvc = std::env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|e| e == "msvc");
    if msvc {
        println!("cargo:rustc-link-arg-bins=-CETCOMPAT");
    }
}
