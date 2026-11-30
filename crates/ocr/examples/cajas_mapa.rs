//! Cajas del posproceso del det a partir de un mapa de probabilidad `.npy` (f32 o f64; el f64 se redondea a f32,
//! que es lo que ve el producto). Imprime una línea por caja, ya ordenada: `x0 y0 x1 y1 x2 y2 x3 y3`.
//! Uso: cargo run --release -p ocr --example cajas_mapa -- MAPA.npy [v6|v5]
#![forbid(unsafe_code)]
use ocr::det::{ParamsDet, cajas_desde_mapa, EntradaDet};
use ocr::npy;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let n = npy::leer(std::path::Path::new(a.first().expect("falta el mapa"))).expect("mapa .npy");
    let params = match a.get(1).map(String::as_str) {
        Some("v5") => ParamsDet::V5,
        _ => ParamsDet::V6_TINY,
    };
    let mapa: Vec<f32> = if n.tipo.ends_with("f8") { n.f64s().unwrap().iter().map(|&v| v as f32).collect() } else { n.f32s().unwrap() };
    let (alto, ancho) = (n.forma[n.forma.len() - 2], n.forma[n.forma.len() - 1]);
    let entrada = EntradaDet { tensor: vec![], alto, ancho, ratio_x: 1.0, ratio_y: 1.0 };
    for c in cajas_desde_mapa(&mapa, &entrada, ancho, alto, &params).expect("posproceso") {
        println!("{}", c.iter().flat_map(|p| p.iter()).map(|v| format!("{v:.4}")).collect::<Vec<_>>().join(" "));
    }
}
