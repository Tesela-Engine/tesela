//! intenta compilar con `rapido` cada modelo dado y dice si lo logra o el primer motivo por el que no.
//! Uso: compilar_modelos_rec MODELO.onnx...

fn main() {
    for ruta in std::env::args().skip(1) {
        let nombre = ruta.rsplit(['/', '\\']).next().unwrap_or(&ruta).to_string();
        let bytes = match std::fs::read(&ruta) {
            Ok(b) => b,
            Err(e) => {
                println!("{nombre}\tNO_LEE\t{e}");
                continue;
            }
        };
        match rapido::compilar(&bytes) {
            Ok(_) => println!("{nombre}\tCOMPILA\t"),
            Err(e) => println!("{nombre}\tNO_COMPILA\t{}", e.to_string().replace('\n', " ")),
        }
    }
}
