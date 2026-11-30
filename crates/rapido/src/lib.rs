//! Rec de PP-OCR (SVTR con cuello y bloques SE) compilado y fundido: una línea por llamada, a su ancho exacto,
//! sin relleno, con un solo formato (NCHWc16) de punta a punta, epílogos fundidos en las convoluciones, núcleos SIMD
//! propios para el cuello (LayerNorm, atención, swish, softmax) y cero reservas en el camino caliente.
//!
//! Uso: `let plan = rapido::compilar(&bytes)?; let mut t = Trabajador::nuevo(&plan); plan.correr(&mut t, &x, w)?`.
//! El `Plan` es `Send + Sync` (se comparte); cada hilo trabajador tiene su `Trabajador` (scratch).
pub mod cache;
mod compilador;
pub mod lateral;
pub mod garantia;
pub mod kernels;
mod plan;

pub use cache::{Clave, Origen, carpeta_cache_por_defecto, compilar_con_cache, compilar_con_cache_y_clave};
pub use compilador::{InfoInt8, compilar, compilar_con, compilar_int8, precision_de_env};
pub use rutinas::Precision;
pub use plan::{ConfigProf, PROF_ANCHO_MIN, PROF_TESELA, PROF_ANCHO_POCOS, PROF_TRABAJADORES_MIN, PROF_TRABAJADORES_POCOS, Paso, Plan, Trabajador};

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn plan_es_send_sync() {
        fn requiere<T: Send + Sync>() {}
        requiere::<Plan>();
        requiere::<Trabajador>();
    }
}
