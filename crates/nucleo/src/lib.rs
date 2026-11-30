//! Núcleo de Tesela (el motor): tensores, tipos de dato, disposición en memoria y errores.
#![forbid(unsafe_code)]

pub mod archivo;
mod error;
pub mod presupuesto;
mod tensor;

pub use error::{ErrorMotor, Resultado};
pub use tensor::{
    DType, FRACCION_RESERVA, Huella, Layout, Tensor, bytes_reserva_tensores, comprobar_forma, recortar_reserva_tensores, elementos, fijar_max_elementos, fijar_tope_reserva_tensores, max_elementos, strides_contiguos,
    vaciar_reserva_tensores,
};
