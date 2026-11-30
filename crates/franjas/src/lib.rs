//! Ejecución en profundidad por franjas horizontales del tramo de alta resolución del detector.
//!
//!. El tramo va del tallo hasta el depthwise de stride 8 anterior al segundo bloque SE.
#![forbid(unsafe_code)]

pub mod ejec;
pub mod pesos;
pub mod plan;
pub mod tramo;

pub use pesos::Pesos;
pub use tramo::{Config, Tramo};
