//! Referencia escalar de las operaciones: simple, legible y sin `unsafe`. Es la vara contra la que se miden las
//! rutinas rápidas; no busca velocidad.
//!
//! Cada operación implementa [`Operacion`] (inferencia de formas simbólica y ejecución) y se busca en el
//! [`Registro`] por (dominio, tipo, opset), como en ONNX: se toma la versión más reciente cuya `desde` no pase
//! del opset del nodo.
#![forbid(unsafe_code)]

pub mod censo;
mod control;
mod conv;
mod elementales;
mod forma;
mod general;
mod general_esp;
mod general_forma;
mod general_red;
mod inferencia;
mod matmul;
mod pool;
mod reduccion;
mod registro;
mod resize;
mod util;

pub use control::{perfilar_subgrafos, volcar_perfil_subgrafos};
pub use inferencia::{evaluador, inferir_grafo};
pub use registro::{Constructor, Operacion, Registro, con_ampliacion};
pub(crate) use registro::{fusion_cuerpo, hook_cuerpos};
pub use registro::{FusionCuerpo, con_fusion_cuerpo};
pub use util::{dims_broadcast, forma_broadcast};
