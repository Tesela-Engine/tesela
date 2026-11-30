//! Representación intermedia propia: grafo de nodos tipados, constantes, dimensiones simbólicas y pases.
#![forbid(unsafe_code)]

mod dim;
mod grafo;
mod op;
mod pases;

pub use dim::{Dim, InfoTensor, OpDim, forma_fija, formato_forma};
pub use grafo::{Grafo, Nodo, Valor, ValorId};
pub use op::*;
pub use pases::{Evaluador, conv1d_a_2d, plegar_constantes, quitar_constantes_sin_uso, quitar_identity};
