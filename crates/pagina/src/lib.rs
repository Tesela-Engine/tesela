//! OCR de página 100 % nativo: decodificar, detectar, cajas, recortes, reconocer y decodificar CTC, sin Python.
//!
//! Un planificador de trabajadores de 1 hilo (anclables con `TESELA_FIJAR`) sirve una sola cola donde las páginas y las
//! líneas son unidades de trabajo: el det de una página se solapa con el rec de otra..
#![forbid(unsafe_code)]

pub mod arranque;
pub mod cache;
pub mod cli;
pub mod decod;
pub mod espacios;
pub mod motor;
pub mod ori;
pub mod orden;
pub mod post;
pub mod recorte;
pub mod traza;
pub mod uvdoc;
pub mod vuelo;

pub use motor::{Config, Corte, Detalle, Entrada, InfoPre, Lienzo, Lineas, Modo, Motor, Resultado, ResultadoPagina, Tiempos, procesar};
