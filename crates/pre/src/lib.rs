//! Preprocesado de Legere (`legereocr/pre/`) en Rust, sin OpenCV. Cada primitiva reproduce el redondeo de OpenCV 4.11.
#![deny(unsafe_code)]

pub mod cv;
pub mod diag;
pub mod foto;
pub mod par;
pub mod recetas;
pub mod skew;

pub use recetas::{Informe, Opciones, corregir_pagina, escala_de_carga, procesar_imagen, procesar_imagen_con};
