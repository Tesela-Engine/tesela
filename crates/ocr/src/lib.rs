//! Pre y posproceso de PP-OCR alrededor de los modelos, reproducidos de LegereOcr (Python/OpenCV/numpy).
//!
//! Sin dependencias: las primitivas de OpenCV que Legere usa (resize lineal, warpPerspective cúbico, dilate,
//! findContours, minAreaRect, fillPoly) se reimplementan aquí con el mismo redondeo de punto fijo.
#![forbid(unsafe_code)]

pub mod ctc;
pub mod cv;
pub mod det;
pub mod error;
pub mod imagen;
pub mod npy;
pub mod paralelo;
pub mod rec;

pub use error::Error;
pub use imagen::Imagen;
