use std::fmt;

/// Error común a todos los crates del motor.
#[derive(Debug, Clone, PartialEq)]
pub enum ErrorMotor {
    /// Entrada externa mal formada o fuera de los límites (archivos, modelos).
    Entrada(String),
    /// Una característica válida pero aún no soportada.
    NoSoportado(String),
    /// Incoherencia de formas, tipos o atributos en el grafo.
    Grafo(String),
    /// Fallo durante la ejecución.
    Ejecucion(String),
    /// Error de entrada/salida.
    Io(String),
}

pub type Resultado<T> = Result<T, ErrorMotor>;

impl fmt::Display for ErrorMotor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ErrorMotor::Entrada(m) => write!(f, "entrada inválida: {m}"),
            ErrorMotor::NoSoportado(m) => write!(f, "no soportado: {m}"),
            ErrorMotor::Grafo(m) => write!(f, "grafo inválido: {m}"),
            ErrorMotor::Ejecucion(m) => write!(f, "error de ejecución: {m}"),
            ErrorMotor::Io(m) => write!(f, "error de E/S: {m}"),
        }
    }
}

impl std::error::Error for ErrorMotor {}

impl From<std::io::Error> for ErrorMotor {
    fn from(e: std::io::Error) -> Self {
        ErrorMotor::Io(e.to_string())
    }
}
