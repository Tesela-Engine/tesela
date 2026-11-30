use std::fmt;

#[derive(Debug)]
pub enum Error {
    Io(String),
    Formato(String),
    Limite(String),
    /// Una reserva que sale de la entrada no cupo: error de esa llamada, no aborto del proceso.
    SinMemoria(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(m) => write!(f, "error de E/S: {m}"),
            Error::Formato(m) => write!(f, "formato inválido: {m}"),
            Error::Limite(m) => write!(f, "límite superado: {m}"),
            Error::SinMemoria(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e.to_string())
    }
}
