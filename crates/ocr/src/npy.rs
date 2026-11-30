//! Lector mínimo de `.npy` (versiones 1-3, little endian, orden C): lo justo para las pruebas de equivalencia.
use crate::Error;
use std::path::Path;

const TOPE_BYTES: u64 = 2 << 30;

pub struct Npy {
    pub forma: Vec<usize>,
    pub tipo: String,
    bytes: Vec<u8>,
}

pub fn leer(ruta: &Path) -> Result<Npy, Error> {
    let b = entorno::leer_acotado(ruta, TOPE_BYTES).map_err(|e| match e {
        entorno::ErrorLectura::Grande { bytes, .. } => Error::Limite(format!("{} pesa {bytes} bytes", ruta.display())),
        e => Error::Io(format!("{}: {e}", ruta.display())),
    })?;
    desde_bytes(b)
}

/// Igual que `leer`, desde los bytes del archivo ya en memoria.
pub fn desde_bytes(b: Vec<u8>) -> Result<Npy, Error> {
    if b.len() as u64 > TOPE_BYTES {
        return Err(Error::Limite(format!("el .npy pesa {} bytes", b.len())));
    }
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(Error::Formato("no es un .npy".into()));
    }
    let (inicio, largo) = match b[6] {
        1 => (10usize, u16::from_le_bytes([b[8], b[9]]) as usize),
        2 | 3 if b.len() >= 12 => (12usize, u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize),
        _ => return Err(Error::Formato("versión de .npy no soportada".into())),
    };
    let fin = inicio
        .checked_add(largo)
        .filter(|&f| f <= b.len())
        .ok_or_else(|| Error::Formato("cabecera truncada".into()))?;
    let cab = std::str::from_utf8(&b[inicio..fin]).map_err(|_| Error::Formato("cabecera no UTF-8".into()))?;
    if cab.contains("'fortran_order': True") {
        return Err(Error::Formato("orden Fortran no soportado".into()));
    }
    let tipo = campo(cab, "'descr': '", "'").ok_or_else(|| Error::Formato("sin descr".into()))?.to_string();
    let forma_txt = campo(cab, "'shape': (", ")").ok_or_else(|| Error::Formato("sin shape".into()))?;
    let mut forma = Vec::new();
    for t in forma_txt.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        forma.push(t.parse::<usize>().map_err(|_| Error::Formato("shape inválido".into()))?);
    }
    let tam = match tipo.trim_start_matches(['<', '|', '=']) {
        "u1" | "b1" | "i1" => 1,
        "i2" | "u2" => 2,
        "f4" | "i4" | "u4" => 4,
        "f8" | "i8" | "u8" => 8,
        _ => return Err(Error::Formato(format!("dtype {tipo} no soportado"))),
    };
    let n = forma
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| Error::Limite("shape".into()))?;
    let esperado = n.checked_mul(tam).ok_or_else(|| Error::Limite("shape".into()))?;
    if b.len() - fin != esperado {
        return Err(Error::Formato(format!("{} bytes de datos, se esperaban {esperado}", b.len() - fin)));
    }
    let mut b = b;
    b.drain(..fin);
    Ok(Npy { forma, tipo, bytes: b })
}

fn campo<'a>(cab: &'a str, ini: &str, fin: &str) -> Option<&'a str> {
    let a = cab.find(ini)? + ini.len();
    let b = cab[a..].find(fin)? + a;
    Some(&cab[a..b])
}

impl Npy {
    pub fn u8s(&self) -> Result<&[u8], Error> {
        if self.tipo.ends_with("u1") || self.tipo.ends_with("b1") {
            Ok(&self.bytes)
        } else {
            Err(Error::Formato(format!("se pidió u8 y es {}", self.tipo)))
        }
    }

    pub fn f32s(&self) -> Result<Vec<f32>, Error> {
        if !self.tipo.ends_with("f4") {
            return Err(Error::Formato(format!("se pidió f32 y es {}", self.tipo)));
        }
        Ok(self.bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    pub fn f64s(&self) -> Result<Vec<f64>, Error> {
        if !self.tipo.ends_with("f8") {
            return Err(Error::Formato(format!("se pidió f64 y es {}", self.tipo)));
        }
        Ok(self
            .bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect())
    }

    pub fn i32s(&self) -> Result<Vec<i32>, Error> {
        if !self.tipo.ends_with("i4") {
            return Err(Error::Formato(format!("se pidió i32 y es {}", self.tipo)));
        }
        Ok(self.bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// Imagen HWC u8 (o HW de un canal).
    pub fn imagen(&self) -> Result<crate::Imagen, Error> {
        let d = self.u8s()?;
        match self.forma.as_slice() {
            [h, w] => crate::Imagen::desde_datos(*h, *w, 1, d.to_vec()),
            [h, w, c] => crate::Imagen::desde_datos(*h, *w, *c, d.to_vec()),
            _ => Err(Error::Formato("forma de imagen".into())),
        }
    }
}
