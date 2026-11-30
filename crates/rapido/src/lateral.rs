//! Archivo lateral de pesos INT8: pesos s8 por canal ya cuantizados fuera de línea (GPTQ) para las 1x1 y los MatMul
//! con peso de un .onnx, ligados a ese .onnx por su sha256. Sin él (o si no coincide) el rec se compila sin INT8.
//!
//! Formato (little-endian): magia `MOTORI8\0`, versión u32 (1), sha256 del .onnx (32 B), n u32; por capa: largo del
//! nombre u16, nombre UTF-8 (el del tensor de PESOS en el .onnx), cout u32, cin u32, `esc` f32[cout], `q` i8[cout*cin]
//! (filas = canal de salida; en un MatMul, el peso transpuesto). Se rechaza cualquier byte sobrante. Nunca entra en pánico:
//! cada lectura está acotada contra los bytes que quedan.
use std::collections::HashMap;

use sha2::{Digest, Sha256};

pub const MAGIA: &[u8; 8] = b"MOTORI8\0";
pub const VERSION: u32 = 1;
const MAX_CAPAS: usize = 4096;
const MAX_NOMBRE: usize = 512;
const MAX_DIM: usize = 1 << 16;
const MAX_BYTES_PESOS: usize = 1 << 28;

/// Pesos s8 `[cout][cin]` y escala por canal de salida de una capa.
#[derive(Debug, Clone, PartialEq)]
pub struct Capa8 {
    pub cout: usize,
    pub cin: usize,
    pub esc: Vec<f32>,
    pub q: Vec<i8>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Lateral {
    pub capas: HashMap<String, Capa8>,
}

pub fn sha256_de(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

struct Lector<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Lector<'a> {
    fn toma(&mut self, n: usize) -> Result<&'a [u8], String> {
        let fin = self.pos.checked_add(n).filter(|&f| f <= self.b.len()).ok_or("archivo lateral truncado")?;
        let s = &self.b[self.pos..fin];
        self.pos = fin;
        Ok(s)
    }
    fn u16(&mut self) -> Result<usize, String> {
        Ok(u16::from_le_bytes(self.toma(2)?.try_into().map_err(|_| "u16")?) as usize)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.toma(4)?.try_into().map_err(|_| "u32")?))
    }
}

impl Lateral {
    /// Serializa (para la herramienta de generación y las pruebas), ligado al sha256 del .onnx.
    pub fn a_bytes(&self, sha_onnx: &[u8; 32]) -> Vec<u8> {
        let mut o = Vec::new();
        o.extend_from_slice(MAGIA);
        o.extend_from_slice(&VERSION.to_le_bytes());
        o.extend_from_slice(sha_onnx);
        o.extend_from_slice(&(self.capas.len() as u32).to_le_bytes());
        let mut nombres: Vec<&String> = self.capas.keys().collect();
        nombres.sort();
        for n in nombres {
            let c = &self.capas[n];
            o.extend_from_slice(&(n.len() as u16).to_le_bytes());
            o.extend_from_slice(n.as_bytes());
            o.extend_from_slice(&(c.cout as u32).to_le_bytes());
            o.extend_from_slice(&(c.cin as u32).to_le_bytes());
            for e in &c.esc {
                o.extend_from_slice(&e.to_le_bytes());
            }
            o.extend(c.q.iter().map(|&v| v as u8));
        }
        o
    }

    /// Lee y valida el archivo lateral contra el sha256 del .onnx. `Err(motivo)` si falta algo, no coincide o está mal formado.
    pub fn leer(bytes: &[u8], sha_onnx: &[u8; 32]) -> Result<Lateral, String> {
        let mut l = Lector { b: bytes, pos: 0 };
        if l.toma(8)? != MAGIA {
            return Err("el archivo lateral no es de INT8 (magia)".into());
        }
        let v = l.u32()?;
        if v != VERSION {
            return Err(format!("versión {v} del archivo lateral no soportada"));
        }
        if l.toma(32)? != sha_onnx {
            return Err("el archivo lateral no corresponde a este .onnx (sha256 distinto)".into());
        }
        let n = l.u32()? as usize;
        if n > MAX_CAPAS {
            return Err(format!("demasiadas capas ({n})"));
        }
        let (mut capas, mut total) = (HashMap::new(), 0usize);
        for _ in 0..n {
            let ln = l.u16()?;
            if ln == 0 || ln > MAX_NOMBRE {
                return Err("nombre de capa fuera de límites".into());
            }
            let nombre = std::str::from_utf8(l.toma(ln)?).map_err(|_| "nombre de capa no es UTF-8")?.to_string();
            let (cout, cin) = (l.u32()? as usize, l.u32()? as usize);
            if cout == 0 || cin == 0 || cout > MAX_DIM || cin > MAX_DIM {
                return Err(format!("capa '{nombre}': dimensiones fuera de límites"));
            }
            total = total.saturating_add(cout * cin);
            if total > MAX_BYTES_PESOS {
                return Err("pesos del archivo lateral desmedidos".into());
            }
            let esc: Vec<f32> = l.toma(cout * 4)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            if esc.iter().any(|e| !e.is_finite() || *e <= 0.0) {
                return Err(format!("capa '{nombre}': escala no positiva o no finita"));
            }
            let q: Vec<i8> = l.toma(cout * cin)?.iter().map(|&b| b as i8).collect();
            if q.contains(&i8::MIN) {
                return Err(format!("capa '{nombre}': peso -128 (el esquema es simétrico, ±127)"));
            }
            if capas.insert(nombre.clone(), Capa8 { cout, cin, esc, q }).is_some() {
                return Err(format!("capa '{nombre}' repetida"));
            }
        }
        if l.pos != bytes.len() {
            return Err("bytes sobrantes al final del archivo lateral".into());
        }
        Ok(Lateral { capas })
    }
}

/// Ruta del archivo lateral de un modelo: la del .onnx con `.int8` añadido (`rec.onnx` -> `rec.onnx.int8`).
pub fn ruta_lateral(modelo: &std::path::Path) -> std::path::PathBuf {
    let mut s = modelo.as_os_str().to_os_string();
    s.push(".int8");
    s.into()
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn ejemplo() -> (Lateral, [u8; 32]) {
        let mut capas = HashMap::new();
        capas.insert("w.a".to_string(), Capa8 { cout: 2, cin: 3, esc: vec![0.5, 0.25], q: vec![1, -2, 3, 4, -5, 127] });
        (Lateral { capas }, sha256_de(b"modelo"))
    }

    #[test]
    fn ida_y_vuelta() {
        let (l, sha) = ejemplo();
        assert_eq!(Lateral::leer(&l.a_bytes(&sha), &sha).unwrap(), l);
    }

    #[test]
    fn rechaza_sha_distinto_truncado_y_basura() {
        let (l, sha) = ejemplo();
        let b = l.a_bytes(&sha);
        assert!(Lateral::leer(&b, &sha256_de(b"otro")).unwrap_err().contains("sha256"));
        for n in 0..b.len() {
            assert!(Lateral::leer(&b[..n], &sha).is_err(), "truncado a {n}");
        }
        let mut c = b.clone();
        c.push(0);
        assert!(Lateral::leer(&c, &sha).unwrap_err().contains("sobrantes"));
        let mut c = b.clone();
        c[0] ^= 1;
        assert!(Lateral::leer(&c, &sha).is_err());
        // escala negativa o NaN, peso -128
        let mut c = b.clone();
        let off = 8 + 4 + 32 + 4 + 2 + 3 + 4 + 4;
        c[off..off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(Lateral::leer(&c, &sha).is_err());
        let mut c = b.clone();
        let n = c.len();
        c[n - 1] = 0x80;
        assert!(Lateral::leer(&c, &sha).is_err());
        // basura: ningún prefijo ni mutación de un byte entra en pánico
        for i in 0..b.len() {
            let mut c = b.clone();
            c[i] = c[i].wrapping_add(0x55);
            let _ = Lateral::leer(&c, &sha);
        }
    }
}
