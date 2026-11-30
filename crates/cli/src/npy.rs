//! Lector y escritor mínimo de `.npy` (versiones 1 a 3, little-endian, f32 e i64, orden C).

use std::path::Path;

use nucleo::{DType, ErrorMotor, Resultado, Tensor};

const MAX_ENCABEZADO: usize = 4096;
const MAX_BYTES: u64 = 4 << 30;

fn entrada(m: impl Into<String>) -> ErrorMotor {
    ErrorMotor::Entrada(m.into())
}

pub fn leer(ruta: &Path) -> Resultado<Tensor> {
    let b = entorno::leer_acotado(ruta, MAX_BYTES).map_err(|e| match e {
        entorno::ErrorLectura::Io(e) => ErrorMotor::from(e),
        entorno::ErrorLectura::Grande { bytes, tope } => entrada(format!("{} pesa {bytes} bytes (límite {tope})", ruta.display())),
        e => entrada(format!("{}: {e}", ruta.display())),
    })?;
    decodificar(&b)
}

pub fn decodificar(b: &[u8]) -> Resultado<Tensor> {
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(entrada("no es un archivo .npy"));
    }
    let (largo_enc, inicio) = match b[6] {
        1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10usize),
        2 | 3 => {
            if b.len() < 12 {
                return Err(entrada(".npy truncado"));
            }
            (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12usize)
        }
        v => return Err(entrada(format!("versión .npy {v} desconocida"))),
    };
    if largo_enc > MAX_ENCABEZADO || inicio + largo_enc > b.len() {
        return Err(entrada("encabezado .npy inválido o truncado"));
    }
    let enc = std::str::from_utf8(&b[inicio..inicio + largo_enc]).map_err(|_| entrada("encabezado .npy no es texto"))?;
    let descr = valor_de(enc, "descr").ok_or_else(|| entrada("falta 'descr'"))?;
    let descr = descr.trim().trim_matches('\'').trim_matches('"').to_string();
    if valor_de(enc, "fortran_order").map(|v| v.trim().to_string()) != Some("False".into()) {
        return Err(ErrorMotor::NoSoportado(".npy con fortran_order".into()));
    }
    let forma = analizar_forma(enc)?;
    let datos = &b[inicio + largo_enc..];
    let n = nucleo::elementos(&forma).ok_or_else(|| entrada("forma desborda"))?;
    match descr.as_str() {
        "<f4" => {
            if datos.len() != n.checked_mul(4).ok_or_else(|| entrada("desborda"))? {
                return Err(entrada(format!(".npy: {} bytes de datos y la forma {forma:?} pide {}", datos.len(), n * 4)));
            }
            let v: Vec<f32> = datos.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            Tensor::desde_f32(&forma, &v)
        }
        "<f8" => {
            if datos.len() != n.checked_mul(8).ok_or_else(|| entrada("desborda"))? {
                return Err(entrada(format!(".npy: {} bytes de datos y la forma {forma:?} pide {}", datos.len(), n * 8)));
            }
            let v: Vec<f64> = datos.chunks_exact(8).map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])).collect();
            Tensor::desde_f64(&forma, &v)
        }
        "<i8" => {
            if datos.len() != n.checked_mul(8).ok_or_else(|| entrada("desborda"))? {
                return Err(entrada(format!(".npy: {} bytes de datos y la forma {forma:?} pide {}", datos.len(), n * 8)));
            }
            let v: Vec<i64> = datos.chunks_exact(8).map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])).collect();
            Tensor::desde_i64(&forma, &v)
        }
        // El motor guarda los uint8 como i64 (igual que `desde_onnx`).
        "|u1" => {
            if datos.len() != n {
                return Err(entrada(format!(".npy: {} bytes de datos y la forma {forma:?} pide {n}", datos.len())));
            }
            let v: Vec<i64> = datos.iter().map(|&b| b as i64).collect();
            Tensor::desde_i64(&forma, &v)
        }
        d => Err(ErrorMotor::NoSoportado(format!(".npy con dtype '{d}' (solo <f4, <f8, <i8 y |u1)"))),
    }
}

/// Texto del valor de una clave del diccionario del encabezado (hasta la coma o el paréntesis que cierra).
fn valor_de(enc: &str, clave: &str) -> Option<String> {
    let k = enc.find(&format!("'{clave}'"))?;
    let resto = enc[k..].split_once(':')?.1.trim_start();
    if resto.starts_with('(') {
        return None;
    }
    let fin = resto.find([',', '}']).unwrap_or(resto.len());
    Some(resto[..fin].to_string())
}

fn analizar_forma(enc: &str) -> Resultado<Vec<usize>> {
    let k = enc.find("'shape'").ok_or_else(|| entrada("falta 'shape'"))?;
    let resto = &enc[k..];
    let a = resto.find('(').ok_or_else(|| entrada("'shape' mal formada"))?;
    let b = resto.find(')').ok_or_else(|| entrada("'shape' mal formada"))?;
    if b < a {
        return Err(entrada("'shape' mal formada"));
    }
    let mut forma = Vec::new();
    for p in resto[a + 1..b].split(',').map(str::trim).filter(|s| !s.is_empty()) {
        forma.push(p.parse::<usize>().map_err(|_| entrada(format!("dimensión '{p}' inválida")))?);
        if forma.len() > 8 {
            return Err(entrada("rango > 8"));
        }
    }
    Ok(forma)
}

pub fn codificar(t: &Tensor) -> Resultado<Vec<u8>> {
    let descr = match t.dtype() {
        DType::F32 => "<f4",
        DType::F64 => "<f8",
        DType::I64 => "<i8",
        d => return Err(ErrorMotor::NoSoportado(format!("escribir .npy de {d:?}"))),
    };
    let forma = match t.forma() {
        [] => "()".to_string(),
        [n] => format!("({n},)"),
        f => format!("({})", f.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ")),
    };
    let mut enc = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {forma}, }}");
    let total = 10 + enc.len() + 1;
    enc.push_str(&" ".repeat((64 - total % 64) % 64));
    enc.push('\n');
    let mut out = Vec::with_capacity(10 + enc.len() + t.len() * t.dtype().bytes());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(enc.len() as u16).to_le_bytes());
    out.extend_from_slice(enc.as_bytes());
    match t.dtype() {
        DType::F32 => t.f32s().iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes())),
        DType::F64 => t.f64s().iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes())),
        _ => t.i64s().iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes())),
    }
    Ok(out)
}

pub fn escribir(ruta: &Path, t: &Tensor) -> Resultado<()> {
    // atómico y sin seguir enlaces ni escribir en dispositivos
    entorno::escribir_atomico(ruta, &codificar(t)?)?;
    Ok(())
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn ida_y_vuelta() {
        let t = Tensor::desde_f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]).unwrap();
        let b = codificar(&t).unwrap();
        assert_eq!((b.len() - 24) % 64, 0);
        let r = decodificar(&b).unwrap();
        assert_eq!(r.forma(), &[2, 3]);
        assert_eq!(r.f32s(), t.f32s());
        let i = Tensor::desde_i64(&[3], &[-1, 0, 7]).unwrap();
        assert_eq!(decodificar(&codificar(&i).unwrap()).unwrap().i64s(), &[-1, 0, 7]);
        let e = Tensor::escalar_f32(2.5);
        assert_eq!(decodificar(&codificar(&e).unwrap()).unwrap().forma(), &[] as &[usize]);
    }

    #[test]
    fn entradas_hostiles_dan_error() {
        let b = codificar(&Tensor::desde_f32(&[4], &[1.; 4]).unwrap()).unwrap();
        for corte in 0..b.len() {
            assert!(decodificar(&b[..corte]).is_err(), "prefijo {corte}");
        }
        assert!(decodificar(b"hola").is_err());
        let mut mal = b.clone();
        mal[8] = 0xFF;
        mal[9] = 0xFF;
        assert!(decodificar(&mal).is_err());
        let mut s: u64 = 12345;
        for _ in 0..2000 {
            let v: Vec<u8> = (0..80)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s >> 16) as u8
                })
                .collect();
            let _ = decodificar(&v);
        }
    }

    #[test]
    fn forma_enorme_no_reserva() {
        let enc = "{'descr': '<f4', 'fortran_order': False, 'shape': (4294967296, 4294967296), }\n";
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        b.extend_from_slice(&(enc.len() as u16).to_le_bytes());
        b.extend_from_slice(enc.as_bytes());
        assert!(decodificar(&b).is_err());
    }
}
