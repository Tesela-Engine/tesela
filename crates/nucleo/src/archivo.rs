//! Lectura de archivos de terceros con tope de tamaño.

use std::io::Read;
use std::path::Path;

/// Tope de un modelo leído del disco (el de `onnx::Limites` por defecto).
pub const MAX_BYTES_MODELO: u64 = 512 * 1024 * 1024;

/// Lee `ruta` entera si no pasa de `max` bytes.: el tamaño se mira en el MISMO manejador que se lee y la lectura
/// para en `max + 1`: con `metadata(ruta)` y luego `fs::read(ruta)` se comprobaba un archivo y se leía otro (uno que
/// crece, uno cambiado entre las dos llamadas, una tubería con largo 0), sin tope.
///
/// Delega en `entorno::leer_acotado`: una sola apertura, rechaza lo que no es un archivo regular (tuberías con
/// nombre, dispositivos) y lee como mucho el tamaño que tenía al abrirlo. Los errores salen como `io::Error`; los del
/// tope y los del tipo de archivo, con `InvalidData`.
pub fn leer_acotado(ruta: &Path, max: u64) -> std::io::Result<Vec<u8>> {
    entorno::leer_acotado(ruta, max).map_err(|e| match e {
        entorno::ErrorLectura::Io(e) => e,
        e => std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()),
    })
}

/// `leer_acotado` sobre algo ya abierto que dice medir `declarado` bytes (lo que se lea de más también cuenta).
pub fn leer_acotado_de(f: impl Read, declarado: u64, max: u64) -> std::io::Result<Vec<u8>> {
    let grande = || std::io::Error::new(std::io::ErrorKind::InvalidData, format!("el archivo pasa del tope de {max} bytes"));
    if declarado > max {
        return Err(grande());
    }
    let mut datos = Vec::new();
    datos.try_reserve_exact(declarado as usize).map_err(|_| grande())?;
    f.take(max.saturating_add(1)).read_to_end(&mut datos)?;
    if datos.len() as u64 > max {
        return Err(grande());
    }
    Ok(datos)
}

#[cfg(test)]
mod pruebas {
    use super::*;

    /// Lo que se lee pasa de lo que se declaró al mirar el tamaño (un archivo que crece o cambia entre `metadata` y
    /// `fs::read`, una tubería con largo 0): la lectura corta en el tope. `fs::read` sobre `repeat` no termina nunca.
    #[test]
    fn lo_que_crece_tras_mirar_el_tamano_no_pasa_del_tope() {
        let e = leer_acotado_de(std::io::repeat(7), 100, 1000).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::InvalidData, "{e}");
        assert_eq!(leer_acotado_de(&[1u8; 1000][..], 0, 1000).unwrap().len(), 1000);
        let ruta = std::env::temp_dir().join(format!("r3e_crece_{}.bin", std::process::id()));
        std::fs::write(&ruta, [7u8; 5100]).unwrap();
        assert_eq!(leer_acotado(&ruta, 5100).unwrap().len(), 5100);
        assert!(leer_acotado(&ruta, 5099).is_err());
        std::fs::remove_file(&ruta).unwrap();
    }
}
