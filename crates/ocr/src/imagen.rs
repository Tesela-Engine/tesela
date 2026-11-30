//! Imagen de 8 bits, filas contiguas, canales intercalados (HWC), BGR como en Legere.
use crate::Error;

/// Tope de elementos que se acepta construir (defensa ante entradas hostiles).
pub const MAX_ELEMENTOS: usize = 1 << 29;

#[derive(Debug, PartialEq, Eq)]
pub struct Imagen {
    pub alto: usize,
    pub ancho: usize,
    pub canales: usize,
    pub datos: Vec<u8>,
}

/// copiar una imagen que no cabe es un PÁNICO con mensaje (que la página y la frontera de Python atrapan y
/// convierten en su error) y no el aborto de `Vec::clone`. Misma copia, sin costo extra.
impl Clone for Imagen {
    fn clone(&self) -> Self {
        let datos = rutinas::memoria::copia(&self.datos).unwrap_or_else(|e| panic!("imagen {}x{}x{}: {e}", self.alto, self.ancho, self.canales));
        Imagen { alto: self.alto, ancho: self.ancho, canales: self.canales, datos }
    }
}

impl Imagen {
    pub fn nueva(alto: usize, ancho: usize, canales: usize) -> Result<Imagen, Error> {
        let n = alto
            .checked_mul(ancho)
            .and_then(|v| v.checked_mul(canales))
            .filter(|&v| v <= MAX_ELEMENTOS)
            .ok_or_else(|| Error::Limite(format!("imagen {alto}x{ancho}x{canales}")))?;
        // falible (recortes, redimensionados y lienzos salen de aquí; uno que no cabe es un error, no un aborto)
        let datos = rutinas::memoria::ceros::<u8>(n).map_err(|e| Error::SinMemoria(format!("imagen {alto}x{ancho}x{canales}: {e}")))?;
        Ok(Imagen { alto, ancho, canales, datos })
    }

    pub fn desde_datos(alto: usize, ancho: usize, canales: usize, datos: Vec<u8>) -> Result<Imagen, Error> {
        if alto.checked_mul(ancho).and_then(|v| v.checked_mul(canales)) != Some(datos.len()) {
            return Err(Error::Formato(format!("{alto}x{ancho}x{canales} no cuadra con {} bytes", datos.len())));
        }
        Ok(Imagen { alto, ancho, canales, datos })
    }

    #[inline]
    pub fn fila(&self, y: usize) -> &[u8] {
        let n = self.ancho * self.canales;
        &self.datos[y * n..(y + 1) * n]
    }

    /// Equivalente a `np.rot90(img)` (giro de 90 grados antihorario) para el recorte vertical.
    pub fn rot90(&self) -> Imagen {
        let (h, w, c) = (self.alto, self.ancho, self.canales);
        let mut salida = rutinas::memoria::ceros_o_panico::<u8>(self.datos.len());
        for y in 0..h {
            for x in 0..w {
                // destino: w filas y h columnas; (y, x) -> (w - 1 - x, y)
                let d = ((w - 1 - x) * h + y) * c;
                let s = (y * w + x) * c;
                salida[d..d + c].copy_from_slice(&self.datos[s..s + c]);
            }
        }
        Imagen { alto: w, ancho: h, canales: c, datos: salida }
    }
}
