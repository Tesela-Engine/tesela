//! Charset y decodificación CTC voraz del reconocedor (`leer_charset`, `construir_tabla_ctc`,
//! `softmax_si_hace_falta`, `decodificar_ctc` de Legere).
use crate::Error;

/// Tope de entradas de un charset (el de PP-OCR trae unas decenas de miles como máximo).
pub const MAX_CLASES: usize = 1 << 20;

/// Charset una-entrada-por-línea SIN recortar espacios; las nuevas líneas universales como `read_text` de Python.
pub fn leer_charset(texto: &str) -> Result<Vec<String>, Error> {
    let normal = texto.replace("\r\n", "\n").replace('\r', "\n");
    let mut v: Vec<String> = normal.split('\n').map(String::from).collect();
    if v.last().is_some_and(|u| u.is_empty()) {
        v.pop();
    }
    if v.len() > MAX_CLASES {
        return Err(Error::Limite("charset demasiado grande".into()));
    }
    Ok(v)
}

/// Índice CTC -> carácter: blank = 0, charset = 1..N, espacio = N + 1 (si el modelo tiene N + 2 clases).
pub fn construir_tabla(charset: &[String], clases: usize) -> Result<Vec<String>, Error> {
    let mut t = vec![String::new()];
    t.extend(charset.iter().cloned());
    if clases == charset.len() + 2 {
        t.push(" ".to_string());
        Ok(t)
    } else if clases == charset.len() + 1 {
        Ok(t)
    } else {
        Err(Error::Formato(format!("charset desalineado: {} entradas frente a {clases} clases del modelo", charset.len())))
    }
}

/// Si las filas no suman ~1 (mediana de las sumas, atol 1e-2) son logits: softmax por fila. Modifica en sitio.
pub fn softmax_si_hace_falta(datos: &mut [f32], clases: usize) {
    if clases == 0 || datos.is_empty() {
        return;
    }
    let mut sumas: Vec<f64> = datos.chunks_exact(clases).map(|f| f.iter().map(|&v| v as f64).sum()).collect();
    sumas.sort_by(|a, b| a.total_cmp(b));
    let n = sumas.len();
    let mediana = if n % 2 == 1 { sumas[n / 2] } else { (sumas[n / 2 - 1] + sumas[n / 2]) / 2.0 };
    if (mediana - 1.0).abs() <= 1e-2 + 1e-5 {
        return;
    }
    for fila in datos.chunks_exact_mut(clases) {
        let max = fila.iter().cloned().fold(f32::MIN, f32::max);
        let mut s = 0f32;
        for v in fila.iter_mut() {
            *v = (*v - max).exp();
            s += *v;
        }
        for v in fila.iter_mut() {
            *v /= s;
        }
    }
}

pub struct Decodificado {
    pub texto: String,
    pub confianzas: Vec<f32>,
    /// Pasos de tiempo conservados (el primero de cada racha).
    pub pasos: Vec<usize>,
}

impl Decodificado {
    /// Media de las confianzas en f32 (como `np.mean`); 0 si no hay caracteres.
    pub fn confianza_media(&self) -> f32 {
        if self.confianzas.is_empty() {
            return 0.0;
        }
        self.confianzas.iter().sum::<f32>() / self.confianzas.len() as f32
    }
}

/// CTC voraz sobre `probs` (T x clases): argmax por paso, colapsa repetidos y quita blanks.
pub fn decodificar_voraz(probs: &[f32], clases: usize, tabla: &[String]) -> Result<Decodificado, Error> {
    if clases == 0 || probs.len() % clases != 0 {
        return Err(Error::Formato("la matriz CTC no cuadra con el número de clases".into()));
    }
    if tabla.len() < clases {
        return Err(Error::Formato("la tabla CTC es más corta que las clases".into()));
    }
    let mut d = Decodificado { texto: String::new(), confianzas: Vec::new(), pasos: Vec::new() };
    let mut previo = usize::MAX;
    for (t, fila) in probs.chunks_exact(clases).enumerate() {
        let (mut mejor, mut valor) = (0usize, fila[0]);
        for (i, &v) in fila.iter().enumerate().skip(1) {
            if v > valor {
                mejor = i;
                valor = v;
            }
        }
        if mejor != 0 && mejor != previo {
            d.texto.push_str(&tabla[mejor]);
            d.confianzas.push(valor);
            d.pasos.push(t);
        }
        previo = mejor;
    }
    Ok(d)
}
