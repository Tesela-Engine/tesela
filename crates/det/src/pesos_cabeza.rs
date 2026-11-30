//! Pesos de la cabeza (dos ConvTranspose 2x2 de paso 2) y sus sesgos, que el modelo guarda como constantes sueltas.
use nucleo::{ErrorMotor, Resultado};
use onnx::{Limites, ModelProto, cargar_archivo, tensor_a_nucleo};
use std::collections::HashMap;
use std::path::Path;

/// `[cin][cout][2][2]` y sesgo por canal de salida.
pub struct Transpuesta {
    pub forma: Vec<usize>,
    pub pesos: Vec<f32>,
    pub sesgo: Vec<f32>,
}

pub struct PesosCabeza {
    pub t1: Transpuesta,
    pub t2: Transpuesta,
}

fn grafo(m: impl Into<String>) -> ErrorMotor {
    ErrorMotor::Grafo(m.into())
}

impl PesosCabeza {
    pub fn cargar(ruta: &Path) -> Resultado<PesosCabeza> {
        let m = cargar_archivo(ruta, &Limites::default())?;
        Self::de_modelo(&m)
    }

    pub fn de_modelo(m: &ModelProto) -> Resultado<PesosCabeza> {
        let g = m.graph.as_ref().ok_or_else(|| grafo("sin grafo"))?;
        let ini: HashMap<&str, &onnx::TensorProto> = g.initializer.iter().map(|t| (t.name(), t)).collect();
        let nodo: HashMap<&str, &onnx::NodeProto> = g.node.iter().map(|n| (n.name(), n)).collect();
        let una = |conv: &str, suma: &str| -> Resultado<Transpuesta> {
            let c = nodo.get(conv).ok_or_else(|| grafo(format!("no hay {conv}")))?;
            let w = c.input.get(1).and_then(|i| ini.get(i.as_str())).ok_or_else(|| grafo(format!("{conv}: sin pesos")))?;
            let tw = tensor_a_nucleo(w)?;
            let s = nodo.get(suma).ok_or_else(|| grafo(format!("no hay {suma}")))?;
            let b = s.input.iter().find_map(|i| ini.get(i.as_str())).ok_or_else(|| grafo(format!("{suma}: sin sesgo constante")))?;
            let tb = tensor_a_nucleo(b)?;
            Ok(Transpuesta { forma: tw.forma().to_vec(), pesos: tw.exigir_f32()?.to_vec(), sesgo: tb.exigir_f32()?.to_vec() })
        };
        let t1 = una("ConvTranspose.0", "Add.218")?;
        let t2 = una("ConvTranspose.2", "Add.220")?;
        if t1.forma != [16, 16, 2, 2] || t1.sesgo.len() != 16 || t2.forma != [16, 1, 2, 2] || t2.sesgo.len() != 1 {
            return Err(grafo(format!("cabeza con formas inesperadas: {:?} y {:?}", t1.forma, t2.forma)));
        }
        Ok(PesosCabeza { t1, t2 })
    }
}
