//! Pesos del tramo del detector, leídos del ONNX tras la cirugía de Legere (BN plegada) por nombre de nodo.
use nucleo::{ErrorMotor, Resultado};
use onnx::{Limites, ModelProto, cargar_archivo, tensor_a_nucleo};
use std::collections::HashMap;
use std::path::Path;

/// Pesos y sesgo de una convolución.
#[derive(Debug, Clone)]
pub struct PesosConv {
    pub forma: Vec<usize>,
    pub pesos: Vec<f32>,
    pub sesgo: Vec<f32>,
}

/// Todas las convoluciones del modelo por nombre de nodo (`Conv.5`) y los atributos de los HardSigmoid.
pub struct Pesos {
    convs: HashMap<String, PesosConv>,
    hard_sigmoid: HashMap<String, (f32, f32)>,
}

fn grafo(msg: impl Into<String>) -> ErrorMotor {
    ErrorMotor::Grafo(msg.into())
}

impl Pesos {
    pub fn cargar(ruta: &Path) -> Resultado<Pesos> {
        let m = cargar_archivo(ruta, &Limites::default())?;
        Self::de_modelo(&m)
    }

    pub fn de_modelo(m: &ModelProto) -> Resultado<Pesos> {
        let g = m.graph.as_ref().ok_or_else(|| grafo("sin grafo"))?;
        let mut ini: HashMap<&str, &onnx::TensorProto> = HashMap::new();
        for t in &g.initializer {
            ini.insert(t.name(), t);
        }
        let mut convs = HashMap::new();
        let mut hard_sigmoid = HashMap::new();
        for n in &g.node {
            match n.op_type() {
                "Conv" => {
                    let w = n.input.get(1).and_then(|i| ini.get(i.as_str())).ok_or_else(|| grafo(format!("{}: sin pesos constantes", n.name())))?;
                    let tw = tensor_a_nucleo(w)?;
                    let sesgo = match n.input.get(2).filter(|s| !s.is_empty()) {
                        Some(i) => match ini.get(i.as_str()) {
                            Some(b) => tensor_a_nucleo(b)?.exigir_f32()?.to_vec(),
                            None => return Err(grafo(format!("{}: sesgo no constante", n.name()))),
                        },
                        None => vec![0.0; tw.forma().first().copied().unwrap_or(0)],
                    };
                    convs.insert(n.name().to_string(), PesosConv { forma: tw.forma().to_vec(), pesos: tw.exigir_f32()?.to_vec(), sesgo });
                }
                "HardSigmoid" => {
                    let (mut alfa, mut beta) = (0.2f32, 0.5f32);
                    for a in &n.attribute {
                        match a.name() {
                            "alpha" => alfa = a.f(),
                            "beta" => beta = a.f(),
                            _ => {}
                        }
                    }
                    hard_sigmoid.insert(n.name().to_string(), (alfa, beta));
                }
                _ => {}
            }
        }
        Ok(Pesos { convs, hard_sigmoid })
    }

    pub fn conv(&self, nombre: &str) -> Resultado<&PesosConv> {
        self.convs.get(nombre).ok_or_else(|| grafo(format!("no hay convolución '{nombre}'")))
    }

    /// Convolución con la forma OIHW esperada.
    pub fn conv_forma(&self, nombre: &str, forma: [usize; 4]) -> Resultado<&PesosConv> {
        let c = self.conv(nombre)?;
        if c.forma != forma {
            return Err(grafo(format!("{nombre}: forma {:?} y se esperaba {:?}", c.forma, forma)));
        }
        if c.sesgo.len() != forma[0] {
            return Err(grafo(format!("{nombre}: sesgo de {} valores", c.sesgo.len())));
        }
        Ok(c)
    }

    pub fn hard_sigmoid(&self, nombre: &str) -> Resultado<(f32, f32)> {
        self.hard_sigmoid.get(nombre).copied().ok_or_else(|| grafo(format!("no hay HardSigmoid '{nombre}'")))
    }
}
