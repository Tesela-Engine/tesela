use std::collections::{BTreeMap, HashMap};

use nucleo::{DType, ErrorMotor, Resultado, Tensor};
use onnx::proto::tensor_shape_proto::dimension::Value as ValorDim;
use onnx::proto::type_proto::Value as ValorTipo;
use onnx::{ModelProto, ValueInfoProto, tensor_a_nucleo};

use crate::dim::Dim;
use crate::op::Op;

pub type ValorId = usize;

/// Un valor (arista) del grafo: su nombre original, su tipo y su forma si se conocen.
#[derive(Debug, Clone)]
pub struct Valor {
    pub nombre: String,
    pub dtype: Option<DType>,
    pub forma: Option<Vec<Dim>>,
}

#[derive(Debug, Clone)]
pub struct Nodo {
    pub nombre: String,
    pub dominio: String,
    /// Versión del opset del dominio con la que se interpreta el nodo.
    pub opset: i64,
    pub op: Op,
    /// `None` = entrada opcional omitida.
    pub entradas: Vec<Option<ValorId>>,
    pub salidas: Vec<ValorId>,
}

#[derive(Debug, Clone, Default)]
pub struct Grafo {
    pub valores: Vec<Valor>,
    /// En orden topológico.
    pub nodos: Vec<Nodo>,
    pub entradas: Vec<ValorId>,
    pub salidas: Vec<ValorId>,
    pub constantes: BTreeMap<ValorId, Tensor>,
}

/// Nombres que los subgrafos de un nodo toman del ámbito exterior (sin repetir, en orden de aparición).
fn libres_de_nodo(n: &onnx::NodeProto) -> Vec<String> {
    let mut v: Vec<String> = Vec::new();
    for at in &n.attribute {
        let mut graficos: Vec<&onnx::GraphProto> = Vec::new();
        if let Some(g) = &at.g {
            graficos.push(g);
        }
        graficos.extend(at.graphs.iter());
        for g in graficos {
            for nombre in libres_de_grafo(g) {
                if !v.contains(&nombre) {
                    v.push(nombre);
                }
            }
        }
    }
    v
}

fn libres_de_grafo(g: &onnx::GraphProto) -> Vec<String> {
    let mut definidos: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for t in &g.initializer {
        definidos.insert(t.name());
    }
    for i in &g.input {
        definidos.insert(i.name());
    }
    let mut libres: Vec<String> = Vec::new();
    let mut anotar = |nombre: &str, definidos: &std::collections::HashSet<&str>| {
        if !nombre.is_empty() && !definidos.contains(nombre) && !libres.iter().any(|l| l == nombre) {
            libres.push(nombre.to_string());
        }
    };
    for n in &g.node {
        for s in &n.input {
            anotar(s, &definidos);
        }
        for s in libres_de_nodo(n) {
            anotar(&s, &definidos);
        }
        for s in &n.output {
            definidos.insert(s.as_str());
        }
    }
    for o in &g.output {
        anotar(o.name(), &definidos);
    }
    libres
}

fn dtype_onnx(c: i32) -> Option<DType> {
    DType::desde_onnx(c)
}

fn info_declarada(vi: &ValueInfoProto) -> (Option<DType>, Option<Vec<Dim>>) {
    let Some(ValorTipo::TensorType(tt)) = vi.r#type.as_ref().and_then(|t| t.value.as_ref()) else {
        return (None, None);
    };
    let dtype = dtype_onnx(tt.elem_type());
    let forma = tt.shape.as_ref().map(|s| {
        s.dim
            .iter()
            .map(|d| match &d.value {
                Some(ValorDim::DimValue(v)) if *v >= 0 => Dim::Fijo(*v as usize),
                Some(ValorDim::DimParam(p)) if !p.is_empty() => Dim::Simbolo(p.clone()),
                _ => Dim::Desconocida,
            })
            .collect()
    });
    (dtype, forma)
}

impl Grafo {
    /// Construye el grafo del IR desde un modelo ya validado por `onnx::cargar_bytes`.
    pub fn desde_onnx(m: &ModelProto) -> Resultado<Grafo> {
        let g = m.graph.as_ref().ok_or_else(|| ErrorMotor::Entrada("modelo sin grafo".into()))?;
        let mut opsets: HashMap<String, i64> = HashMap::new();
        for o in &m.opset_import {
            let dom = if o.domain() == "ai.onnx" { String::new() } else { o.domain().to_string() };
            opsets.insert(dom, o.version());
        }
        let opset_base = *opsets.get("").ok_or_else(|| ErrorMotor::Entrada("el modelo no declara opset del dominio por defecto".into()))?;
        Self::construir(g, &opsets, opset_base, &[])
    }

    /// Grafo de un subgrafo (cuerpo de If/Loop): sus entradas declaradas y, después, los valores del ámbito exterior
    /// que usa (`capturas`), en ese orden.
    pub fn desde_subgrafo(g: &onnx::GraphProto, opset: i64, capturas: &[String]) -> Resultado<Grafo> {
        let mut opsets = HashMap::new();
        opsets.insert(String::new(), opset);
        Self::construir(g, &opsets, opset, capturas)
    }

    fn construir(g: &onnx::GraphProto, opsets: &HashMap<String, i64>, opset_base: i64, capturas: &[String]) -> Resultado<Grafo> {
        let mut grafo = Grafo::default();
        let mut ids: HashMap<String, ValorId> = HashMap::new();
        fn id_de(grafo: &mut Grafo, ids: &mut HashMap<String, ValorId>, nombre: &str) -> ValorId {
            if let Some(&i) = ids.get(nombre) {
                return i;
            }
            let i = grafo.valores.len();
            grafo.valores.push(Valor { nombre: nombre.to_string(), dtype: None, forma: None });
            ids.insert(nombre.to_string(), i);
            i
        }

        for t in &g.initializer {
            let id = id_de(&mut grafo, &mut ids, t.name());
            let tensor = tensor_a_nucleo(t)?;
            grafo.valores[id].dtype = Some(tensor.dtype());
            grafo.valores[id].forma = Some(tensor.forma().iter().map(|&n| Dim::Fijo(n)).collect());
            if grafo.constantes.insert(id, tensor).is_some() {
                return Err(ErrorMotor::Grafo(format!("inicializador duplicado '{}'", t.name())));
            }
        }
        for vi in &g.input {
            let id = id_de(&mut grafo, &mut ids, vi.name());
            if grafo.constantes.contains_key(&id) {
                continue; // IR antiguo: el inicializador también figura como entrada
            }
            let (dt, fo) = info_declarada(vi);
            grafo.valores[id].dtype = dt;
            grafo.valores[id].forma = fo;
            grafo.entradas.push(id);
        }
        for nombre in capturas {
            let id = id_de(&mut grafo, &mut ids, nombre);
            if !grafo.constantes.contains_key(&id) && !grafo.entradas.contains(&id) {
                grafo.entradas.push(id);
            }
        }

        let mut nodos = Vec::with_capacity(g.node.len());
        let mut definido_por: HashMap<ValorId, usize> = HashMap::new();
        for (k, n) in g.node.iter().enumerate() {
            let dominio = if n.domain() == "ai.onnx" { String::new() } else { n.domain().to_string() };
            let opset = *opsets.get(&dominio).unwrap_or(&opset_base);
            let mut op = Op::analizar(&dominio, n)?;
            let mut entradas: Vec<Option<ValorId>> = n
                .input
                .iter()
                .map(|s| if s.is_empty() { None } else { Some(id_de(&mut grafo, &mut ids, s)) })
                .collect();
            // Un nodo con subgrafos lee valores del ámbito exterior: se vuelven entradas explícitas, al final.
            if let Op::General(og) = &mut op {
                let libres = libres_de_nodo(n);
                if !libres.is_empty() {
                    for nombre in &libres {
                        entradas.push(Some(id_de(&mut grafo, &mut ids, nombre)));
                    }
                    og.atribs.push(("__capturas".to_string(), crate::op::Atrib::Cadenas(libres)));
                }
            }
            let mut salidas = Vec::new();
            for s in &n.output {
                if s.is_empty() {
                    // Salida opcional omitida: un valor propio que nadie lee.
                    let id = grafo.valores.len();
                    grafo.valores.push(Valor { nombre: format!("__omitida_{k}_{id}"), dtype: None, forma: None });
                    definido_por.insert(id, k);
                    salidas.push(id);
                    continue;
                }
                let id = id_de(&mut grafo, &mut ids, s);
                if definido_por.insert(id, k).is_some() || grafo.constantes.contains_key(&id) || grafo.entradas.contains(&id) {
                    return Err(ErrorMotor::Grafo(format!("el valor '{s}' se define más de una vez")));
                }
                salidas.push(id);
            }
            // Todo operador ONNX tiene al menos una salida (las opcionales omitidas ocupan su puesto con nombre vacío);
            // un nodo sin ninguna es un grafo mal formado y las pasadas leen `salidas[0]`.
            if salidas.is_empty() {
                return Err(ErrorMotor::Grafo(format!("el nodo '{}' ({}) no tiene salidas", n.name(), n.op_type())));
            }
            nodos.push(Nodo { nombre: n.name().to_string(), dominio, opset, op, entradas, salidas });
        }
        for vi in &g.output {
            let id = *ids.get(vi.name()).ok_or_else(|| ErrorMotor::Grafo(format!("salida '{}' sin definir", vi.name())))?;
            let (dt, fo) = info_declarada(vi);
            if grafo.valores[id].dtype.is_none() {
                grafo.valores[id].dtype = dt;
            }
            if grafo.valores[id].forma.is_none() {
                grafo.valores[id].forma = fo;
            }
            grafo.salidas.push(id);
        }
        if grafo.salidas.is_empty() {
            return Err(ErrorMotor::Grafo("el grafo no tiene salidas".into()));
        }
        grafo.nodos = nodos;
        grafo.ordenar_topologico(&definido_por)?;
        Ok(grafo)
    }

    fn ordenar_topologico(&mut self, definido_por: &HashMap<ValorId, usize>) -> Resultado<()> {
        let n = self.nodos.len();
        let mut pendientes = vec![0usize; n];
        let mut consumidores: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (k, nodo) in self.nodos.iter().enumerate() {
            for e in nodo.entradas.iter().flatten() {
                match definido_por.get(e) {
                    Some(&p) => {
                        pendientes[k] += 1;
                        consumidores[p].push(k);
                    }
                    None => {
                        if !self.constantes.contains_key(e) && !self.entradas.contains(e) {
                            return Err(ErrorMotor::Grafo(format!(
                                "el nodo '{}' usa '{}', que nadie define",
                                nodo.nombre, self.valores[*e].nombre
                            )));
                        }
                    }
                }
            }
        }
        let mut listos: std::collections::VecDeque<usize> = (0..n).filter(|&k| pendientes[k] == 0).collect();
        let mut orden = Vec::with_capacity(n);
        while let Some(k) = listos.pop_front() {
            orden.push(k);
            for &c in &consumidores[k] {
                pendientes[c] -= 1;
                if pendientes[c] == 0 {
                    listos.push_back(c);
                }
            }
        }
        if orden.len() != n {
            return Err(ErrorMotor::Grafo("el grafo tiene un ciclo".into()));
        }
        let mut viejos: Vec<Option<Nodo>> = std::mem::take(&mut self.nodos).into_iter().map(Some).collect();
        self.nodos = orden.into_iter().filter_map(|k| viejos[k].take()).collect();
        Ok(())
    }

    pub fn id_por_nombre(&self, nombre: &str) -> Option<ValorId> {
        self.valores.iter().position(|v| v.nombre == nombre)
    }

    /// Cuenta de nodos por tipo de operación.
    pub fn conteo_por_tipo(&self) -> BTreeMap<&'static str, usize> {
        let mut m = BTreeMap::new();
        for n in &self.nodos {
            *m.entry(n.op.tipo()).or_insert(0) += 1;
        }
        m
    }

    /// Verifica que el orden sea topológico y que todo lo usado esté definido.
    pub fn validar(&self) -> Resultado<()> {
        let mut vivos: std::collections::HashSet<ValorId> = self.entradas.iter().copied().collect();
        vivos.extend(self.constantes.keys().copied());
        for n in &self.nodos {
            for e in n.entradas.iter().flatten() {
                if !vivos.contains(e) {
                    return Err(ErrorMotor::Grafo(format!("'{}' se usa antes de definirse (nodo '{}')", self.valores[*e].nombre, n.nombre)));
                }
            }
            vivos.extend(n.salidas.iter().copied());
        }
        for s in &self.salidas {
            if !vivos.contains(s) {
                return Err(ErrorMotor::Grafo(format!("la salida '{}' no se produce", self.valores[*s].nombre)));
            }
        }
        Ok(())
    }
}
