use std::collections::HashMap;
use std::sync::Arc;

use ir::{Grafo, InfoTensor, Nodo, ValorId};
use nucleo::{DType, ErrorMotor, Resultado, Tensor};

use crate::registro::Registro;

/// Infere dtype y forma (simbólica) de todos los valores del grafo y los escribe en `g.valores`.
/// Las constantes del grafo se usan como valores conocidos (formas de Reshape, escalas de Resize...).
pub fn inferir_grafo(g: &mut Grafo, reg: &Registro) -> Resultado<()> {
    let mut infos: HashMap<ValorId, InfoTensor> = HashMap::new();
    for (&id, t) in &g.constantes {
        infos.insert(id, InfoTensor::desde_constante(Arc::new(t.clone())));
    }
    for &id in &g.entradas {
        let v = &g.valores[id];
        let dtype = v.dtype.unwrap_or(DType::F32);
        infos.insert(id, InfoTensor { dtype, forma: v.forma.clone(), valor: None, constante: None });
    }
    for k in 0..g.nodos.len() {
        let nodo: &Nodo = &g.nodos[k];
        let op = reg.crear(nodo)?;
        let ins: Vec<Option<&InfoTensor>> = nodo
            .entradas
            .iter()
            .map(|e| match e {
                None => Ok(None),
                Some(id) => infos
                    .get(id)
                    .map(Some)
                    .ok_or_else(|| ErrorMotor::Grafo(format!("'{}' sin información al inferir '{}'", g.valores[*id].nombre, nodo.nombre))),
            })
            .collect::<Resultado<_>>()?;
        let sal = op
            .inferir_formas(&ins)
            .map_err(|e| ErrorMotor::Grafo(format!("al inferir '{}' ({}): {e}", nodo.nombre, nodo.op.tipo())))?;
        if sal.len() < nodo.salidas.len() {
            return Err(ErrorMotor::Grafo(format!("'{}' infiere {} salidas y declara {}", nodo.nombre, sal.len(), nodo.salidas.len())));
        }
        let salidas = nodo.salidas.clone();
        for (id, i) in salidas.into_iter().zip(sal) {
            g.valores[id].dtype = Some(i.dtype);
            g.valores[id].forma = i.forma.clone();
            infos.insert(id, i);
        }
    }
    for &s in &g.salidas {
        if g.valores[s].dtype.is_none() {
            return Err(ErrorMotor::Grafo(format!("la salida '{}' quedó sin inferir", g.valores[s].nombre)));
        }
    }
    Ok(())
}

/// Evaluador de nodos para `ir::plegar_constantes`, con la referencia.
pub fn evaluador(reg: &Registro) -> impl Fn(&Nodo, &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> + '_ {
    move |nodo, ins| reg.crear(nodo)?.ejecutar(ins)
}
