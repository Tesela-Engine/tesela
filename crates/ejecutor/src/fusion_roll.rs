//! el `roll` de Swin (Slice+Slice+Concat por eje, hasta dos ejes encadenados) como UNA copia. La cadena original
//! lee y escribe el tensor entero una vez por cada Slice y cada Concat de cada eje (unos 0.55 ms por roll a 8 hilos en
//! swin2sr_x2); aquí cada línea de salida son dos bloques contiguos copiados desde la fuente. Solo se copian
//! elementos: el resultado es idéntico bit a bit al de la cadena.
use std::collections::HashMap;

use ir::{Grafo, Nodo, Op, OpGeneral, ValorId};
use nucleo::{DType, ErrorMotor, Resultado, Tensor};
use ops_ref::Operacion;

use crate::expand_abs::repartir_vigilado;
use crate::rapidas::trozo_elementos;

#[derive(Default)]
pub struct InformeRoll {
    pub rolls: usize,
    pub nodos_quitados: usize,
}

struct Roll {
    concat: usize,
    slices: [usize; 2],
    x: ValorId,
    y: ValorId,
    eje: i64,
    /// Con signo: `+p` = `concat(x[p..], x[..p])`; `-q` = `concat(x[-q..], x[..-q])`.
    p: i64,
}

pub(crate) struct RollRapido {
    /// (eje, desplazo con signo) como en `Roll`; el eje negativo se resuelve con el rango en ejecución.
    pub desplazos: Vec<(i64, i64)>,
}

fn constante_i64(g: &Grafo, v: Option<Option<ValorId>>) -> Option<Option<Vec<i64>>> {
    match v {
        None | Some(None) => Some(None),
        Some(Some(id)) => {
            let t = g.constantes.get(&id)?;
            (t.dtype() == DType::I64).then(|| Some(t.i64s().to_vec()))
        }
    }
}

/// (entrada, inicio, fin, eje) de un Slice de un solo eje con paso 1.
fn parametros_slice(g: &Grafo, n: &Nodo) -> Option<(ValorId, i64, i64, i64)> {
    let Op::Slice { inicios, fines, ejes } = &n.op else { return None };
    let x = n.entradas.first().copied().flatten()?;
    let (ini, fin, ej) = if inicios.is_some() || fines.is_some() {
        (inicios.clone()?, fines.clone()?, ejes.clone())
    } else {
        let ini = constante_i64(g, Some(n.entradas.get(1).copied()?))?;
        let fin = constante_i64(g, Some(n.entradas.get(2).copied()?))?;
        let ej = constante_i64(g, n.entradas.get(3).copied())?;
        if let Some(p) = constante_i64(g, n.entradas.get(4).copied())?
            && p.iter().any(|&s| s != 1)
        {
            return None;
        }
        (ini?, fin?, ej)
    };
    if ini.len() != 1 || fin.len() != 1 {
        return None;
    }
    let eje = match ej {
        Some(e) if e.len() == 1 => e[0],
        None => 0,
        _ => return None,
    };
    Some((x, ini[0], fin[0], eje))
}

pub fn pasar(g: &mut Grafo, ops: &mut Vec<Option<Box<dyn Operacion>>>) -> Resultado<InformeRoll> {
    ops.resize_with(g.nodos.len(), || None);
    let n = g.nodos.len();
    let mut usos = vec![0usize; g.valores.len()];
    let mut productor: Vec<Option<usize>> = vec![None; g.valores.len()];
    for (k, nodo) in g.nodos.iter().enumerate() {
        for e in nodo.entradas.iter().flatten() {
            usos[*e] += 1;
        }
        for &o in &nodo.salidas {
            productor[o] = Some(k);
        }
    }
    for &s in &g.salidas {
        usos[s] += 1;
    }
    let mut rolls: Vec<Roll> = Vec::new();
    for k in 0..n {
        let c = &g.nodos[k];
        let Op::Concat { eje } = &c.op else { continue };
        if ops[k].is_some() || c.entradas.len() != 2 || c.salidas.len() != 1 {
            continue;
        }
        let (Some(ea), Some(eb)) = (c.entradas[0], c.entradas[1]) else { continue };
        let (Some(sa), Some(sb)) = (productor[ea], productor[eb]) else { continue };
        if sa == sb || usos[ea] != 1 || usos[eb] != 1 || ops[sa].is_some() || ops[sb].is_some() {
            continue;
        }
        let (Some((xa, ia, fa, ja)), Some((xb, ib, fb, jb))) = (parametros_slice(g, &g.nodos[sa]), parametros_slice(g, &g.nodos[sb])) else { continue };
        if xa != xb || ja != jb || g.valores[ea].dtype != Some(DType::F32) {
            continue;
        }
        // Sin exigir forma fija: el desplazo se resuelve contra el tamaño real del eje al ejecutar.
        const GRANDE: i64 = 1 << 62;
        let signo_ok = (ja >= 0) == (*eje >= 0) && ja == *eje;
        if !signo_ok || fa < GRANDE || ib != 0 {
            continue;
        }
        let p = if ia > 0 && fb == ia {
            ia
        } else if ia < 0 && fb == ia {
            ia
        } else {
            continue;
        };
        rolls.push(Roll { concat: k, slices: [sa, sb], x: xa, y: c.salidas[0], eje: ja, p });
    }
    if rolls.is_empty() {
        return Ok(InformeRoll::default());
    }
    // Cadenas: un roll cuya entrada es la salida de otro roll, leída solo por sus dos Slice, se une a él.
    let por_y: HashMap<ValorId, usize> = rolls.iter().enumerate().map(|(i, r)| (r.y, i)).collect();
    let mut tiene_pred = vec![false; rolls.len()];
    let mut sig: Vec<Option<usize>> = vec![None; rolls.len()];
    for (i, r) in rolls.iter().enumerate() {
        if let Some(&j) = por_y.get(&r.x)
            && usos[r.x] == 2
            && rolls[j].eje != r.eje
            && (rolls[j].eje >= 0) == (r.eje >= 0)
            && sig[j].is_none()
        {
            sig[j] = Some(i);
            tiene_pred[i] = true;
        }
    }
    let mut ocupado = vec![false; n];
    let mut nuevos: HashMap<usize, (Nodo, Box<dyn Operacion>)> = HashMap::new();
    let mut inf = InformeRoll::default();
    for i in 0..rolls.len() {
        if tiene_pred[i] {
            continue;
        }
        let mut cadena = vec![i];
        if let Some(s) = sig[i] {
            // Un tercer eslabón no se fusiona: el segundo quedaría como roll suelto y su entrada ya no existe.
            if sig[s].is_none() {
                cadena.push(s);
            } else {
                continue;
            }
        }
        let ult = &rolls[*cadena.last().unwrap()];
        let primero = &rolls[cadena[0]];
        let desplazos: Vec<(i64, i64)> = cadena.iter().map(|&c| (rolls[c].eje, rolls[c].p)).collect();
        let mut miembros = 0usize;
        for &c in &cadena {
            let r = &rolls[c];
            for m in [r.concat, r.slices[0], r.slices[1]] {
                ocupado[m] = true;
                miembros += 1;
            }
        }
        let nodo = Nodo {
            nombre: format!("roll[{}]", g.nodos[primero.concat].nombre),
            dominio: String::new(),
            opset: g.nodos[ult.concat].opset,
            op: Op::General(OpGeneral { tipo: "RollRapido", atribs: Vec::new() }),
            entradas: vec![Some(primero.x)],
            salidas: vec![ult.y],
        };
        inf.rolls += 1;
        inf.nodos_quitados += miembros - 1;
        nuevos.insert(ult.concat, (nodo, Box::new(RollRapido { desplazos })));
    }
    let viejos = std::mem::take(&mut g.nodos);
    let viejas_ops = std::mem::take(ops);
    for (k, (nodo, op)) in viejos.into_iter().zip(viejas_ops).enumerate() {
        if let Some((nn, no)) = nuevos.remove(&k) {
            g.nodos.push(nn);
            ops.push(Some(no));
        } else if !ocupado[k] {
            g.nodos.push(nodo);
            ops.push(op);
        }
    }
    Ok(inf)
}

impl Operacion for RollRapido {
    fn inferir_formas(&self, _e: &[Option<&ir::InfoTensor>]) -> Resultado<Vec<ir::InfoTensor>> {
        Err(ErrorMotor::Ejecucion("roll fundido: las formas se infirieron antes de fundir".into()))
    }

    fn ejecutar(&self, e: &[Option<&Tensor>]) -> Resultado<Vec<Tensor>> {
        let x = e.first().copied().flatten().ok_or_else(|| ErrorMotor::Ejecucion("roll: falta la entrada".into()))?;
        let forma = x.forma().to_vec();
        let rango = forma.len() as i64;
        // Desplazo efectivo por eje (suma módulo D); p >= D o q >= D dejan el tensor igual, como los Slice originales.
        let mut total = vec![0usize; forma.len()];
        let mut tocados = vec![false; forma.len()];
        for &(eje, s) in &self.desplazos {
            let a = if eje < 0 { eje + rango } else { eje };
            if x.dtype() != DType::F32 || a < 0 || a >= rango {
                return Err(ErrorMotor::Ejecucion("roll fundido: entrada fuera de lo esperado".into()));
            }
            let (a, d) = (a as usize, forma[a as usize] as i64);
            let eff = if s > 0 { if s >= d { 0 } else { s } } else if -s >= d { 0 } else { d + s };
            total[a] = (total[a] + eff as usize) % forma[a].max(1);
            tocados[a] = true;
        }
        let mut out = Tensor::sin_iniciar_f32(&forma)?;
        if x.len() == 0 {
            return Ok(vec![out]);
        }
        let p_de = |a: usize| total[a];
        let ai = (0..forma.len()).rev().find(|&a| tocados[a]).unwrap_or(0);
        let inner: usize = forma[ai + 1..].iter().product();
        let linea = forma[ai] * inner;
        let (corte_a, p_i) = ((forma[ai] - p_de(ai)) * inner, p_de(ai) * inner);
        let xs = x.f32s();
        // Medido: copiar en serie 2.9 MB con 8 hilos activos cuesta 0.2 ms (la fuente la escribieron otros núcleos);
        // repartido, 0.108 ms.
        let por = (trozo_elementos(xs.len()) / linea).max(1);
        let trabajos: Vec<(usize, &mut [f32])> = out.f32s_mut().chunks_mut(por * linea).enumerate().map(|(j, c)| (j * por, c)).collect();
        repartir_vigilado(trabajos, (por * linea) as u64, |(l0, c)| {
            for (i, dst) in c.chunks_mut(linea).enumerate() {
                // Coordenadas de los ejes anteriores a `ai` de esta línea de salida, con sus desplazos.
                let (mut resto, mut src_l, mut paso) = (l0 + i, 0usize, 1usize);
                for a in (0..ai).rev() {
                    let d = forma[a];
                    let ca = resto % d;
                    resto /= d;
                    src_l += ((ca + p_de(a)) % d) * paso;
                    paso *= d;
                }
                let s = &xs[src_l * linea..(src_l + 1) * linea];
                // out[w] = x[(w + p) % D]: los primeros D-p bloques salen de x[p..], el resto de x[..p].
                dst[..corte_a].copy_from_slice(&s[p_i..]);
                dst[corte_a..].copy_from_slice(&s[..p_i]);
            }
        })?;
        Ok(vec![out])
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    /// Referencia literal: Slice(x,[ini],[MAX]) ++ Slice(x,[0],[fin]) por eje, con los recortes de ONNX, uno tras otro.
    fn referencia(x: &[f32], forma: &[usize], desplazos: &[(i64, i64)]) -> Vec<f32> {
        let rango = forma.len() as i64;
        let mut actual = x.to_vec();
        for &(eje, s) in desplazos {
            let a = (if eje < 0 { eje + rango } else { eje }) as usize;
            let d = forma[a] as i64;
            let corte = if s > 0 { s.min(d) } else { (d + s).max(0) } as usize;
            let (externo, interno): (usize, usize) = (forma[..a].iter().product(), forma[a + 1..].iter().product());
            let mut sig = Vec::with_capacity(actual.len());
            for o in 0..externo {
                let base = o * forma[a] * interno;
                // Slice A = [corte, D), Slice B = [0, corte)
                sig.extend_from_slice(&actual[base + corte * interno..base + forma[a] * interno]);
                sig.extend_from_slice(&actual[base..base + corte * interno]);
            }
            actual = sig;
        }
        actual
    }

    fn comprobar(forma: &[usize], desplazos: Vec<(i64, i64)>) {
        let n: usize = forma.iter().product();
        let datos: Vec<f32> = (0..n).map(|i| i as f32 * 0.5 - 3.0).collect();
        let x = Tensor::desde_f32(forma, &datos).unwrap();
        let op = RollRapido { desplazos: desplazos.clone() };
        let r = op.ejecutar(&[Some(&x)]).unwrap();
        let esperado = referencia(&datos, forma, &desplazos);
        assert!(r[0].f32s().iter().zip(&esperado).all(|(a, b)| a.to_bits() == b.to_bits()), "{forma:?} {desplazos:?}");
    }

    #[test]
    fn roll_de_un_eje_adelante_y_atras() {
        comprobar(&[1, 8, 8, 5], vec![(1, 3)]);
        comprobar(&[1, 8, 8, 5], vec![(2, 3)]);
        comprobar(&[1, 8, 8, 5], vec![(1, -3)]);
        comprobar(&[1, 8, 8, 5], vec![(2, -3)]);
    }

    #[test]
    fn roll_de_dos_ejes_encadenados() {
        comprobar(&[1, 64, 64, 6], vec![(1, 4), (2, 4)]);
        comprobar(&[1, 64, 64, 6], vec![(1, -4), (2, -4)]);
        comprobar(&[3, 7, 9, 2], vec![(1, 2), (2, -5)]);
        comprobar(&[3, 7, 9, 2], vec![(-3, 2), (-2, 4)]);
    }

    #[test]
    fn desplazo_igual_o_mayor_que_el_eje_deja_el_tensor_igual() {
        comprobar(&[2, 4, 5, 3], vec![(1, 4)]);
        comprobar(&[2, 4, 5, 3], vec![(1, 9), (2, -7)]);
    }

    #[test]
    fn roll_del_ultimo_eje_y_rangos_distintos() {
        comprobar(&[4, 9], vec![(1, 2)]);
        comprobar(&[2, 3, 4, 5, 6], vec![(1, 1), (3, -2)]);
        comprobar(&[5], vec![(0, 2)]);
    }

    #[test]
    fn eje_fuera_de_rango_es_error() {
        let x = Tensor::desde_f32(&[2, 3], &[0.0; 6]).unwrap();
        assert!(RollRapido { desplazos: vec![(2, 1)] }.ejecutar(&[Some(&x)]).is_err());
    }
}
