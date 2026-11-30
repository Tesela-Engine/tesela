//! `tesela suite DIR [filtro]`: corre los casos de nodos de ONNX (casos sintéticos que genera `herramientas/casos_nodos.py` con el paquete `onnx`)
//! con la referencia escalar y compara con la salida esperada. Una línea por caso:
//! `nombre<TAB>operación<TAB>ESTADO<TAB>detalle` con ESTADO en OK, FALLA, NOSOP (operación o atributo sin soporte) o
//! ERROR (cualquier otro fallo, incluido un pánico).

use std::path::Path;

use ejecutor::Plan;
use nucleo::{DType, ErrorMotor, Resultado, Tensor};
use ops_ref::Registro;

use crate::npy;

enum Fin {
    Ok,
    Falla(String),
    NoSop(String),
    Error(String),
}

fn comparar(obtenido: &Tensor, esperado: &Tensor, rtol: f64, atol: f64) -> Option<String> {
    if obtenido.forma() != esperado.forma() {
        return Some(format!("forma {:?} y se esperaba {:?}", obtenido.forma(), esperado.forma()));
    }
    let pares: Vec<(f64, f64)> = match (obtenido.dtype(), esperado.dtype()) {
        (DType::I64, DType::I64) => obtenido.i64s().iter().zip(esperado.i64s()).map(|(&a, &b)| (a as f64, b as f64)).collect(),
        (DType::F32, DType::F32) => obtenido.f32s().iter().zip(esperado.f32s()).map(|(&a, &b)| (a as f64, b as f64)).collect(),
        (DType::I64, DType::F32) => obtenido.i64s().iter().zip(esperado.f32s()).map(|(&a, &b)| (a as f64, b as f64)).collect(),
        (DType::F32, DType::I64) => obtenido.f32s().iter().zip(esperado.i64s()).map(|(&a, &b)| (a as f64, b as f64)).collect(),
        (a, b) => return Some(format!("tipos {a:?} y {b:?}")),
    };
    let mut peor = 0.0f64;
    for (a, b) in pares {
        if a.is_nan() && b.is_nan() {
            continue;
        }
        if a == b {
            continue;
        }
        let d = (a - b).abs();
        if d.is_nan() || d > atol + rtol * b.abs() {
            peor = peor.max(if d.is_nan() { f64::INFINITY } else { d });
            if peor.is_infinite() {
                return Some("NaN o infinito distinto".into());
            }
        }
    }
    if peor > 0.0 { Some(format!("diferencia máxima {peor:.3e}")) } else { None }
}

fn caso(dir: &Path) -> Fin {
    let r: Resultado<Result<(), String>> = (|| {
        let lim = onnx::Limites::default();
        let m = onnx::cargar_archivo(&dir.join("model.onnx"), &lim)?;
        let plan = Plan::desde_modelo(&m, &Registro::referencia())?;
        let nombres: Vec<String> = plan.nombres_entradas().iter().map(|s| s.to_string()).collect();
        let mut entradas: Vec<(&str, Tensor)> = Vec::new();
        for (k, n) in nombres.iter().enumerate() {
            entradas.push((n.as_str(), npy::leer(&dir.join(format!("input_{k}.npy")))?));
        }
        let (salidas, _) = plan.correr(&entradas, None)?;
        let tol = std::fs::read_to_string(dir.join("tol.txt")).unwrap_or_default();
        let mut it = tol.split_whitespace().filter_map(|s| s.parse::<f64>().ok());
        let (rtol, atol) = (it.next().unwrap_or(1e-3), it.next().unwrap_or(1e-7));
        for (k, (_, t)) in salidas.iter().enumerate() {
            let ruta = dir.join(format!("output_{k}.npy"));
            if !ruta.exists() {
                break;
            }
            let esperado = npy::leer(&ruta)?;
            if let Some(m) = comparar(t, &esperado, rtol, atol) {
                return Ok(Err(format!("salida {k}: {m}")));
            }
        }
        Ok(Ok(()))
    })();
    match r {
        Ok(Ok(())) => Fin::Ok,
        Ok(Err(m)) => Fin::Falla(m),
        Err(ErrorMotor::NoSoportado(m)) => Fin::NoSop(m),
        Err(e) => {
            let t = e.to_string();
            if t.contains("no soportado") { Fin::NoSop(t) } else { Fin::Error(t) }
        }
    }
}

pub fn ejecutar(args: &[String]) -> Resultado<()> {
    let dir = args.first().ok_or_else(|| ErrorMotor::Entrada("falta el directorio de casos".into()))?;
    let filtro = args.get(1).map(String::as_str).unwrap_or("");
    let mut casos: Vec<_> = std::fs::read_dir(dir)?.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.join("model.onnx").exists()).collect();
    casos.sort();
    for c in casos {
        let nombre = c.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        if !nombre.contains(filtro) {
            continue;
        }
        let op = std::fs::read_to_string(c.join("op.txt")).unwrap_or_default().split('\t').nth(1).unwrap_or("").to_string();
        let fin = match std::panic::catch_unwind(|| caso(&c)) {
            Ok(f) => f,
            Err(_) => Fin::Error("pánico".into()),
        };
        let (estado, det) = match fin {
            Fin::Ok => ("OK", String::new()),
            Fin::Falla(m) => ("FALLA", m),
            Fin::NoSop(m) => ("NOSOP", m),
            Fin::Error(m) => ("ERROR", m),
        };
        let det: String = det.chars().take(200).collect::<String>().replace(['\n', '\t'], " ");
        println!("{nombre}\t{op}\t{estado}\t{det}");
    }
    Ok(())
}
