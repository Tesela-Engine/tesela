//! el ejecutor general ante modelos hostiles. Cada caso es un modelo de ataque
//! sintético de `herramientas/ataques_modelos.py`; corre por la referencia y por la ruta rápida y debe terminar en `Ok` o
//! en `Err` según lo esperado, nunca en pánico ni en aborto (un aborto tumba este proceso y la prueba falla).
use std::panic::{AssertUnwindSafe, catch_unwind};

use ejecutor::Plan;
use nucleo::Tensor;
use onnx::{Limites, cargar_bytes};
use ops_ref::Registro;

pub struct Caso {
    pub nombre: &'static str,
    pub hipotesis: u8,
    pub modelo: &'static [u8],
    /// (nombre, forma, 'I' entero / 'F' real, primeros valores: el último se repite hasta llenar la forma)
    pub entradas: Vec<(&'static str, Vec<usize>, char, &'static [f64])>,
    pub ok_referencia: bool,
    pub ok_rapida: bool,
    pub esperado: Option<(Vec<usize>, &'static [f64])>,
}

mod casos;

/// El tope de elementos es global: las pruebas que lo cambian no corren a la vez que las que lo usan.
static CERROJO: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn tensor(forma: &[usize], tipo: char, datos: &[f64]) -> Tensor {
    let n: usize = forma.iter().product();
    let v = |i: usize| datos.get(i).or(datos.last()).copied().unwrap_or(0.0);
    if tipo == 'I' {
        Tensor::desde_i64(forma, &(0..n).map(|i| v(i) as i64).collect::<Vec<_>>()).unwrap()
    } else {
        Tensor::desde_f32(forma, &(0..n).map(|i| v(i) as f32).collect::<Vec<_>>()).unwrap()
    }
}

/// `Ok(salidas)` o `Err(mensaje)`; un pánico se informa aparte.
fn correr(c: &Caso, rapida: bool) -> std::thread::Result<Result<Vec<Tensor>, String>> {
    catch_unwind(AssertUnwindSafe(|| {
        let reg = Registro::referencia();
        let m = cargar_bytes(c.modelo, &Limites::default()).map_err(|e| e.to_string())?;
        let plan = if rapida { Plan::desde_modelo_rapido(&m, &reg, 2) } else { Plan::desde_modelo(&m, &reg) }.map_err(|e| e.to_string())?;
        let ent: Vec<(&str, Tensor)> = c.entradas.iter().map(|(n, f, t, d)| (*n, tensor(f, *t, d))).collect();
        let (sal, _) = plan.correr(&ent, None).map_err(|e| e.to_string())?;
        Ok(sal.into_iter().map(|(_, t)| t).collect())
    }))
}

#[test]
fn ataques_al_ejecutor_dan_error_y_nunca_abortan() {
    let _c = CERROJO.lock().unwrap_or_else(|e| e.into_inner());
    let casos = casos::casos();
    assert!(casos.len() >= 50, "faltan casos: {}", casos.len());
    let mut fallas = Vec::new();
    for c in &casos {
        for (rapida, ok) in [(false, c.ok_referencia), (true, c.ok_rapida)] {
            let via = if rapida { "rápida" } else { "referencia" };
            match correr(c, rapida) {
                Err(_) => fallas.push(format!("H{} {} ({via}): pánico", c.hipotesis, c.nombre)),
                Ok(Ok(_)) if !ok => fallas.push(format!("H{} {} ({via}): se aceptó y debía dar error", c.hipotesis, c.nombre)),
                Ok(Err(e)) if ok => fallas.push(format!("H{} {} ({via}): error inesperado: {e}", c.hipotesis, c.nombre)),
                Ok(Ok(sal)) => {
                    if let Some((forma, esp)) = &c.esperado {
                        let t = &sal[0];
                        let dif = t.f32s().iter().zip(*esp).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
                        if t.forma() != forma.as_slice() || dif > 1e-3 {
                            fallas.push(format!("{} ({via}): salida {:?} con max|dif| {dif}", c.nombre, t.forma()));
                        }
                    }
                }
                Ok(Err(_)) => {}
            }
        }
    }
    assert!(fallas.is_empty(), "{} fallas:\n{}", fallas.len(), fallas.join("\n"));
}

/// Un tensor de cero elementos no puede declarar dimensiones cuyo producto nominal pase del tope: las vías que
/// reservan por los factores (lotes de MatMul, filas de Reduce, índices de Gather) multiplicarían esas dimensiones.
#[test]
fn tope_de_elementos_configurable() {
    let _c = CERROJO.lock().unwrap_or_else(|e| e.into_inner());
    let antes = nucleo::max_elementos();
    nucleo::fijar_max_elementos(1 << 10);
    assert!(Tensor::ceros_f32(&[1 << 10]).is_ok());
    assert!(Tensor::ceros_f32(&[1 << 10, 2]).is_err());
    assert!(Tensor::ceros_f32(&[0, 1 << 11]).is_err());
    nucleo::fijar_max_elementos(antes);
    assert!(Tensor::ceros_f32(&[0, 1 << 11]).is_ok());
}
